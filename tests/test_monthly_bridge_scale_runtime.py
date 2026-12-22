"""Small controls for the C1 public forward and exact annual adjoint wrapper."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import bridge_scale_runtime as scale


def test_forward_uses_the_unmodified_public_entry_points():
    assert scale.kernel("physics", "forward") is scale.compact_model.integrate
    for name in ("m48x20", "m96x20"):
        assert scale.kernel(name, "forward") is scale.rooted_model.integrate
    assert scale.hot_repeats("physics") == 2
    assert scale.hot_repeats("m48x20") == scale.hot_repeats("m96x20") == 3


class Daily(NamedTuple):
    obs: object


@pytest.mark.parametrize("name", scale.NAMES)
def test_scalar_adjoint_carries_all_annual_gradients_and_surfaces_checks(monkeypatch, name):
    factors = jnp.arange(1, 7, dtype=jnp.float64)
    param_weights = jnp.arange(1, 5, dtype=jnp.float64)

    def toy(site, state, params, days, weights=None, norm=None, *, trace=False, remat=False):
        assert remat and not trace
        checkify.check(jnp.all(params > 0), "toy parameter gate")
        x = state + jnp.cumsum(days + params @ param_weights)
        return x[-1], Daily(x[:, None] * factors)

    monkeypatch.setattr(scale.compact_model, "integrate", toy)
    monkeypatch.setattr(scale.rooted_model, "scan", toy)
    monkeypatch.setattr(scale.rooted_model, "begin", lambda p, column: column + p[1])
    monkeypatch.setattr(scale.rooted_model, "encode", lambda p, norm, days: days + p[0])
    weights = None if name == "physics" else jnp.array([2.0, 3.0])
    column = jnp.array(0.5)
    days = jnp.linspace(0.01, 0.1, 730)
    params = jnp.array([0.8, 1.2, 0.6, 1.4])
    q = jnp.ones(4)
    c = jnp.linspace(0.01, 0.02, 52)

    def direct(z):
        initial = column if weights is None else column + weights[1]
        weather = days if weights is None else days + weights[0]
        stream = initial + jnp.cumsum(weather + (z * params) @ param_weights)
        return jnp.vdot(c, scale.core.daily_inverse.observe(stream[:, None] * factors))

    tested = jax.jit(checkify.checkify(scale.kernel(name, "vjp")))
    args = (c, None, column, params, days, weights, None)
    error, (value, grad) = jax.block_until_ready(tested(q, *args))
    error.throw()
    expected_value, expected_grad = jax.value_and_grad(direct)(q)
    np.testing.assert_allclose(value, expected_value, atol=1e-8)
    np.testing.assert_allclose(grad, expected_grad, atol=1e-8)
    error, _ = tested(q.at[0].set(-1.0), *args)
    with pytest.raises(checkify.JaxRuntimeError, match="toy parameter gate"):
        error.throw()


def test_forward_rejects_the_original_terminal_difference_without_relaxing_the_gate(monkeypatch):
    last_clock = scale.core.long.END_CLOCK
    clock = np.array([last_clock - 48, last_clock], np.int64)
    case = SimpleNamespace(state=None, days=SimpleNamespace(end_clock=clock))
    audit = dict(last_clock=last_clock, closure={"live_gC": 0.0})
    monkeypatch.setattr(scale.compact_run, "audit", lambda *args: audit)
    monkeypatch.setattr(scale.daily_run, "audit", lambda *args: audit)
    daily = dict(clock=clock, obs=np.ones((2, 6)), diagnostic=np.array([2.0, 3.0]))
    state = dict(clock=clock[-1], fast=dict(thermal=dict(pcapa_en=np.array([5.0]))))
    original = scale.package.flatten(daily), scale.package.flatten(dict(column=state))
    for name in scale.NAMES:
        arrays, checks = scale.forward_result(name, case, (state, daily), original)
        assert checks["daily_abs"] == checks["final_abs"] == 0.0 and checks["same_zero_mask"]
        scale.repeat_match(arrays, arrays)
    changed = dict(clock=clock[-1], fast=dict(thermal=dict(pcapa_en=np.array([5.0 + 4.26e-8]))))
    with pytest.raises(ValueError, match="pcapa_en"):
        scale.forward_result("physics", case, (changed, daily), original)
    changed = dict(daily=arrays["daily"], final=dict(arrays["final"]))
    changed["final"]["column.fast.thermal.pcapa_en"] = np.array([5.0 + 1e-9])
    with pytest.raises(ValueError, match="repeated values"):
        scale.repeat_match(changed, arrays)


def test_scalar_projection_requires_finite_four_gradient_values_and_matching_baseline():
    n = scale.core.NOBS
    original = np.arange(n, dtype=np.float64)
    c = np.ones(n) / n
    scalar = np.asarray(c @ original)
    gradient = np.array([1.0, 2.0, 3.0, 4.0])
    arrays, check = scale.adjoint_result((scalar, gradient), original, c)
    assert check["primal_abs"] == 0.0
    np.testing.assert_array_equal(arrays["adjoint"]["g"], gradient)
    with pytest.raises(ValueError, match="projection difference"):
        scale.adjoint_result((scalar + 4.26e-8, gradient), original, c)
    with pytest.raises(ValueError, match="finite scalar"):
        scale.adjoint_result((scalar, gradient * np.nan), original, c)


def test_hot_timing_summary_excludes_first_execution_and_retains_incomplete_runs():
    rows = [
        dict(hot=False, status="ok", cpu_s=100.0, wall_s=100.0),
        dict(hot=True, status="ok", cpu_s=10.0, wall_s=12.0),
        dict(hot=True, status="ok", cpu_s=20.0, wall_s=22.0),
    ]
    assert scale.hot_summary(rows, 2) == dict(
        cpu_s=dict(low=10.0, median=15.0, high=20.0), wall_s=dict(low=12.0, median=17.0, high=22.0)
    )
    assert scale.hot_summary(rows, 3) is None
    rows[-1]["status"] = "failed"
    assert scale.hot_summary(rows, 2) is None
