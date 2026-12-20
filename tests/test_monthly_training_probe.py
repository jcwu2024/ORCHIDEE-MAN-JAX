"""Tiny recurrence, negative controls and checks independent of physical fixtures."""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import checked_fit, shared_fit
from research.monthly_coarse_graining import training_probe as probe
from research.monthly_coarse_graining import training_timing as timing


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64(True):
        yield


def test_blocks_carry_both_state_and_full_parameter_adjoint():
    x = jnp.arange(24, dtype=jnp.float64)

    def cost(p, size):
        def step(h, d):
            state = p * h + d
            return state, state

        def span(h, block):
            return jax.lax.scan(step, h, block)

        h, series = jax.lax.scan(jax.checkpoint(span), jnp.array(1.0), probe.chunks(x, size))
        return h + series.sum()

    reference = jax.value_and_grad(cost)(0.98, 24)
    for size in (1, 3, 6, 12):
        np.testing.assert_allclose(jax.value_and_grad(cost)(0.98, size), reference, rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        probe.chunks(x, 7)


def test_optimizer_means_before_clipping_and_rejects_bad_second_row():
    p = {"a": jnp.asarray([1.0, 2.0])}
    opt, step = probe.optimizer()
    original, old_step = shared_fit.optimizer(0.00025)
    first = opt(p)

    def out(g, carbon=0.0):
        stats = np.zeros(9)
        stats[7] = carbon
        return (1.0, (np.ones(15), stats)), {"a": jnp.asarray(g)}

    rows = [out([3.0, -5.0]), out([-1.0, 9.0])]
    _, _, g, new, mom = step(p, first, rows)
    np.testing.assert_array_equal(g["a"], [1.0, 2.0])
    expected = old_step(p, original(p), g)
    jax.tree.map(np.testing.assert_array_equal, (new, mom), expected[:2])
    with pytest.raises(ValueError, match="nonfinite gradient"):
        step(p, first, [rows[0], out([0.0, np.nan])])
    with pytest.raises(ValueError, match="balance"):
        step(p, first, [rows[0], out([0.0, 0.0], 1e-8)])
    jax.tree.map(np.testing.assert_array_equal, first, opt(p))
    np.testing.assert_array_equal(p["a"], [1.0, 2.0])


def test_vector_reverse_rejects_invalid_final_row():
    from jax.experimental import checkify

    def loss(w, x):
        checkify.check(x > 0, "invalid input")
        return w * x

    grad = jax.value_and_grad(checked_fit.preserve_checks(loss))
    fn = jax.jit(checkify.checkify(jax.vmap(grad, in_axes=(None, 0))))
    error, _ = fn(2.0, jnp.array([1.0, -1.0]))
    with pytest.raises(checkify.JaxRuntimeError, match="invalid input"):
        error.throw()


def test_tiny_flux_sign_and_discrete_differences_cannot_pass():
    ref = dict(obs=np.zeros((2, 3, 6)), stats=np.zeros((2, 9)), gradient=np.zeros(12), terminal_1=np.array([True]))
    actual = {k: v.copy() for k, v in ref.items()}
    assert probe.compare(ref, actual)["passed"]
    actual["obs"][1, -1, 0] = 1e-12
    assert not probe.compare(ref, actual)["passed"]
    actual["obs"][1, -1, 0] = 0
    actual["gradient"][-1] = 1.01e-8
    assert not probe.compare(ref, actual)["passed"]
    actual["terminal_1"][0] = False
    with pytest.raises(ValueError, match="discrete"):
        probe.compare(ref, actual)


def test_only_matching_serial_cpu_references_can_be_stored():
    a = SimpleNamespace(
        years=6,
        batch=2,
        repeat=3,
        mode="legacy",
        block=0,
        platform="cpu",
        cpus=[10],
        oracle=True,
        scratch=Path("tmp/scale2/test"),
    )
    timing.validate(a)
    for key, val in (("mode", "serial"), ("platform", "gpu"), ("scratch", Path("artifacts")), ("cpus", [1, 2])):
        with pytest.raises(ValueError):
            timing.validate(SimpleNamespace(**{**vars(a), key: val}))


def test_cost_converts_whole_updates_to_site_years():
    times = [dict(cpu_s=t * 2, wall_s=t) for t in (3.0, 4.0, 8.0)]
    x = timing.describe(times, 24, 2)
    assert x["per_example_s"] == 2.0 and x["simulated_years_s"] == 12.0
    assert x["cpu_s"]["median"] == 8.0 and x["wall_s"]["maximum"] == 8.0
