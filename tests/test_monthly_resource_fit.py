from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_reduced, resource_fit


def test_huber_resource_and_effective_moisture_have_distinct_gradients():
    with jax.enable_x64():
        ref = jnp.array([0.95, 0.85])
        targets = jnp.broadcast_to(ref[:, None, None], (2, 48, 11))
        weights = jnp.array([0.75, 0.25] + [0.0] * 9)
        soil = targets.at[0, 0, 1].add(0.04)

        def f(r, x):
            return resource_fit.terms(r, ref, x, targets, weights)[0]

        value, stats = resource_fit.terms(ref + 0.02, ref, soil, targets, weights)
        np.testing.assert_allclose(value[0], 0.5 * (0.02 / 0.05) ** 2)
        np.testing.assert_allclose(stats[:4], [0.02, 0.02, 0.01 / (48 * 2), 0.01 / (48 * 2)])
        grad_r, grad_h = jax.jacrev(f, argnums=(0, 1))(ref + 0.02, soil)
        np.testing.assert_allclose(grad_r[0], [4.0, 4.0])
        np.testing.assert_array_equal(grad_r[1], 0.0)
        np.testing.assert_array_equal(grad_h[0], 0.0)
        np.testing.assert_array_equal(grad_h[1, :, :, 2:], 0.0)
        assert grad_h[1, 0, 0, 1] > 0
        np.testing.assert_allclose(grad_h[1, 0, 0, 0], 3.0 * grad_h[1, 0, 0, 1])
        step = 1.0e-5
        diff = f(ref, soil.at[0, 0, 0].add(step)) - f(ref, soil.at[0, 0, 0].add(-step))
        np.testing.assert_allclose(diff / (2 * step), grad_h[:, 0, 0, 0], rtol=1.0e-6, atol=1.0e-10)


def test_dry_saturated_and_equal_targets_are_safe():
    with jax.enable_x64():
        y = jnp.array([0.0, 1.0, 0.75])
        fields = jnp.broadcast_to(y[:, None, None], (3, 48, 11))
        weights = jnp.ones(11) / 11

        def fn(x):
            return resource_fit.terms(y, y, x, fields, weights)[0].sum()

        loss, gradient = jax.value_and_grad(fn)(fields)
        np.testing.assert_allclose(loss, 0.0, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(gradient, 0.0, rtol=0.0, atol=1.0e-14)
        assert np.isfinite(fn(1.0 - fields))
        with pytest.raises(ValueError, match="soil fields"):
            fn(fields[:1])


class Days(NamedTuple):
    end_clock: object


class Carbon(NamedTuple):
    balance: object
    resource: object


class Daily(NamedTuple):
    obs: object
    carbon: Carbon


def test_daily_resource_across_checkpoint_is_differentiated(monkeypatch):
    def scan(site, state, params, enc, p, norm, *, trace, remat):
        assert trace and remat
        r = state + jnp.cumsum(p * enc)
        return r[-1], (Daily(r, Carbon(r * 0, 2 * r)), 3 * r, None)

    monkeypatch.setattr(daily_reduced, "scan", scan)
    monkeypatch.setattr(daily_reduced, "encode", lambda p, n, d: d.end_clock)
    monkeypatch.setattr(daily_reduced, "begin", lambda p, col: p * col)

    def run(p):
        return resource_fit.trajectory(p, None, None, 10.0, None, Days(jnp.arange(1.0, 7.0)), block=2)[1][-1]

    with jax.enable_x64():
        np.testing.assert_array_equal(run(1.0), [22, 26, 32, 40, 50, 62])
        np.testing.assert_array_equal(jax.jacrev(run)(1.0), run(1.0))
