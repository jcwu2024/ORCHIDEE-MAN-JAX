from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import canopy_bridge as bridge
from research.monthly_coarse_graining import flux_day


def example(qair=0.005, rain=0.0):
    def v(x):
        return jnp.full((48,), x, dtype=jnp.float64)

    site = NS(
        water=NS(interception_capacity=0.1, throughfall=0.3),
        exchange=NS(dt=1800.0, parameters={"rveg_pft": 1.0}),
        heat=NS(veget_max=jnp.array([[0.0, 1.0]])),
    )
    plant = NS(lai=jnp.asarray(2.0), veget=jnp.asarray(0.8))
    air = NS(qair=v(qair), pb=v(1000.0), temp_air=v(290.0), precip_rain=v(rain))
    canopy = bridge.Canopy(v(0.0), v(0.0), jnp.ones(48, dtype=bool), v(150.0), v(100.0), v(50.0))
    return site, plant, air, canopy, v


def test_flux_matches_conditional_source_at_actual_entries():
    site, plant, air, canopy, v = example(rain=0.001)
    h, temp, drag, limit, energy = v(0.5), v(290.0), v(0.01), v(0.3), v(0.02)
    out = flux_day.exchange(
        site, plant, air, h, canopy, jnp.asarray(0.03), jnp.asarray(50.0), temp, drag, limit, energy
    )
    entries = jnp.concatenate((jnp.array([0.03]), out.store[:-1]))
    boundary = bridge.boundary_from_state(site, plant, air, h, temp, entries, v(50.0), drag, limit, energy)
    source = bridge.transpiration(site, plant, air, h, canopy, boundary)
    for name in ("transpir", "wet", "bare"):
        np.testing.assert_allclose(getattr(out, name), getattr(source, name), atol=1e-14, rtol=1e-13)
    np.testing.assert_allclose(out.balance, 0, atol=1e-14)


def test_dry_store_and_signed_dew_and_day_seam():
    site, plant, air, canopy, v = example(qair=0.02, rain=0.0)
    out = flux_day.exchange(
        site, plant, air, v(0.0), canopy, jnp.asarray(0.0), jnp.asarray(50.0), v(290.0), v(0.01), v(0.3), v(-0.02)
    )
    assert float(out.wet[0]) < 0
    assert float(out.store[-1]) > 0
    second = flux_day.exchange(
        site, plant, air, v(0.0), canopy, out.store[-1], canopy.rstruct[-1], v(290.0), v(0.01), v(0.3), v(-0.02)
    )
    assert float(second.store[0]) == float(out.store[-1])
    assert float(second.ground[0]) > 0
    np.testing.assert_allclose(out.balance, 0, atol=1e-14)


def test_zero_store_gate_is_exact_without_dew_or_rain():
    site, plant, air, canopy, v = example()
    out = flux_day.exchange(
        site, plant, air, v(0.5), canopy, jnp.asarray(0.0), jnp.asarray(50.0),
        v(290.0), v(0.01), v(0.3), v(0.02),
    )
    np.testing.assert_array_equal(out.wet, np.zeros(48))
    np.testing.assert_array_equal(out.store, np.zeros(48))
    assert np.all(np.asarray(out.transpir) > 0)


def test_jvp_vjp_agree_on_smooth_initial_storage():
    site, plant, air, canopy, v = example(rain=0.001)

    def f(s):
        out = flux_day.exchange(
            site, plant, air, v(0.5), canopy, s, jnp.asarray(50.0), v(290.0), v(0.01), v(0.3), v(0.02)
        )
        return out.wet.sum() + out.transpir.sum() + out.store.sum()

    primal, tangent = jax.jvp(f, (jnp.asarray(0.03),), (jnp.asarray(1.0),))
    grad = jax.grad(f)(jnp.asarray(0.03))
    assert np.isfinite(primal) and np.isfinite(tangent) and np.isfinite(grad)
    np.testing.assert_allclose(tangent, grad, atol=1e-11, rtol=1e-11)
