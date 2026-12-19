"""Shared source water boundaries and the independent fast comparison contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import compact_fast, compact_fast_compare, compact_water
from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.compact_driver import Days


def test_live_water_boundary_parity():
    dz = jnp.asarray([0, 10, 20, 30, 50, 90, 150, 250, 350, 450, 600], dtype=jnp.float64)
    config = compact_water.build_config(dz, dz.cumsum())
    mc = jnp.stack((jnp.full(11, 0.25), jnp.linspace(0.21, 0.28, 11), jnp.full(11, 0.34)))
    roots = jnp.repeat(jnp.asarray([0.0] + [0.1] * 10)[None], 3, axis=0)
    state = compact_water.WaterState(Soil(mc, roots, roots), jnp.zeros(3), jnp.full(3, 0.3), jnp.full(3, 0.02))
    flux = compact_water.WaterExchange(
        jnp.asarray([0.0, 0.05, 1.0]),
        jnp.zeros(3),
        jnp.full(3, 0.02),
        jnp.full(3, 0.01),
        jnp.full(3, 0.1),
        jnp.full(3, 0.2),
        jnp.full(3, 0.75),
        jnp.full(3, 2.0),
    )
    reference = jax.jit(jax.vmap(compact_water.step, in_axes=(None, 0, 0)))(config, state, flux)
    actual = jax.jit(jax.vmap(compact_fast._water_step, in_axes=(None, 0, 0)))(config, state, flux)
    for want, got in zip(jax.tree.leaves(reference), jax.tree.leaves(actual), strict=True):
        if np.asarray(want).dtype.kind in "biu":
            np.testing.assert_array_equal(want, got)
        else:
            np.testing.assert_allclose(want, got, atol=1.0e-8, rtol=1.0e-10)


def test_fast_integrate_shape_contract():
    good = Days(None, np.zeros((2, 48, 13)), np.array([False, False]), np.array([48, 96]))
    bad = good._replace(met=np.zeros((2, 47, 13)))
    for duration, params in ((good, np.ones(3)), (bad, np.ones(4))):
        for water_scan in (False, True):
            with pytest.raises(ValueError, match="four physical parameters and 48 intervals"):
                compact_fast.integrate(None, None, params, duration, water_scan=water_scan)


def test_frozen_comparison_records_first_clock_and_discrete_gate():
    reference = dict(
        obs=np.ones((3, 6)),
        roots=np.ones((3, 11)),
        **{
            "ledger.water_available": np.array([20, 20, 20]),
            "ledger.active_roots": np.full(3, 11),
            "carbon.limit_w": np.full(3, 0.5),
            "carbon.limit_n": np.full(3, 0.6),
            "carbon.valid": np.ones(3, dtype=bool),
            "carbon.maintenance_uncut": np.ones(3, dtype=bool),
            "carbon.negative_half_hours": np.zeros(3, dtype=int),
        },
    )
    clocks = np.array([48, 96, 144])
    candidate = {name: array.copy() for name, array in reference.items()}
    candidate["obs"][2, 0] = 0.0
    candidate["roots"][1, 5] = 1.0 - 1.0e-5
    candidate["ledger.water_available"][1] = 19
    r = compact_fast_compare.comparison(reference, candidate, clocks)
    assert r["first_absolute"]["clock"] == 96
    assert r["first_gate"]["clock"] == 96
    assert r["first_gate"]["name"] == "water_available"
    assert r["gate_changes"]["zero_gpp"]["first"]["clock"] == 144
    assert not r["absolute_pass"] and not r["scaled_pass"]


def test_half_hour_gate_clock_retains_the_source_interval():
    a = dict(under=np.zeros((2, 48), dtype=bool), roots=np.ones((2, 48, 11), dtype=bool))
    b = {name: value.copy() for name, value in a.items()}
    b["roots"][1, 5, 3] = False
    b["under"][0, 47] = True
    report = compact_fast_compare.compare_half_hour(a, b, np.array([35088, 35136]))
    assert not report["exact"]
    assert report["first_gate"]["field"] == "under"
    assert report["first_gate"]["clock"] == 35088
    assert report["gates"]["roots"]["first"]["clock"] == 35094
