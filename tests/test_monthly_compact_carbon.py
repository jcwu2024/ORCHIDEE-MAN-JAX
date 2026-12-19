"""Compact live-carbon source order, memory, zero-GPP and AD checks."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining.compact_carbon import (
    CompactCarbonForcing,
    CompactCarbonState,
    carbon_step,
    fold,
    geometry_from_diaglev,
    maintenance_parts,
    scan_carbon,
)
from research.monthly_coarse_graining.feedback import canopy, feedback_day, maintenance


def sample():
    stock = jnp.array([60., 40., 15., 393., 242., 80., .6, 0., 14., 2.9, 110., 22.])
    carbon = jnp.concatenate((stock, jnp.array([20., 160., 360., 520., 799.]), jnp.full(4, .25)))
    p = jnp.array([65., .03, .28, 73.])
    lai, vcmax = canopy(carbon, p[0])
    state = CompactCarbonState(
        carbon, jnp.asarray(.7), jnp.full(11, 300.), jnp.full(11, .8), jnp.asarray(300.),
        lai, vcmax, jnp.asarray(26.85), jnp.asarray(30.), 1 - jnp.exp(-lai), jnp.asarray(False),
    )
    forcing = CompactCarbonForcing(
        jnp.full(48, .02), jnp.full(48, 300.), jnp.full(48, .8),
        jnp.full((48, 11), 301.), jnp.full((48, 11), .8),
    )
    geometry = geometry_from_diaglev(np.linspace(.01, 2., 11))
    return state, forcing, p, geometry


def test_signed_fold_and_zero_daily_gpp_source_branch():
    s, f, p, grid = sample()
    # Binary-exact cancellation reaches the original exact-zero daily branch.
    # Do not add a tolerance or clip the daily signed accumulation.
    signed = f._replace(gpp=jnp.zeros(48).at[0].set(.125).at[1].set(-.125))
    end, diag = jax.jit(carbon_step)(s, signed, p, grid)
    assert bool(diag.valid) and bool(diag.maintenance_uncut)
    assert int(diag.negative_half_hours) == 1
    assert float(diag.gpp) == 0
    expected, budget = feedback_day(s.carbon, jnp.array([0., 26.85, 27.85, diag.resource]), p[jnp.array([2, 3, 1])])
    np.testing.assert_allclose(end.carbon, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(diag.npp, budget.npp, atol=1e-12)
    np.testing.assert_allclose(diag.balance, 0, atol=1e-12)
    assert float(diag.available_carbon) == 0
    _, invalid = carbon_step(s, signed._replace(gpp=jnp.full(48, -.001)), p, grid)
    assert not bool(invalid.valid)


def test_source_root_normalization_roundoff_does_not_change_supplied_stress():
    s, f, p, grid = sample()
    peak = np.nextafter(1., 2.)
    wet = f._replace(vegstress=jnp.full(48, peak))
    _, diag = carbon_step(s, wet, p, grid)
    assert bool(diag.valid)
    assert float(diag.growth_water) == float(fold(wet, p[1], grid.root_weights)[2])
    for wrong in (1. + 1.e-12, -1.e-16):
        _, outside = carbon_step(s, f._replace(vegstress=jnp.full(48, wrong)), p, grid)
        assert not bool(outside.valid)


def test_maintenance_cutoff_folds_actual_half_hours():
    s, f, p, grid = sample()
    cold = f._replace(air=f.air.at[0].set(220.), stempdiag=f.stempdiag.at[0].set(210.))
    _, _, _, _, _, ca, cr, uncut = fold(cold, p[1], grid.root_weights)
    root = cold.stempdiag @ grid.root_weights - 273.15
    source_parts = jax.vmap(maintenance, (None, 0, 0, None))(s.carbon[:12], cold.air - 273.15, root, p[1])
    assert not bool(uncut)
    np.testing.assert_allclose(maintenance_parts(s.carbon[:12], ca, cr), source_parts.mean(0), atol=1e-12, rtol=0)


def test_native_season_memory_and_canopy_continuity():
    s, f, p, grid = sample()
    restart = s._replace(moiavail_week=jnp.asarray(0.), tsoil_month=jnp.zeros(11), soilhum_month=jnp.zeros(11),
                         t2m_month=jnp.asarray(0.), firstcall_season=jnp.asarray(True))
    tomorrow = f._replace(vegstress=jnp.full(48, .4), air=jnp.full(48, 302.))
    weather = jax.tree.map(lambda a, b: jnp.stack((a, b)), f, tomorrow)
    end, (days, diag) = jax.jit(scan_carbon)(restart, weather, p, grid)
    np.testing.assert_allclose(days.moiavail_week, [.8, (6 * .8 + .4) / 7], atol=1e-12)
    np.testing.assert_allclose(days.t2m_month, [300., 300.1], atol=1e-12)
    np.testing.assert_allclose(end.temp_growth, 300.1 - 273.15, atol=1e-12)
    np.testing.assert_allclose(days.veget, 1 - np.exp(-np.asarray(days.lai)), atol=1e-12)
    np.testing.assert_array_equal(days.height, 30.)
    assert bool(jnp.all(diag.valid)) and not bool(end.firstcall_season)


def test_physical_parameter_jvp_matches_own_difference():
    s, f, p, grid = sample()
    forcing = jax.tree.map(lambda x: jnp.stack((x, x)), f)

    def evaluate(q):
        end, (_, diag) = scan_carbon(s, forcing, q, grid)
        return jnp.stack((diag.npp.sum(), diag.agb[-1], diag.bgb[-1], end.vcmax))

    direction = jnp.array([1., .001, .05, 2.])
    forward, derivative = jax.jvp(evaluate, (p,), (direction,))
    h = 1e-4
    finite = (evaluate(p + h * direction) - evaluate(p - h * direction)) / (2 * h)
    np.testing.assert_allclose(forward, evaluate(p), atol=1e-12, rtol=0)
    np.testing.assert_allclose(derivative, finite, atol=1e-8, rtol=1e-6)
