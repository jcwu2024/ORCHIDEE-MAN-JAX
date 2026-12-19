"""Synthetic restricted exchange, signed water accounting and day seams."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import canopy_bridge as bridge
from research.monthly_coarse_graining import daily_evap, dry_exchange, flux_day


def vector(x):
    return jnp.full((48,), x, dtype=jnp.float64)


def fixture(qair=0.005, rain=0.001):
    site = NS(
        water=NS(interception_capacity=0.1, throughfall=0.3),
        exchange=NS(dt=1800.0, parameters={"rveg_pft": 1.0, "rstruct_const": 125.0}),
        heat=NS(veget_max=jnp.array([[0.0, 1.0]])),
    )
    plant = NS(lai=jnp.asarray(2.0), veget=jnp.asarray(0.8))
    air = NS(qair=vector(qair), pb=vector(1000.0), temp_air=vector(290.0), precip_rain=vector(rain))
    rstruct = jnp.linspace(25.0, 65.0, 48)
    canopy = bridge.Canopy(vector(0.0), vector(0.0), jnp.ones(48, dtype=bool), 100.0 + rstruct, vector(100.0), rstruct)
    return site, plant, air, canopy


def compare_flux(want, got):
    for key in flux_day.Flux._fields:
        np.testing.assert_allclose(getattr(got, key), getattr(want, key), atol=1e-12, rtol=0.0, err_msg=key)


@pytest.mark.parametrize("restrict", [True, False])
def test_open_exchange_matches_flux_then_actual_evaporation(restrict):
    site, plant, air, canopy = fixture(rain=0.005)
    h, t, drag, limit, energy = vector(0.6), vector(290.0), vector(0.01), vector(0.3), vector(0.007)
    ae, soil = jnp.asarray(0.005), jnp.asarray(1.5)
    base = (site, plant, air, h, canopy, jnp.asarray(0.03), jnp.asarray(50.0), t, drag, limit, energy)

    def discharge(i, available):
        del i
        return 0.01 * available, 0.005 * available, jnp.asarray(not restrict)

    reference = flux_day.exchange(*base)
    actual, uptake = daily_evap.split(ae, limit, 1.0 - plant.veget, reference.bare, h, reference.transpir)
    got = dry_exchange.exchange(*base, ae, soil, discharge, restrict=restrict)
    compare_flux(reference, got.flux)
    np.testing.assert_allclose(got.ae, actual, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(got.uptake, uptake, atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(got.humrel, h)
    np.testing.assert_array_equal(got.active, canopy.assimilate)
    np.testing.assert_array_equal(got.rstruct, canopy.rstruct)
    np.testing.assert_array_equal(got.under, np.full(48, not restrict))
    before = np.r_[float(soil), np.asarray(got.soil_mm[:-1])]
    available = before + np.asarray(got.flux.ground) - np.asarray(got.ae) - np.asarray(got.uptake)
    np.testing.assert_allclose(got.runoff, 0.01 * available, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(got.drainage, 0.005 * available, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(got.soil_mm, available - got.runoff - got.drainage, atol=1e-12, rtol=0.0)


def test_switch_uses_preceding_flag_and_actual_previous_structure():
    site, plant, air, canopy = fixture(rain=0.02)
    h, t, drag, limit, energy = vector(0.6), vector(290.0), vector(0.01), vector(0.3), vector(0.004)
    flags = (jnp.arange(48) % 5 == 1) | (jnp.arange(48) % 5 == 2)
    gate = jnp.concatenate((jnp.asarray([False]), flags[:-1]))

    def discharge(i, available):
        return 0.01 * available, 0.005 * available, flags[i]

    got = dry_exchange.exchange(site, plant, air, h, canopy, 0.05, 50.0, t, drag, limit, energy, 0.005, 1.5, discharge)
    effective_h = jnp.where(gate, 0.0, h)
    effective_limit = jnp.where(gate, 0.0, limit)
    effective_canopy = canopy._replace(
        assimilate=canopy.assimilate & ~gate,
        rstruct=jnp.where(gate, site.exchange.parameters["rstruct_const"], canopy.rstruct),
    )
    want = flux_day.exchange(
        site, plant, air, effective_h, effective_canopy, 0.05, 50.0, t, drag, effective_limit, energy
    )
    actual, uptake = daily_evap.split(0.005, effective_limit, 1 - plant.veget, want.bare, effective_h, want.transpir)
    compare_flux(want, got.flux)
    np.testing.assert_allclose(got.ae, actual, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(got.uptake, uptake, atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(got.active, ~gate)
    np.testing.assert_array_equal(got.humrel, effective_h)
    np.testing.assert_array_equal(got.rstruct, effective_canopy.rstruct)
    np.testing.assert_array_equal(got.under, flags)
    np.testing.assert_array_equal(got.uptake[gate], 0.0)
    # Suppress the prior altered resistance in the comparator: the next wet
    # flux differs where a preceding closed state actually had canopy water.
    wrong = flux_day.exchange(
        site,
        plant,
        air,
        effective_h,
        effective_canopy._replace(rstruct=canopy.rstruct),
        0.05,
        50.0,
        t,
        drag,
        effective_limit,
        energy,
    )
    assert np.max(np.abs(np.asarray(got.flux.wet - wrong.wet))) > 1e-5


def test_real_signed_soil_deficit_shuts_next_step_without_clipping():
    site, plant, air, canopy = fixture(rain=0.0)

    def discharge(i, available):
        del i
        return jnp.zeros_like(available), jnp.zeros_like(available), available < 0.0

    y = dry_exchange.exchange(
        site,
        plant,
        air,
        vector(0.6),
        canopy,
        0.0,
        50.0,
        vector(290),
        vector(0.01),
        vector(0.3),
        vector(0.02),
        0.0,
        0.001,
        discharge,
    )
    assert bool(y.active[0]) and float(y.humrel[0]) == 0.6
    assert float(y.soil_mm[0]) < 0.0
    np.testing.assert_array_equal(y.under, True)
    np.testing.assert_array_equal(y.humrel[1:], 0.0)
    np.testing.assert_array_equal(y.active[1:], False)
    np.testing.assert_array_equal(y.uptake[1:], 0.0)
    np.testing.assert_array_equal(y.ae[1:], 0.0)
    np.testing.assert_array_equal(y.soil_mm[1:], y.soil_mm[0])


def test_warm_dew_still_enters_store_and_soil_under_closed_supply():
    site, plant, air, canopy = fixture(qair=0.03, rain=0.0)

    def discharge(i, available):
        del i
        return jnp.zeros_like(available), jnp.zeros_like(available), jnp.asarray(True)

    y = dry_exchange.exchange(
        site,
        plant,
        air,
        vector(0.6),
        canopy,
        0.0,
        50.0,
        vector(290),
        vector(0.01),
        vector(0.3),
        vector(-0.02),
        0.0,
        1.0,
        discharge,
    )
    assert not bool(y.active[1])
    assert np.all(np.asarray(y.flux.wet) < 0.0)
    assert np.all(np.asarray(y.ae) < 0.0)
    np.testing.assert_array_equal(y.uptake, 0.0)
    assert float(y.flux.store[-1]) > 0.0
    assert float(y.soil_mm[-1]) > 1.0
    np.testing.assert_allclose(y.flux.balance, 0.0, atol=1e-12, rtol=0.0)
    total = (y.soil_mm[-1] - 1.0) + y.flux.store[-1] + y.flux.wet.sum() + y.ae.sum()
    np.testing.assert_allclose(total, 0.0, atol=1e-12, rtol=0.0)


def test_day_seam_uses_actual_last_stocks_and_caller_first_inlet():
    site, plant, air, canopy = fixture(rain=0.02)
    h, temp, drag, limit, energy = vector(0.6), vector(290), vector(0.01), vector(0.3), vector(0.002)

    def closed(i, available):
        del i
        return jnp.zeros_like(available), jnp.zeros_like(available), jnp.asarray(True)

    def opened(i, available):
        del i
        return jnp.zeros_like(available), jnp.zeros_like(available), jnp.asarray(False)

    day1 = dry_exchange.exchange(site, plant, air, h, canopy, 0.05, 45.0, temp, drag, limit, energy, 0.01, 1.0, closed)
    day2 = dry_exchange.exchange(
        site,
        plant,
        air,
        h,
        canopy,
        day1.flux.store[-1],
        day1.rstruct[-1],
        temp,
        drag,
        limit,
        energy,
        day1.ae[-1],
        day1.soil_mm[-1],
        opened,
    )
    ordinary = flux_day.exchange(
        site, plant, air, h, canopy, day1.flux.store[-1], day1.rstruct[-1], temp, drag, limit, energy
    )
    ae, uptake = daily_evap.split(day1.ae[-1], limit, 1 - plant.veget, ordinary.bare, h, ordinary.transpir)
    compare_flux(ordinary, day2.flux)
    np.testing.assert_allclose(day2.ae, ae, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(day2.uptake, uptake, atol=1e-12, rtol=0.0)
    assert bool(day1.under[-1]) and bool(day2.active[0])
    assert float(day2.humrel[0]) == 0.6
    np.testing.assert_allclose(day2.soil_mm[0], day1.soil_mm[-1] + ordinary.ground[0] - ae[0] - uptake[0], atol=1e-12)


def test_restricted_smooth_direction_jvp_vjp_and_finite_difference():
    site, plant, air, canopy = fixture(rain=0.002)
    h, temp, drag, limit, energy = vector(0.6), vector(290), vector(0.01), vector(0.3), vector(0.003)

    def discharge(i, available):
        return 0.01 * available, 0.005 * available, (i % 7 == 2)

    def f(x):
        s, rstruct, ae, soil, scale = jnp.array([0.05, 45.0, 0.005, 1.3, 1.0]) * x
        y = dry_exchange.exchange(
            site, plant, air, h, canopy, s, rstruct, temp, drag, limit, energy * scale, ae, soil, discharge
        )
        return jnp.concatenate((y.flux.wet, y.flux.store, y.ae, y.uptake, y.soil_mm))

    center = jnp.ones(5)
    direction = jnp.array([0.3, -0.15, 0.2, 0.4, -0.1])
    primal, tangent = jax.jvp(f, (center,), (direction,))
    _, backward = jax.vjp(f, center)
    reverse = backward(jnp.ones_like(primal))[0]
    assert np.isfinite(tangent).all() and np.isfinite(reverse).all()
    np.testing.assert_allclose(tangent.sum(), jnp.vdot(reverse, direction), atol=1e-10, rtol=1e-11)
    eps = 1e-5
    finite = (f(center + eps * direction) - f(center - eps * direction)) / (2 * eps)
    np.testing.assert_allclose(tangent, finite, atol=1e-8, rtol=1e-5)
