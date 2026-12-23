"""Synthetic clock-zero training-label and ledger checks."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import bridge_cold_model as cold
from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_carbon as cc
from research.monthly_coarse_graining import compact_model as physics
from research.monthly_coarse_graining import compact_package, daily_labels
from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.compact_driver import Atmosphere, Days
from research.monthly_coarse_graining.compact_prepare import Column, Fast
from research.monthly_coarse_graining.compact_water import WaterState


class Site(NamedTuple):
    geometry: object


class Thermal(NamedTuple):
    ptn: object
    stempdiag: object


class Exchange(NamedTuple):
    gpp: object
    gsmean: object
    assimilate: object


class Energy(NamedTuple):
    qsurf: object
    transpir: object
    wet: object
    bare: object
    temp_sol: object


class Water(NamedTuple):
    humrel: object
    growth: object
    shumdiag: object


class Heat(NamedTuple):
    next_state: object


def sample():
    plant = cc.CompactCarbonState(
        jnp.zeros(21),
        jnp.array(0.0),
        jnp.zeros(11),
        jnp.zeros(11),
        jnp.array(300.0),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.array(30.0),
        jnp.array(1.0),
        jnp.array(True),
    )
    soil = Soil(jnp.full(11, 0.3), jnp.full(11, 0.1).at[0].set(0.0), jnp.array(0.0))
    water = WaterState(soil, jnp.array(0.0), jnp.array(0.4), jnp.array(0.0))
    thermal = Thermal(jnp.full((1, 11, 2), 301.0), jnp.full((1, 11), 301.0))
    fast = Fast(water, thermal, jnp.array(0.0), jnp.array(280.0), jnp.array(0.015), jnp.array(0.0), jnp.array(0.0))
    start = Column(fast, plant, jnp.array(1.0), jnp.array(0))
    site = Site(cc.geometry_from_diaglev(np.linspace(0.01, 2.0, 11)))
    seed = jnp.array(
        [30.0, 25.0, 15.0, 40.0, 15.0, 30.0, 1.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    )
    params = jnp.array([65.0, 0.03, 0.25, 40.0])
    air = Atmosphere(
        jnp.full(48, 2.0),
        jnp.full(48, 10.0),
        jnp.linspace(2.0, 3.0, 48),
        jnp.full(48, 0.5),
        jnp.full(48, 0.012),
        jnp.full(48, 300.0),
        jnp.full(48, 1000.0),
        jnp.zeros(48),
        jnp.full(48, 200.0),
        jnp.full(48, 300.0),
        jnp.full(48, 317.27),
    )
    day = Days(air, jnp.zeros((48, 13)), jnp.array(True), jnp.array(48))
    return site, start, params, seed, day


def synthetic_half_hour(site, plant, old, air, inundation, p, norm, row, *, trace=False):
    """Cheap varying half-hours with the compact kernel's diagnostic structure."""
    active = plant.lai > 0
    x = Exchange(jnp.where(active, 0.05, 0.0), jnp.where(active, 0.1, 0.0), active)
    e = Energy(0.01 + 0.001 * air.u, jnp.where(active, 0.2, 0.0), jnp.array(0.01), jnp.array(0.02), air.temp_air)
    w = Water(0.5 + 0.01 * air.u, jnp.array(0.8), jnp.full(11, 0.7))
    new_soil = old.soil._replace(store=old.soil.store + 0.01, soil=old.soil.soil._replace(us=w.humrel))
    new = old._replace(soil=new_soil, ground_temperature=e.temp_sol, qsurf=e.qsurf, humrel=w.humrel)
    t = Heat(new.thermal)
    forcing = cc.CompactCarbonForcing(x.gpp, air.temp_air, w.growth, t.next_state.stempdiag[0], w.shumdiag)
    zero = jnp.array(0.0)
    ledger = physics.Ledger(zero, zero, zero, zero, w.humrel > 0, jnp.array(10), jnp.array(301.0), zero, zero)
    return new, (forcing, ledger, (None, x, e, w, t, None, new.soil, inundation) if trace else None)


def checked(fn, *args):
    err, out = jax.jit(checkify.checkify(fn))(*args)
    err.throw()
    return out


def test_labels_match_cold_control_and_continue_with_regular_label_schema(monkeypatch):
    with jax.enable_x64():
        monkeypatch.setattr(physics, "half_hour", synthetic_half_hour)
        monkeypatch.setattr(physics, "reset", lambda site, column, pb: column)
        site, start, params, seed, day = sample()
        after_one, (daily, labels) = checked(origin.first, site, start, params, seed, day)
        control, control_daily, _ = checked(cold.physical_first, site, start, params, seed, day)
        jax.tree.map(np.testing.assert_array_equal, after_one, control)
        jax.tree.map(np.testing.assert_array_equal, daily, control_daily)
        # Clock-zero humidity precedes half-hour one. Its wind is corrected once.
        air = cold.first_wind(day.air)
        np.testing.assert_array_equal(labels["humrel"][0], start.fast.humrel)
        np.testing.assert_allclose(labels["humrel"][1:], 0.5 + 0.01 * air.u[:-1], rtol=1e-14)
        np.testing.assert_array_equal(labels["qsurf"][0], start.fast.qsurf)
        np.testing.assert_allclose(labels["qsurf"][1:], 0.01 + 0.001 * air.u[:-1], rtol=1e-14)
        np.testing.assert_array_equal(labels["gpp"], 0.0)
        np.testing.assert_array_equal(labels["active"], False)
        np.testing.assert_array_equal(labels["lai"], 0.0)
        np.testing.assert_array_equal(labels["carbon"], after_one.plant.carbon)
        assert after_one.plant.lai > 0

        day_two = day._replace(new_year=jnp.array(False), end_clock=jnp.array(96))
        days = jax.tree.map(lambda x: x[None], day_two)
        end, (tail, tail_labels) = checked(daily_labels.simulate, site, after_one, params, days)
        assert tail_labels.keys() == labels.keys()
        all_daily, all_labels = jax.tree.map(
            lambda x, y: jnp.concatenate((x[None], y)), (daily, labels), (tail, tail_labels)
        )
        fields = compact_package.flatten(all_daily)
        fields.update({k: np.asarray(v) for k, v in all_labels.items()})
        metrics = origin.audit(fields, np.array([48, 96]), start, after_one, end, seed)
        assert metrics["days"] == 2
        assert metrics["amount"] == float(seed[:12].sum())
        assert metrics["active"] == 48 and metrics["zero_days"] == 1
        assert metrics["last_clock"] == 96
        assert max(metrics["closure"].values()) < 1e-8

        corrupted = dict(fields, humrel=fields["humrel"].copy())
        corrupted["humrel"][1, 0] += 1.0e-3
        with pytest.raises(AssertionError):
            origin.audit(corrupted, fields["clock"], start, after_one, end, seed)

        corrupted = dict(fields, active=fields["active"].copy())
        corrupted["active"][0, 0] = True
        with pytest.raises(AssertionError):
            origin.audit(corrupted, fields["clock"], start, after_one, end, seed)

        with pytest.raises(ValueError, match="carbon"):
            origin.audit(fields, fields["clock"], start, after_one, end, seed.at[0].add(1))
        with pytest.raises(AssertionError):
            origin.audit(fields, np.array([48, 97]), start, after_one, end, seed)


def test_first_rejects_non_origin_clock(monkeypatch):
    with jax.enable_x64():
        monkeypatch.setattr(physics, "half_hour", synthetic_half_hour)
        site, start, params, seed, day = sample()
        err, _ = jax.jit(checkify.checkify(origin.first))(
            site, start, params, seed, day._replace(end_clock=jnp.array(96))
        )
        assert "expected the first noleap day" in err.get()
