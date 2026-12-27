"""Small controls for real-event ordering, cold input clocks, and the signed stock gate."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.compact_physics import phase_scan
from research.compact_physics.atlas import locate, mechanism, source, weather
from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import teacher50_source


def test_heat_precedes_plant_even_at_step_48_and_bare_slot_counts():
    p = np.full((2, 48, 1, 32, 2), 289.0)
    p[0, 47, 0, 27, 0] = 274.15
    assert locate.locate(np.array([False, True]), p, 274.15) == (locate.HEAT, 47)
    p[0, 47, 0, 27, 0] = 289.0
    p[1, 0, 0, 0, 1] = 273.8
    assert locate.locate(np.array([False, True]), p, 274.15) == (locate.PLANT, 47)
    assert locate.locate(np.array([True, True]), p, 274.15) == (locate.HEAT, 48)
    with pytest.raises(ValueError, match="absent"):
        locate.locate(np.array([True, True]), p, 273.15)


def test_warning_keeps_snow_and_air_separate():
    air = np.full(1460, 279.15)
    snow = np.zeros_like(air)
    assert weather.first_snow(snow, 1961) is weather.first_air(air, 1961) is None
    snow[4] = 0.1
    assert weather.first_snow(snow, 1962) == dict(year=1962, day=2, step=1, clock=17569, value=0.1)
    air[0] = 267.15
    # The first record interpolates starting from record four (not the end of last year).
    air[-1] = 220.0
    assert weather.first_air(air, 1962)["clock"] == 17526
    air[3] = 260.0
    assert weather.first_air(air, 1962)["clock"] == 17521
    with pytest.raises(ValueError):
        weather.first_snow(-snow, 1962)


def test_no_path_lookup_outside_training_or_without_frozen_stage(tmp_path):
    db = source.Snapshot.__new__(source.Snapshot)
    db.train = {"train": dict(role="train"), "other": dict(role="not_train")}
    db.home = tmp_path
    db.rows = {"train": {"physical-01": ["in_progress", None]}}
    for s in ("other", "unknown", "../unknown"):
        with pytest.raises(ValueError, match="train-only"):
            db.site(s)
    with pytest.raises(ValueError, match="incomplete"):
        db.receipt("train", "physical-01")
    with pytest.raises(ValueError, match="legacy location"):
        mechanism.legacy(SimpleNamespace(), ["../legacy-01", "0" * 64])


def test_static_tide_and_salinity_must_survive_a_weather_boundary():
    one = dict(tide_height=np.ones((1, 584)), salinity=np.ones(1), istp=np.arange(1, 49))
    two = dict(one, istp=np.arange(49, 97))
    fields = teacher50_source.join([one, two])
    assert fields["tide_height"].shape == (1, 584) and fields["salinity"].shape == (1,)
    np.testing.assert_array_equal(fields["istp"], np.arange(1, 97))
    with pytest.raises(AssertionError):
        teacher50_source.join([one, dict(two, salinity=np.zeros(1))])


def sample(gpp, leaf):
    stock = jnp.ones(12).at[0].set(leaf).at[7].set(1e-8)
    v = jnp.concatenate((stock, jnp.array([6.0, 30.0, 220.0, 400.0, 1200.0, 0.0, 0.0, 0.0, 1.0])))
    lai = 0.0153 * leaf
    plant = carbon.CompactCarbonState(
        v,
        jnp.asarray(0.8),
        jnp.full(11, 298.0),
        jnp.full(11, 0.8),
        jnp.asarray(298.0),
        jnp.asarray(lai),
        jnp.asarray(15.0),
        jnp.asarray(24.85),
        jnp.asarray(30.0),
        1.0 - jnp.exp(-lai),
        jnp.asarray(False),
    )
    f = carbon.CompactCarbonForcing(
        jnp.zeros(48).at[17].set(gpp),
        jnp.full(48, 298.0),
        jnp.full(48, 0.8),
        jnp.full((48, 11), 298.0),
        jnp.full((48, 11), 0.8),
    )
    params = jnp.array([50.0, 0.01, 0.2, 99.0])
    geo = carbon.CarbonGeometry(jnp.full(11, 1 / 11), jnp.full(11, 1 / 11))
    return plant, f, params, geo


@pytest.mark.parametrize(
    "gpp,leaf,predicates,admitted",
    [
        (-0.002, 30.0, ["gpp_nonnegative"], True),
        (0.0, 30.0, [], True),
        (0.0, 1.0001e-8, ["next_leaf"], False),
        (-0.002, 1.0001e-8, ["next_leaf", "gpp_nonnegative"], False),
    ],
)
def test_negative_gpp_charges_reserve_without_losing_the_leaf_check(gpp, leaf, predicates, admitted):
    args = sample(gpp, leaf)
    info = mechanism.check(*args, jax.device_get(mechanism.calc(*args)))
    assert info["failed_predicates"] == predicates
    out, d = phase_scan.negative_gpp.carbon_step(*args)
    assert bool(d.valid) == admitted == info["signed_valid"]
    assert d.available_carbon == d.resp_growth == 0 and abs(d.balance) < 1e-10
    assert d.gpp == pytest.approx(gpp) and info["reserve_credit"] > 0
    assert info["npp_max_abs"] < 1e-12
    assert float(out.carbon[7]) == pytest.approx(1e-8 * (1 - 1 / (365 * 99)), abs=1e-18)
    if gpp < 0:
        assert info["old_available"] < 0 and abs(info["old_balance"]) > 1e-5
        assert info["signed_rm"] < 0
