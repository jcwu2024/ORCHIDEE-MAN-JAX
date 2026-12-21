import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_cache as c
from research.monthly_coarse_graining.daily_canopy import DailyCanopy


def test_inlet_crosses_day_and_year_boundaries():
    ends = np.arange(365 * 2 * 48, dtype=np.float64).reshape(-1, 48)
    actual = c.inlet(np.float64(-1), ends)
    np.testing.assert_array_equal(actual.ravel(), np.r_[-1.0, ends.ravel()[:-1]])
    assert actual[365, 0] == ends[364, -1]


def test_raw_gs_difference_kept_with_transformed_gate():
    ref = np.array([[0.0, 0.25, 1e7]])
    predicted = np.array([[0.0, 0.25, 1e7 + 1.0]])
    active = np.array([[False, True, True]])
    gpp = np.zeros_like(ref)
    proof = c.c3_compare(dict(gsmean=ref, active=active, gpp=gpp), DailyCanopy(gpp, predicted, active))
    assert proof["pass_all"]
    assert proof["gs_over"] == 1 and proof["gs_max_abs"] == 1
    assert proof["physical"]["above"]["1000000"] == 1
    assert proof["transformed_max_abs"] <= c.ATOL
    assert proof["physical"]["derivative"][0] > 0


def test_daily_map_keeps_each_days_inputs(monkeypatch):
    plant = c.Plant(*(jnp.arange(2, dtype=jnp.float64) + k for k in range(4)))
    air = c.Air(*(jnp.ones((2, 48), dtype=jnp.float64) * k for k in range(4)))
    tide = jnp.arange(2, dtype=jnp.float64)
    h, q = jnp.ones((2, 48)), jnp.arange(96, dtype=jnp.float64).reshape(2, 48)

    def one(site, plant, air, tide, h, q):
        return DailyCanopy(h + tide + plant.vcmax, q + air.temp_air, h > 0)

    monkeypatch.setattr(c.daily_canopy, "evaluate", one)
    actual = c.evaluate_days(None, plant, air, tide, h, q)
    np.testing.assert_array_equal(actual.gpp, h + tide[:, None] + plant.vcmax[:, None])
    np.testing.assert_array_equal(actual.gsmean, q + air.temp_air)


def test_files_per_seed_and_shared_targets(monkeypatch, tmp_path):
    monkeypatch.setattr(
        c, "SCHEMA", {"shared": {"transpir": (2, 1, 3)}, "43": {"h": (2, 1, 3)}, "71": {"h": (2, 1, 3)}}
    )
    c.initialize_files(tmp_path)
    for s in range(2):
        c.store(tmp_path, "shared", (s, 0), {"transpir": np.full(3, float(s))})
        c.store(tmp_path, "43", (s, 0), {"h": np.full(3, float(s + 1))})
        c.store(tmp_path, "71", (s, 0), {"h": np.full(3, float(s + 2))})
    record = dict(files=c.fingerprint(tmp_path))
    maps = c.arrays(tmp_path, record, 43)
    assert set(maps) == {"transpir", "h"}
    np.testing.assert_array_equal(maps["h"][1, 0], 2.0)
    for value in maps.values():
        assert isinstance(value, np.memmap) and not value.flags.writeable
        c.archive.close_mapping(value)
    c.store(tmp_path, "43", (0, 0), {"h": np.zeros(3)})
    with pytest.raises(ValueError, match="cache changed"):
        c.arrays(tmp_path, record, 43)
