"""A cold input, a cold bare tile, cold PFT14 and liquid/ice are separate observations."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.compact_physics.atlas import edge, edge_water


def test_temperature_and_ice_masks_do_not_imply_each_other():
    d = dict(
        clock=np.arange(11, 14),
        temperature=np.full((3, 32), 274.05),
        bare_temperature=np.full((3, 32), 275.0),
        frozen=np.zeros((3, 11)),
        moisture=np.full((3, 11), 0.35),
        liquid=np.full((3, 11), 0.35),
        surface=np.full(3, 272.0),
        temp_air=np.full(3, 278.0),
    )
    d["bare_temperature"][-1, 3] = 273.15
    result = edge.marker(d)
    assert result["bare_first"] == 13 and result["bare_layers"] == [4]
    assert result["pft14_first"] is None and not result["pft14_layers"]
    assert result["frozen_now"] == 0 and result["window_ice_first"] is None
    d["frozen"][1, 1] = 1e-5
    d["temperature"][-1, :2] = 273.14
    result = edge.marker(d)
    assert result["pft14_first"] == 13 and result["pft14_layers"] == [1, 2]
    assert result["window_ice_first"] == 12 and result["window_peak_ice"] == 1e-5
    assert result["gap_now"] == 0 and result["frozen_now"] == 0
    with pytest.raises(ValueError, match="incomplete measures"):
        edge.marker(dict(d, clock=np.array([11, 13, 14])))


def test_boundary_tape_excludes_failed_day_ledger_and_later_steps(tmp_path):
    days = (365, 48)
    obs = dict(obs=np.zeros((365, 6)), clock=48 * np.arange(1, 366))
    obs["ledger.heat_min"] = np.full(365, 274.0)
    for k in ("live_carbon", "turnover", "death"):
        obs["carbon." + k] = np.ones(365)
    fields = {**obs, "clock": obs["clock"] + 17520}
    watched = dict(
        obs=obs["obs"],
        clock=fields["clock"],
        ledger={"heat_min": fields["ledger.heat_min"]},
        carbon={k: obs["carbon." + k] for k in ("live_carbon", "turnover", "death")},
    )
    shape = {"temperature": 32, "bare_temperature": 32, "frozen": 11, "mc": 11, "liquid": 11}
    keys = (set(edge.FIELDS) - {"moisture"}) | {"mc", "flood", "snow", "thermal_ice", "supp", "entering"}
    d = {k: np.zeros((*days, shape[k]) if k in shape else days) for k in keys}
    d["temperature"][:] = d["bare_temperature"][:] = 275.0
    d["temperature"][2, 2, 0] = 273.0
    d["snow"][2, 3:] = 1.0  # a later value must never enter this result
    air = SimpleNamespace(temp_air=np.full((365 * 2, 48), 280.0))
    case = SimpleNamespace(site=edge.SITE, weather={"seed_gC": 1.0})
    r = {}
    edge.capture(tmp_path, r, case, SimpleNamespace(air=air), 365, 98, [obs], fields, watched, d)
    with np.load(tmp_path / (case.site + ".npz")) as data:
        assert data["clock"][-1] == r["clock"] == 17520 + 99 and len(data["clock"]) == 99
        assert len(data["days"]) == 367 and r["pft14_first"] == r["clock"]
        assert not r["control"]["bits_different"]


def test_water_branch_classifies_previous_temperature_and_measured_ice_separately():
    t = np.full(11, 274.15)
    mc = np.full(11, 0.08)
    ice = np.zeros(11)
    assert not edge_water.water_cases(t, mc, 0.065, ice)["thermo_all_liquid"]
    t[:2] = [272.15, 273.24]
    mc[:2] = 0.065 + 1e-8
    a = edge_water.water_cases(t, mc, 0.065, ice)
    assert a["thermo_layers"] == [1, 2] and a["thermo_all_liquid"]
    mc[0] = 0.065
    ice[0] = 1e-12
    b = edge_water.water_cases(t, mc, 0.065, ice)
    assert b["linear_layers"] == [1] and b["ice_layers"] == [1] and not b["thermo_all_liquid"]
    with pytest.raises(ValueError, match="temperature lag"):
        edge_water.replay(None, {"clock": np.array([17, 19])})
    with pytest.raises(ValueError, match="invalid measured"):
        edge_water.water_cases(t, mc[:-1], 0.065, ice)
