import numpy as np

from research.monthly_coarse_graining import bridge_soil_eval as e
from research.monthly_coarse_graining import bridge_soil_report as report


def test_station_equal_before_summary_and_empty_group():
    rows = [
        dict(site="a", arm="base", count=1, mae=1.0),
        dict(site="a", arm="vc90", count=2, mae=3.0),
        dict(site="b", arm="base", count=100, mae=10.0),
        dict(site="c", arm="base", count=0, mae=None),
    ]
    groups = report.group_rows(rows, (), ("mae",))
    all_arms = next(r for r in groups if r["arm"] == "all")
    assert all_arms["mae"] == 6.0 and all_arms["count"] == 103
    assert all_arms["sites"] == 3 and all_arms["mae_sites"] == 2 and all_arms["mae_rows"] == 3


def test_complete_station_and_strict_pair_gate():
    attempts = [
        dict(
            mode="carry",
            seed=43,
            condition="free",
            site=s,
            arm=a,
            status="failed" if s == "b" and a == "vc90" else "ok",
        )
        for s in ("a", "b")
        for a in e.ARMS
    ]
    assert report.complete_sites(attempts)["carry", 43, "free"] == {"a"}
    primary = {
        ("carry", 43, "free", "late", "a"): dict(level=0.5, response=0.5, zero_response=0.3),
        ("masked", 43, "free", "late", "a"): dict(level=1.0, response=1.0, zero_response=0.3),
        ("masked", 43, "free", "late", "b"): dict(level=2.0, response=2.0, zero_response=0.3),
    }
    r = report.pair(primary, "carry", 43, "free", "masked", "free", "late", "level", 2, 1)
    assert r["common"] == r["lower"] == 1 and not r["passed"]
    primary["carry", 43, "free", "late", "b"] = dict(level=1.0, response=0.2, zero_response=0.3)
    r = report.pair(primary, "carry", 43, "free", "masked", "free", "late", "level", 2, 2)
    assert r["passed"] and r["lower"] == 2
    r = report.pair(primary, "carry", 43, "free", "zero_response", "none", "late", "response", 2, 2)
    assert r["common"] == 2 and r["lower"] == r["higher"] == 1 and not r["passed"]


def test_teacher_replay_keeps_previous_support_on_all_dry_days():
    initial = e.State(np.full(11, 0.1), np.r_[0.0, 0.5, 0.5, np.zeros(8)], np.array(0.0))
    last = np.r_[0.0, 1.0, np.zeros(9)]
    profile = np.zeros((2, 48, 11))
    profile[0, 0, 1] = 0.4
    h, g = np.zeros((2, 48)), np.zeros((2, 48))
    h[0, 0], g[0, 0] = 0.5, 0.4
    target = e.Output(h, g, profile, np.tile(initial.mc, (2, 1)), np.tile(last, (2, 1)))
    rows = report.physical_replay(initial, {"base": target}, np.array([True, False]), initial.roots, "station")
    assert len(rows) == 3 and all(r["status"] == "ok" and r["gate_mismatch"] == 0 for r in rows)
