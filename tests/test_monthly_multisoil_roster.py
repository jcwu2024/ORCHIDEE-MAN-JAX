from collections import Counter, defaultdict

import pytest

from research.monthly_coarse_graining import multisoil_roster as roster


def test_soil_history_and_defaults():
    rows = roster.load_roster()
    assert Counter(r["njsc"] for r in rows) == {"1": 73, "2": 288, "3": 131, "4": 66, "5": 103, "7": 8}
    assert sum(int(r["default_soil"]) for r in rows) == 254
    assert sum(r["static"] == "pass" for r in rows) == 652
    assert sum(r["static_reason"] == "reference njsc not 2" for r in rows) == 372
    pending = [r for r in rows if r["static"] == "texture_only"]
    assert len(pending) == 17
    assert sum(r["c108_history"] == "early_pilot_not_rolling" for r in pending) == 16
    assert all(r["base"] == r["perturb"] == r["full50"] == "untested" for r in pending)


def test_admissions_are_separate_from_proposal():
    rows = roster.load_roster()
    assert Counter(r["base"] for r in rows) == {"pass": 84, "failed": 8, "untested": 577}
    assert Counter(r["perturb"] for r in rows) == {"pass": 78, "untested": 591}
    assert Counter(r["full50"] for r in rows) == {"pass": 78, "failed": 8, "untested": 583}
    assert {r["site"] for r in rows if r["historical_short"] == "1"} == roster.GROWTH_SHORT
    assert all(r["candidate_split"] == "train" for r in rows if r["historical_short"] == "1")
    static = roster.load_inventory()
    fields = {"block_roles", "block_lon_index", "block_lat_index", "c108_history", "static_status"}
    assert roster.proposal([{k: r[k] for k in fields} for r in static]) == roster.proposal(static)


def test_blocks_and_reserve_scope():
    rows = roster.load_roster()
    groups = defaultdict(set)
    for row in rows:
        groups[roster.block(row)].add(row["candidate_split"])
        if row["candidate_split"] == "test":
            assert row["block_roles"] == "reserved"
            assert row["c108_history"] == "rolling_653_listed"
            assert not row["source"]
    assert all(len(roles) == 1 for roles in groups.values())
    assert Counter(next(iter(v)) for v in groups.values()) == {"train": 73, "dev": 10, "test": 24}
    assert all(
        {int(r["njsc"]) for r in rows if r["candidate_split"] == role} == roster.TEXTURES
        for role in ("train", "dev", "test")
    )
    report = roster.summary(rows)
    assert report["old_reserve20"]["sites"] == 150
    assert report["old_reserve20"]["blocks"] == 20
    assert report["old_reserve20"]["western_gap"] == 0
    assert report["candidate_split/test"]["western_gap"] == 0
    assert report["all"]["warning_any"] == 46


def test_changed_station_metadata_rejected(tmp_path):
    rows = roster.load_roster()
    rows[0]["candidate_split"] = "train"
    with pytest.raises(ValueError, match="candidate split"):
        roster.validate(rows)
    path = tmp_path / "changed.tsv"
    roster.write_table(path, rows)
    with pytest.raises(ValueError, match="changed proposal"):
        roster.load_roster(path)
