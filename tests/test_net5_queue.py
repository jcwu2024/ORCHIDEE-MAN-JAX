"""No production or local runtime data needed for expansion-planning regressions."""

from collections import Counter

import pytest

from research.monthly_coarse_graining import net5_inventory as inv
from research.monthly_coarse_graining import net5_queue as q


def roster():
    raw = inv.index(inv.table(inv.HERE / "MULTISOIL_ROSTER.tsv", inv.ROSTER), 669)
    old = inv.index(inv.table(inv.HERE / "TEACHER50_STATIONS.tsv", inv.STATIC), 669)
    return raw, old


def candidates():
    raw, old = roster()
    d7 = inv.index(inv.d7table("USE"), 19)
    return [
        dict(
            site=s,
            usda=int(r["njsc"]),
            default=int(r["default_soil"]),
            lat=int(r["latitude"]),
            lon=int(r["longitude"]),
            block=(r["block_lon_index"], r["block_lat_index"]),
            air_C=float(r["tmean_C_1961"]),
            tmin_K=float(r["tmin_K_1961"]),
            rain_mm=float(r["rain_mm_yr_1961"]),
            alert35=int(r["cold_or_snow_1961"]),
            alert15=int(r["cold_or_snow_1996"]),
            role=inv.category(r, old[s], d7),
        )
        for s, r in inv.pure_blocks(raw, old).items()
    ]


def test_old_roles_precede_draft_and_internal_stations_stay_out():
    raw, old = roster()
    pure = inv.pure_blocks(raw, old)
    assert len(pure) == 219
    assert inv.OVERLAP.isdisjoint(pure)
    other = next(x for x in raw.values() if x["candidate_split"] == "train" and x["block_roles"] == "test")
    with pytest.raises(ValueError, match="pure"):
        inv.category(other, old[other["site"]], {})
    raw["021.0-111.0"]["block_roles"] = "confirm"
    with pytest.raises(ValueError, match="historical"):
        inv.pure_blocks(raw, old)


def test_exceptions_are_preserved():
    m = {x["site"]: x["role"] for x in candidates()}
    assert {s for s, k in m.items() if k == "diagnostic_only"} == inv.HOLDOUT_DIAGNOSTIC
    assert m["249.0-113.0"] == "freeze_pending"
    assert m["249.0-111.0"] == "legacy_review"
    assert m["221.0-087.0"] == "failed_pair"
    assert m["221.0-089.0"] == "ready_strict"
    assert m["281.0-089.0"] == "failed_pair"
    assert m["281.0-087.0"] == "ready_method"
    assert m["319.0-073.0"] == "ready_method"
    assert m["255.0-101.0"] == m["277.0-105.0"] == "late_divergence"
    assert m["083.0-113.0"] == "forcing_alert"
    assert m["329.0-081.0"] == "static_pending"
    assert Counter(m.values())["ready_method"] == 6


def test_queue_is_unique_deterministic_and_scores_no_dynamic_target():
    stations = candidates()
    result = q.priority(stations)
    assert result == q.priority([dict(r, AGB2010=1000) for r in reversed(stations)])
    assert len(result) == len({r["site"] for r in result}) == 131
    assert Counter(r["batch"] for r in result) == {"B01": 48, "B02": 38, "B03": 45}
    assert all(r["run_enabled"] == 0 and r["scenario"] == "space50" and r["arm"] == "base" for r in result)
    assert {r["site"] for r in result}.isdisjoint(set(inv.LATE) | set(inv.KNOWN) | inv.HOLDOUT_DIAGNOSTIC)
    groups = {x["group"]: x for x in q.coverage(stations, result)}
    assert groups["through_B02"]["stations"] == 100
    assert groups["through_B01"]["blocks"] == groups["pure"]["blocks"] == 28
    assert groups["legacy_review"]["usda2"] == 70
    assert groups["new_pair"]["usda3"] == 37 and groups["new_pair"]["usda5"] == 24
    with pytest.raises(ValueError, match="duplicate"):
        q.priority(stations + [next(x for x in stations if x["role"] == "diagnostic_only")])
    next(x for x in stations if x["role"] == "new_pair")["alert15"] = 1
    with pytest.raises(ValueError, match="unresolved"):
        q.priority(stations)


def test_read_only_preflight_rejects_missing_and_does_not_open_npz(tmp_path, monkeypatch):
    member = tmp_path / "labels.npz"
    with pytest.raises(ValueError, match="metadata"):
        inv.checked(member, "f" * 64)
    with pytest.raises(ValueError, match="entry"):
        inv.inventory({member: "f" * 64}, tmp_path)
    member.write_bytes(b"test")

    def forbidden(*args, **kw):
        raise AssertionError("payload opened")

    monkeypatch.setattr(type(member), "open", forbidden)
    assert inv.inventory({member: "0" * 64}, tmp_path)["bytes"] == 4


def test_budget_counts_native_both_paths_and_no_quota_claim():
    sample = q.samples()
    assert len(sample) == 8
    estimates = {x["scope"]: x for x in q.costs(sample)}
    line = estimates["target100"]
    assert line["sites"] == 86 and line["paired_years"] == 4300
    assert line["native_h"] < line["if_reusable_h"] < line["cpu_h"]
    assert estimates["100_fresh_equivalent"]["N_files"] == 600
    assert estimates["B01_total"]["members"] == 48 * 495
    assert estimates["B01_total"]["E_files"] == 48 * 505
    check = q.headroom(90 * q.GIB, None, sample, 48)
    assert not check["E_above_runtime_gate"] and check["N_fits"] is None
    assert not check["quota_entries_checked"]
