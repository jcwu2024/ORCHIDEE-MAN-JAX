import os
from pathlib import Path

import pytest

from research.monthly_coarse_graining import teacher50_inventory as inventory


def test_frozen_roster_and_candidate_order():
    rows = inventory.load_inventory()
    lookup = {r["site"]: r for r in rows}
    assert len(lookup) == 669
    assert len(set(inventory.candidate_sites(rows))) == 84
    long = inventory.candidate_sites(rows, priority="P1_train24")
    short = inventory.candidate_sites(rows, priority="P2_train6")
    extra = inventory.candidate_sites(rows, priority="P3_unused26")
    assert len(long) == 35 and len(short) == 23 and len(extra) == 26
    assert len({(lookup[s]["block_lon_index"], lookup[s]["block_lat_index"]) for s in extra}) == 6
    assert [int(lookup[s]["historical_rank"]) for s in extra] == list(range(32, 58))
    assert all(s in long for s in ("281.0-103.0", "021.0-111.0", "189.0-093.0", "313.0-079.0"))
    assert set(short[-3:]) == {"083.0-113.0", "249.0-111.0", "273.0-101.0"}
    assert inventory.block("021.0-111.0") == (-16, 2)


def test_reject_changed_roster_before_any_parameter_lookup(tmp_path):
    clone = tmp_path / "changed.tsv"
    clone.write_bytes(inventory.TABLE.read_bytes().replace(b"281.0-103.0", b"281.0-105.0"))
    with pytest.raises(ValueError, match="unverified station inventory"):
        inventory.load_inventory(clone)


def test_historical_status_is_preserved_without_promoting_failures():
    rows = inventory.load_inventory()
    lookup = {r["site"]: r for r in rows}
    candidates = set(inventory.candidate_sites(rows))
    for site in ("219.0-109.0", "221.0-107.0"):
        assert lookup[site]["failure_category"] == "leaf_floor"
        assert lookup[site]["labels6_c108"] == "failed"
        assert site not in candidates
    for site, category in (("319.0-055.0", "warm_forcing"), ("247.0-113.0", "warm_soil"), ("331.0-065.0", "warm_soil")):
        assert lookup[site]["failure_category"] == category
        assert site not in candidates
    assert lookup["083.0-113.0"]["base48_c108"] == "failed"
    assert lookup["249.0-111.0"]["labels24_c108"] == "failed"
    assert lookup["249.0-111.0"]["base48_c108"] == "admitted"
    assert lookup["273.0-101.0"]["labels24_c108"] == "blocked_by_base48"
    assert lookup["329.0-081.0"]["static_status"] == "not_screened"
    assert lookup["329.0-081.0"]["c108_history"] == "early_pilot_not_rolling"
    assert "329.0-081.0" not in candidates
    cold = {r["site"] for r in rows if r["cold50"] == "base_physical_and_hybrid_50y"}
    assert cold == {"021.0-111.0", "189.0-093.0", "313.0-079.0"}
    assert {r["site"] for r in rows if r["labels25_cold"] == "admitted"} == cold
    assert lookup["281.0-103.0"]["labels25_cold"] == "not_started"
    assert all(r["labels25_cold"] == "not_queried" for r in rows if r["labels6_c108"] == "not_queried")


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("block_roles", "train|confirmation|confirm", "protected candidate"),
        ("static_status", "not_screened", "frozen static totals"),
        ("longitude", "0", "station coordinates"),
    ],
)
def test_reject_candidate_corruption(field, value, message):
    rows = inventory.load_inventory()
    candidate = next(r for r in rows if r["priority"] == "P3_unused26")
    candidate[field] = value
    with pytest.raises(ValueError, match=message):
        inventory.candidate_sites(rows)


def test_rebuild_from_historical_metadata_only(monkeypatch):
    source_root = os.environ.get("ORCHIDEE_REPO_ROOT")
    if not source_root:
        pytest.skip("canonical project root needed to rebuild historical metadata")
    root = Path(source_root)
    allowed = {
        ((root / inventory.BASE if "/" in name else inventory.HERE) / name).resolve() for name in inventory.FROZEN
    }
    read_bytes = Path.read_bytes
    calls = set()

    def guarded_read(path):
        resolved = path.resolve()
        assert resolved in allowed
        calls.add(resolved)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    rows = inventory.build_inventory(root)
    assert calls == allowed
    assert rows == inventory.load_inventory()
    start, forcing = inventory.candidate_assets(root, rows)
    assert set(start) == set(inventory.candidate_sites(rows))
    assert all(not missing for missing in start.values())
    assert not forcing
