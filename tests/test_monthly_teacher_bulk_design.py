import csv

import pytest

from research.monthly_coarse_graining import teacher50_inventory as inventory
from research.monthly_coarse_graining import teacher_bulk_design as design


def load_rows():
    with design.TABLE.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def test_frozen_twenty_and_untouched_diagnostic_groups():
    rows = load_rows()
    assert all(not line.endswith("\t") for line in design.TABLE.read_text(encoding="utf8").splitlines())
    assert tuple(row["site"] for row in rows) == inventory.candidate_sites()
    assert design.selected_sites() == tuple(row["site"] for row in rows if row["extra"] == "1")
    assert len(design.selected_sites()) == 20
    assert {row["site"] for row in rows if row["short_transfer"] == "1"} == {
        "285.0-083.0",
        "287.0-109.0",
        "305.0-083.0",
        "253.0-105.0",
    }
    diagnostics = [row for row in rows if row["b18_role"] == "diagnostic"]
    assert {row["site"] for row in diagnostics} == {
        "309.0-089.0",
        "317.0-077.0",
        "301.0-095.0",
        "319.0-099.0",
        "285.0-083.0",
        "297.0-085.0",
        "293.0-085.0",
        "287.0-085.0",
    }
    assert all(row["extra"] == "0" for row in diagnostics)
    assert all(not row["atmosphere_sha256"] for row in rows if row["b18_role"] != "fit")
    assert len(design.EXTRA_ARMS) == 4
    assert all(sum(value != 1 for value in multipliers) == 1 for multipliers in design.EXTRA_ARMS.values())


def test_frozen_feature_table_reproduces_stratified_rank():
    pool = [row for row in load_rows() if row["b18_role"] == "fit"]
    columns = design.PARAMETERS + design.CLIMATE + design.COAST
    features = {row["site"]: tuple(float(row[k]) for k in columns) for row in pool}
    coords = {row["site"]: (int(row["longitude"]), int(row["latitude"])) for row in pool}
    selected, distances, strata, quotas = design.choose(features, coords, 20)
    expected = sorted((row for row in pool if row["extra"] == "1"), key=lambda row: int(row["selection_rank"]))
    assert selected == [row["site"] for row in expected]
    assert len(set(strata[site] for site in selected)) == len(quotas) == 6
    assert quotas == {0: 1, 1: 3, 2: 2, 3: 2, 4: 5, 5: 7}
    for row in expected:
        assert distances[row["site"]] == pytest.approx(float(row["selection_distance"]), rel=5e-12)
    for row in pool:
        assert strata[row["site"]] == int(row["longitude_stratum"])
        assert quotas[strata[row["site"]]] == int(row["stratum_quota"])
    reverse = dict(reversed(list(features.items())))
    assert design.choose(reverse, coords, 20)[0] == selected


def test_selection_reader_rejects_changed_summary(tmp_path, monkeypatch):
    tampered = tmp_path / "TEACHER_BULK_DESIGN.tsv"
    tampered.write_bytes(design.TABLE.read_bytes() + b"\n")
    monkeypatch.setattr(design, "TABLE", tampered)
    with pytest.raises(ValueError, match="changed input metadata"):
        design.selected_sites()


def test_quotas_retain_small_strata_and_respect_capacity():
    strata = {str(i): s for i, s in enumerate([0] + [1] * 3 + [2] * 8)}
    assert design.quotas(strata, 6) == {0: 1, 1: 1, 2: 4}
    assert design.quotas(strata, 12) == {0: 1, 1: 3, 2: 8}
    with pytest.raises(ValueError, match="spatial quota size"):
        design.quotas(strata, 2)
