"""Fast checks on the released metadata. Do not require external teacher assets."""

import csv
import json

import pytest

from research.monthly_coarse_graining import teacher50_inventory as inventory
from research.monthly_coarse_graining import teacher50_report as report


def release():
    return json.loads((report.HERE / "TEACHER50_MANIFEST.json").read_bytes())


def rows(name):
    with (report.HERE / f"TEACHER50_{name}.tsv").open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def test_release_has_every_control_and_distinct_verified_training_pins():
    record = release()
    assert record["roster"] == report.sha(inventory.TABLE)
    assert record["coverage"] == report.sha(report.HERE / "TEACHER50_PARAMETER_COVERAGE.tsv")
    for name, digest in record["tables"].items():
        report.asset(report.HERE / f"TEACHER50_{name}", digest)
    assert len(record["jobs"]) == 13
    assert len({j["report"] for j in record["jobs"].values()}) == 13
    for site in report.store.SITES:
        entry = record["sites"][site]
        assert record["jobs"][f"{site}/accept01"]["report"] == entry["accept"]
        splits = entry["split"]
        assert [(r["days"], r["files"], r["later_arrays"]) for r in splits.values()] == [
            (12775, 90, 0),
            (14600, 102, 0),
        ]
        assert splits["1995"]["index"] != splits["2000"]["index"]
    checks = rows("CHECKS")
    assert [(r["site"], r["arm"]) for r in checks] == [(s, a) for s in report.store.SITES for a in report.store.ARMS]
    assert all(float(r["first_max_abs"]) == 0 and int(r["days"]) == 18250 for r in checks)
    assert [r["base50_max_abs"] for r in checks if r["arm"] == "base"] == ["0.0", "0.0"]
    assert [r["D1_25y_max_abs"] for r in checks if r["site"] == report.SITE_A] == ["0.0"] * 5


def test_budget_counts_the_pilot_once_and_excludes_diagnostic_probes():
    record = release()
    costs = rows("COST")
    for key, cast in (("cpu_s", float), ("bytes", int), ("files", int)):
        assert sum(cast(c[key]) for c in costs) == record["totals"][key]
    projections = list(report.scenarios(record, inventory.load_inventory()))
    assert report.table(projections) == (report.HERE / "TEACHER50_BUDGET.tsv").read_text(encoding="utf8")
    assert [r["trajectories"] for r in projections] == [175, 290, 370, 490, 590, 420, 500, 724, 876]
    for r in projections:
        assert r["remaining_sites"] + 2 == r["sites"]
        assert r["remaining_trajectories"] + 10 == r["trajectories"]
        assert r["train_years"] + r["dev_years"] == 50 * r["trajectories"]
        assert r["complete_cache"] == 2 and r["suffix_cache"] == (31 if r["sites"] == 35 else 36)
        assert (
            0
            < r["if_cache_core_h_lo"]
            < r["remaining_core_h_lo"]
            < r["remaining_core_h_hi"]
            < r["with_controls_core_h_hi"]
        )
        assert r["additional_GB_hi"] < r["dataset_GB_hi"]
        assert r["with_controls_CNY_hi"] == pytest.approx(
            r["with_controls_core_h_hi"] * report.CN_RATIO * 0.05, abs=0.001
        )


def test_missing_or_changed_assets_and_in_place_republication_are_rejected(tmp_path):
    rendered = {"TEST.tsv": "first\n"}
    report.publish(tmp_path, rendered, True)
    report.publish(tmp_path, rendered, False)
    path = tmp_path / "TEACHER50_TEST.tsv"
    digest = report.sha(path)
    with pytest.raises(ValueError, match="already exists"):
        report.publish(tmp_path, {"NEW.tsv": "test", "TEST.tsv": "changed"}, True)
    assert not (tmp_path / "TEACHER50_NEW.tsv").exists()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed asset"):
        report.asset(path, digest)
    with pytest.raises(ValueError, match="release changed"):
        report.publish(tmp_path, rendered, False)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        report.asset(path, digest)
