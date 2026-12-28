"""Portable D11 ledgers only. No data shards, simulated trajectories or device calls."""

import csv
import json
from collections import Counter

import pytest

from research.monthly_coarse_graining import canopy_figure as figure
from research.monthly_coarse_graining import canopy_release as release


def table(name):
    path = release.pool.HERE / f"CANOPY_{name}.tsv"
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", strict=True))


def test_final_epoch_coverage():
    here = release.pool.HERE
    release.check(here)
    meta = json.loads((here / "CANOPY_MANIFEST.json").read_bytes())
    assert meta["run"]["scores"] == release.SCORES
    assert meta["slurm"]["job"] == release.JOB and meta["slurm"]["state"] == "COMPLETED"
    assert meta["slurm"]["estimated_cny"] < meta["slurm"]["approved_cny"]
    rows = table("COVERAGE")
    seed, groups = release.pool.groups("F")
    assert seed == meta["seed"]
    assert [(int(r["batch"]), int(r["size"]), r["site"]) for r in rows] == [
        (i, len(batch), s) for i, batch in enumerate(groups, 1) for s in batch
    ]
    assert len(rows) == len({r["site"] for r in rows}) == 363 and len(groups[-1]) == 3
    for arm, expected in (("m96", 359), ("intraday", 363)):
        r = meta["run"]["arms"][arm]
        assert r["parent"] == release.data.manifest()["fit"][arm + "-J"]
        assert r["eval"] == meta["score_inputs"][arm + "-F"]
        assert r["step"] == (90 if arm == "m96" else 91)
        assert sum(int(x[arm + "_update"]) for x in rows) == r["full_update"] == expected
        for x in rows:
            used = int(arm == "intraday" or x["batch"] != "34")
            assert int(x[arm + "_update"]) == used
            assert int(x[arm + "_days_in_update"]) == 18250 * used


def test_release_denominators_and_common_sites():
    meta = json.loads((release.pool.HERE / "CANOPY_MANIFEST.json").read_bytes())
    failed = table("FAILURES")
    counts = Counter((r["mode"], r["model"]) for r in failed)
    assert len({(r["mode"], r["model"], r["site"]) for r in failed}) == len(failed) == 44
    assert all(r["site"] in release.data.plan.DEV and r["reason"] for r in failed)
    own = {(r["reference"], r["mode"], r["model"]): r for r in table("OWN")}
    stats = table("METRICS")
    assert len(own) == 20 and len(stats) == 44
    for r in stats:
        mode, name, ref = r["mode"], r["model"], r["reference"]
        row = own[ref, mode, name]
        assert r["paired"] == row["paired"] and r["success"] == row["success"]
        assert int(r["common"]) <= int(row["paired"]) <= int(row["refs"]) <= int(row["total"])
        assert int(r["success"]) + counts[mode, name] == int(row["total"]) == 68
        common = set(meta["common"][f"{r['scope']}/{ref}/{mode}"])
        assert not any(t["site"] in common and (t["mode"], t["model"]) == (mode, name) for t in failed)
    common = meta["common"]
    assert set(common["F/native/strict"]) - set(common["history/native/strict"]) == {"167.0-101.0"}
    assert len(table("CASES")) == 40
    for r in table("CHANGES"):
        assert sum(int(r[k]) for k in ("improved", "worse", "tied")) == int(r["common"])


def test_figure_rejects_mismatched_panel(tmp_path):
    src = release.pool.HERE / "CANOPY_CHANGES.tsv"
    p = tmp_path / "changes.tsv"
    p.write_bytes(src.read_bytes())
    common = json.loads((release.pool.HERE / "CANOPY_MANIFEST.json").read_bytes())["common"]

    def bind():
        run = dict(
            arms=release.pool.ARMS,
            tables=dict(changes=release.pool.digest(p)),
            summary={key: dict(common=sites) for key, sites in common.items()},
        )
        path = tmp_path / "run.json"
        path.write_text(json.dumps(run), encoding="utf8")
        pin = release.pool.digest(path)
        (tmp_path / "complete.json").write_text(json.dumps(dict(report=pin)), encoding="utf8")
        return pin

    points = figure.rows(tmp_path, bind())
    assert set(points) == {"strict", "signed"} and all(len(rows) == 16 for rows in points.values())
    common["m96/native/strict"].pop()
    with pytest.raises(ValueError, match="unpaired change"):
        figure.rows(tmp_path, bind())
