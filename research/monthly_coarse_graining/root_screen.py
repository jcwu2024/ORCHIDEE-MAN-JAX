"""Read a fixed panel of v6 training checkpoints, without integrating the model."""

import argparse
import json
import pickle
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from .paired_cost import pin

YEARS = (1963, 1990, 2004)


def unpack(data, row):
    import numpy as np

    from .audit_v6 import DIFF, V6, digest, require

    require(digest(data) == row["checkpoint_sha256"], "manifest checkpoint digest")
    bundle = pickle.loads(data)
    site, year = row["landpoint_id"], row["year"]
    require(
        bundle["schema_version"] == "daily_teacher_year_end_checkpoint_v2"
        and bundle["data_release_id"] == "pft14-daily-teacher-v6"
        and bundle["teacher_git_head"] == V6
        and bundle["landpoint_id"] == site
        and bundle["end_year"] == year,
        (site, year),
    )
    state = bundle["state"]
    require(int(state.tstep) == 17519, "annual checkpoint")
    f = state.fields_by_component
    h = f["hydrol_previous_step_state"]
    weights = np.asarray(h["nroot"])
    require(weights.shape == (1, 14, 11), weights.shape)
    root = weights[0, 13]
    require(np.isfinite(root).all() and root[0] == 0 and (root >= 0).all(), (site, year))
    ids = np.flatnonzero(root > 0)
    if ids.size:
        np.testing.assert_allclose(root.sum(), 1.0, rtol=0, atol=1e-10)
    wet = float(f[DIFF]["humrel"][0, 13])
    us = np.asarray(h["us"])[0, 13]
    np.testing.assert_allclose(us.sum(), wet, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(us[:, root == 0], 0.0)
    return dict(
        site=site,
        year=year,
        layers=len(ids),
        single=int(ids[0] + 1) if len(ids) == 1 else 0,
        mask=sum(1 << int(i) for i in ids),
        wet=wet,
        top_weight=float(root[1]),
        lai=float(f[DIFF]["lai"][0, 13]),
        cover=float(f[DIFF]["veget_max"][0, 13]),
        size=len(data),
        sha256=row["checkpoint_sha256"],
    )


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import MANIFEST, digest, require, write_csv

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "cpu")
    raw = (args.root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    require(
        digest(raw) == MANIFEST
        and json.loads((args.archive / "teacher-storage.json").read_bytes())["dataset_manifest_sha256"] == MANIFEST,
        "manifest",
    )
    plan = {}
    for row in json.loads(raw)["shards"]:
        if row["year"] in YEARS and row["temporal_split"] == row["spatial_split"] == "train":
            plan.setdefault(row["landpoint_id"], {})[row["year"]] = row
    require(len(plan) == 535 and all(sorted(v) == list(YEARS) for v in plan.values()), "training sites")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    t = perf_counter()
    with (args.output / "progress.jsonl").open("x", encoding="utf8") as log:
        for i, (site, years) in enumerate(sorted(plan.items()), 1):
            path = args.archive / "points" / (site + ".sqlite")
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                for year in YEARS:
                    row = years[year]
                    (data,) = db.execute("SELECT data FROM assets WHERE path=?", (row["checkpoint"],)).fetchone()
                    rec = unpack(data, row)
                    rows.append(rec)
                    print(json.dumps(rec), file=log)
            if i % 50 == 0 or i == 5:
                log.flush()
                print(i, round(perf_counter() - t, 2), flush=True)
    write_csv(args.output / "states.csv", rows)
    meta = dict(
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        manifest=MANIFEST,
        years=YEARS,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        bytes_read=sum(r["size"] for r in rows),
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
