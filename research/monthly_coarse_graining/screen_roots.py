"""Read only spatial AND temporal training years of the original paper history."""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

from .audit_v6 import MANIFEST, digest, require, write_csv

YEARS = tuple(range(1961, 2005))
FIELDS = "BM_ALLOC_ROOT ROOT_M ROOT_TURN SAP_M_BE HEART_M_BE LAI AGE GPP NPP VEGET_MAX".split()
PAR = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME", "S0", "EXT_COEFF", "ECUREUIL", "LEAFAGECRIT")
SECONDS = 365 * 86400


def training_sites(manifest):
    require(digest(manifest) == MANIFEST, "unexpected split manifest")
    rows = json.loads(manifest)["shards"]
    selected = {}
    for row in rows:
        if row["spatial_split"] == row["temporal_split"] == "train":
            selected.setdefault(row["landpoint_id"], []).append(row["year"])
    require(
        len(selected) == 535 and all(tuple(sorted(y)) == YEARS for y in selected.values()), "incomplete train split"
    )
    return sorted(selected)


def read_history(path, year):
    blob = path.read_bytes()
    with h5py.File(io.BytesIO(blob), "r") as ds:
        t = ds["time_counter"]
        require(t.attrs["calendar"] == b"noleap" and t.attrs["units"] == b"seconds since 1961-01-01 00:00:00", path)
        require(float(t[0]) == (year - 1961 + 0.5) * SECONDS and float(ds["veget"][13]) == 14, path)
        values = {}
        for key in FIELDS:
            v = ds[key]
            require(v.shape == (1, 14, 1, 1) and "scale_factor" not in v.attrs and "add_offset" not in v.attrs, path)
            x = float(v[0, 13, 0, 0])
            require(np.isfinite(x) and abs(x) < 1e20, (path, key))
            values[key] = x
        return dict(
            year=year, step=year - 1960, lon=float(ds["lon"][0]), lat=float(ds["lat"][0]), **values, sha256=digest(blob)
        )


def read_site(task):
    root, site = task
    ref = resolve_paper_landpoint_reference(root, site)
    require(ref.layout == "raw_server_copy", site)
    deck = {
        k.strip(): v.strip()
        for line in ref.used_run_def.read_text().splitlines()
        if "=" in line and not line.lstrip().startswith("#")
        for k, v in [line.split("=", 1)]
    }
    parameters = {k: float(deck[k + "__00014"]) for k in PAR}
    parameters.update({k: float(deck[k]) for k in ("MIN_LTOLSR", "MAX_LTOLSR", "F_FRUIT")})
    rows = []
    for y in YEARS:
        rec = read_history(ref.output_dir / f"stomate_history_{y}.nc", y)
        rows.append(dict(site=site, **rec))
    require(len({(r["lon"], r["lat"]) for r in rows}) == 1, site)
    return dict(site=site, **parameters, deck=digest(ref.used_run_def.read_bytes())), rows


def scan(root, output, workers):
    ids = training_sites((root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes())
    require(not output.exists(), "use a new evidence directory")
    all_rows, sites = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (params, rows) in enumerate(pool.map(read_site, [(root, s) for s in ids]), 1):
            sites.append(params)
            all_rows.extend(rows)
            if i % 50 == 0 or i == len(ids):
                print(i, len(all_rows), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "fortran_train.csv", all_rows)
    write_csv(output / "parameters.csv", sites)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    scan(args.root, args.output, args.workers)
