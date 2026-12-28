"""Independent physical references, separate from the network or its targets.

Annual definitions and acceptance: main teacher-release-readiness/annual_tools.py.
All four paper means are rechecked on the 65-site overlap. Each of the 1,338
restart biomass readings is tied to a station, calendar endpoint and source digest.
"""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import inventory as inv

PHYSICAL = Path("outputs/reviews/main-physics-20261224/risk-69-and-teacher/census")
FIELDS = ("AGB", "BGB", "GPP", "NPP")
YEARS = tuple(range(1961, 2011))
PINS = {
    "annual-evidence.csv.gz": "aff896e169fd6857ba62eba0c205ce25a3e2ae3bbe39c917ae92bd934f3ee243",
    "station-evidence.csv": "6e80e09ccc81510d0500db8be9c066fcb4ec06197f3f44d776c0764e8cc26999",
    "original-endpoints.csv": "829189fc8d80ca98ee48030465c0b9407e7d2b84ae3b5b68d06d24ea6d66ab62",
    "full-annual.csv": "2a83c60af616010ef98b8175b18e68f3ad593e147ebb97ea36dc72840eeca207",
    "extra-annual.csv": "0bb829445adb670822aeba18c4404e0cd3a39eba19468fff772ba1c94dccb9d5",
    "full-metadata.csv": "0c19d31296ce03938e220ae8ab8a61d365ab720141a7e5ba591949a15258b02e",
    "extra-metadata.csv": "80ca89d1a3796cd939e268ca40793aabf6edb84d0b8e31e4d0ccbe25de8fd253",
    "endpoint-bridge.csv": "8cdba2d087f1097abd6f9e422e717c3d2cd3f452e20a9ab4806eb66d5df7efb3",
}


def catalog(directory, name):
    buf = inv.pinned(directory / name, PINS[name])
    if name.endswith(".gz"):
        buf = gzip.decompress(buf)
    return csv.DictReader(buf.decode("utf-8-sig").splitlines())


def original_score(means, paper):
    """Identical field order, scalar and trajectory rules. Never compare means against endpoints."""
    verify(means.shape == paper.shape == (50, 4) and np.isfinite(means - paper).all(), "science projection")
    delta = means - paper
    error = np.abs(delta)
    ok = error <= 1e-5 + 1e-3 * np.abs(paper)
    bias = delta.sum(0) / np.maximum(np.abs(paper).sum(0), 1e-30)
    rmse = np.sqrt(np.mean(delta**2, axis=0)) / np.maximum(np.sqrt(np.mean(paper**2, axis=0)), 1e-30)
    passed = (np.abs(bias) <= 1.0e-3) & (rmse <= 1.0e-3)
    bad = np.flatnonzero(~ok.all(1))
    return dict(
        passed=bool(ok.all() and passed.all()),
        annual=int(ok.sum()),
        series=int(passed.sum()),
        annual_by_field=ok.sum(0).tolist(),
        first=int(1961 + bad[0]) if len(bad) else None,
        peak=error.max(0).tolist(),
        year=(1961 + error.argmax(0)).tolist(),
        bias=bias.tolist(),
        nrmse=rmse.tolist(),
        peak_signed=delta[error.argmax(0), np.arange(4)].tolist(),
    )


def year_means(series):
    verify(len(series) == 18250 and series.shape[1] in (6, 10), "daily sequence")
    return np.stack([block[:, [2, 3, 0, 1]].mean(0) for block in np.split(series, 50)])


def authenticated(main, site, pin):
    verify(main == main.resolve(), "physical directory")
    parent = main / "development" / site
    meta = json.loads(inv.pinned(parent / "readback.json", pin))
    request = json.loads(inv.pinned(parent / "request.json", meta["run"]))
    proof = json.loads(inv.pinned(parent / "verified.json", meta["receipt"]))
    verify(
        request["site"] == site == meta["site"]
        and request["physics"] == "6219279e75803ed1d36847771e56e18689a55001"
        and proof["return_code"] == 0
        and len(proof["years"]) == 50
        and len(request["clocks"]) == 50,
        "7d scope",
    )
    return parent, meta, request, proof


def validate(root, plan):
    """Build the independent comparison inputs without any observed or learned targets."""
    sites = plan["sites"]
    main = root / inv.MAIN_REF
    old = root / PHYSICAL
    full = main / "full-archive"
    markers = {r["site"]: r["role"] for r in catalog(old, "station-evidence.csv")}
    series = {s: np.full((50, 8), np.nan) for s in sites}
    endings = {s: np.full((2, 2), np.nan) for s in sites}
    hashes = {}
    for r in catalog(old, "annual-evidence.csv.gz"):
        s = r["site"]
        year = int(r["year"])
        verify(year in YEARS and np.isnan(series[s][year - 1961]).all(), "duplicate site-year")
        series[s][year - 1961] = [float(r[k + "_model_" + tag]) for tag in ("F", "J") for k in FIELDS]
    for r in catalog(old, "original-endpoints.csv"):
        s = r["site"]
        year = int(r["year"])
        verify(
            r["status"] == "ok"
            and year in (2009, 2010)
            and int(r["k"]) == (year - 1960) * 17520
            and Path(r["path"].replace("\\", "/")).parent == Path(sites[s]["paper"]["original"]).parent
            and (s, year) not in hashes
            and len(r["sha"]) == 64,
            "restart clock",
        )
        endings[s][year - 2009] = [float(r[k]) for k in FIELDS[:2]]
        hashes[s, year] = r["sha"]
    verify(
        len(hashes) == 1338 and set(series) == set(markers) and np.isfinite(np.stack(list(endings.values()))).all(),
        "Fortran coverage",
    )
    history = {}
    for s, a in series.items():
        score = original_score(a[:, 4:], a[:, :4])
        verify(score["passed"] == (markers[s] == "pass"), "historical science gate " + s)
        history[s] = score["passed"]
    verify(sum(history.values()) == 598, "C108 replication")
    sources = {}
    native = {}
    for name in ("full", "extra"):
        for r in catalog(full, name + "-metadata.csv"):
            s = r["site"]
            verify(
                s not in sources
                and sites[s]["isolation"] != "test"
                and sites[s]["reference"]["full_pin"] == r["run_sha"],
                "independent full archive",
            )
            sources[s] = r
            native[s] = np.full((50, 4), np.nan)
        for r in catalog(full, name + "-annual.csv"):
            s = r["site"]
            i = int(r["year"]) - 1961
            verify(
                0 <= i < 50 and int(r["clock"]) == 17520 * (i + 1) and np.isnan(native[s][i]).all(),
                "main daily ownership",
            )
            np.testing.assert_array_equal(series[s][i, :4], [float(r[k + "_ref"]) for k in FIELDS])
            native[s][i] = [float(r[k + "_phys"]) for k in FIELDS]
    valid = []
    for r in catalog(full, "endpoint-bridge.csv"):
        s = r["site"]
        verify(s in sources and s not in valid and r["physical"] == sources[s]["run_sha"], "full endpoint owner")
        valid.append(s)
        for y in (2009, 2010):
            verify(hashes[s, y] == r[f"paper_{y}_sha"], "restart origin")
            np.testing.assert_allclose(
                endings[s][y - 2009], [float(r[f"{k}_paper_end{y}"]) for k in FIELDS[:2]], rtol=0, atol=1.0e-10
            )
    verify(len(valid) == 63, "28d archive")
    for s, r in sites.items():
        if not r["reference"] or s in sources:
            continue
        verify(r["isolation"] == "dev" and r["reference"]["full_source"] == "main_7d", "dev case")
        p, m, request, proof = authenticated(main, s, r["reference"]["full_pin"])
        data = json.loads((p / "annual.json").read_bytes())
        verify(
            data["run_identity"] == request["identity"]
            and data["compiled_day_block_size"] == 7
            and data["initial_state"] == "cold-start"
            and len(data["years"]) == 50,
            "dev input",
        )
        for y in (2009, 2010):
            b = m["endpoints"][str(y)]
            verify(hashes[s, y] == b["restart_sha"], "dev endpoint origin")
            np.testing.assert_allclose(endings[s][y - 2009], b["values"], rtol=0, atol=1.0e-10)
        a = []
        for i, z in enumerate(data["years"]):
            verify(z["year"] == YEARS[i] and z["source_clock"] == request["clocks"][i], "year")
            x = z["annual_reference_delta"]
            np.testing.assert_array_equal(series[s][i, :4], [x[k + "_model"]["reference"] for k in FIELDS])
            a.append([x[k + "_model"]["jax"] for k in FIELDS])
        native[s] = np.array(a)
    reviews = {s: original_score(a, series[s][:, :4]) for s, a in native.items()}
    verify(
        len(reviews) == 65
        and sum(r["passed"] for r in reviews.values()) == 56
        and all(
            v["passed"] == (sites[s]["reference"]["full_scientific_check"] == "inside") for s, v in reviews.items()
        ),
        "main replication",
    )
    return series, endings, history, sources, native, reviews, hashes


def run(root, batch):
    p = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    series, ends, history, origins, full, reviews, hashes = validate(root, p)
    dest = batch / "review/oracles"
    dest.mkdir(exist_ok=False)
    chunks = {}
    for group in ("train", "dev", "test"):
        ids = [k for k, r in p["sites"].items() if r["isolation"] == group]
        f = dest / (group + ".npz")
        with f.open("xb") as h:
            np.savez_compressed(
                h,
                site=ids,
                annual=np.stack([series[s][:, :4] for s in ids]),
                ends=np.stack([ends[s] for s in ids]),
                c108_annual_pass=[history[s] for s in ids],
                endpins=np.array([[hashes[s, y] for y in (2009, 2010)] for s in ids]),
            )
        chunks[group] = dict(pin=sha(f.read_bytes()), stations=len(ids))
    info = dest / "current-full.json"
    inv.save(
        info,
        dict(
            passed=sum(x["passed"] for x in reviews.values()),
            sites=reviews,
            annual={k: v.tolist() for k, v in full.items()},
        ),
    )
    report = dict(
        inputs=PINS,
        historical_direct=sum(history.values()),
        historical_total=len(history),
        current=sha(info.read_bytes()),
        main_count=len(reviews),
        current_pass=sum(v["passed"] for v in reviews.values()),
        overlap_annual=len(reviews) * 200,
        overlap_endpoints=len(reviews) * 2,
        origins=dict(Counter(r["runtime"] for r in origins.values())),
        split=chunks,
        columns=FIELDS,
        plan=inv.PLAN,
    )
    inv.save(dest / "verified.json", report)
    print(
        "Fortran / C108 / current full",
        len(series) * 50,
        len(hashes),
        report["historical_direct"],
        report["main_count"],
        report["current_pass"],
        sha(inv.dump(report)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("batch", type=Path)
    a = p.parse_args()
    run(a.root, a.batch)
