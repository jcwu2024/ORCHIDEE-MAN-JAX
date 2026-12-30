"""Cross-check stocks on the already approved C108 train reduction, never use them as state."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import anchors, history, inventory, oracle, secondary
from ..renewal import records
from . import evidence, guard, review, summary

DRIVERS = "outputs/reviews/main-physics-20261228/teacher-release-readiness/development/drivers.json"
CATALOG = "2e943f12522f79afe73405831dd26fd1c25656b14fe990f0d4da39720a865ec7"
INDEX = "4097b325d7e4028ddff253c3c14f64246630d3ad6a1f4abf03850f1bc680cdc3"


def check_catalog(weather, drivers):
    verify([w["year"] for w in weather] == list(oracle.YEARS), "incomplete calendar")
    for w in weather:
        original = drivers[str(w["year"])]
        verify(w["original_sha"] == original["sha"] and w["co2"] == original["co2"], "forcing catalog")


def compare(key, field, actual, ref):
    verify(actual.shape == ref.shape == (50,) and np.isfinite(actual - ref).all(), "stocks")
    delta = actual - ref
    growth = np.diff(actual) - np.diff(ref)
    p, j = int(np.argmax(abs(delta))), int(np.argmax(abs(growth)))
    row = dict(site=key, stock=field, peak_end=delta[p], year_end=p + 1961, peak_growth=growth[j], year_growth=j + 1962)
    for start in (1961, 1995):
        i = start - 1961
        x, y = (v[-1] - v[i] for v in (actual, ref))
        row.update({f"compact_{start}": x, f"C108_{start}": y, f"d_{start}": x - y})
    return row


def analyze(root, write=False):
    home = root / inventory.ROOT / evidence.NEW
    prev = home.parent / "20261228-compact-669/review/history"
    info = records.data(prev / "index.json", INDEX)
    drivers = records.data(root / DRIVERS, CATALOG)
    verify(
        not info["eligible_as_current"]
        and not info["training"]
        and info["tree"] == history.TREE
        and info["index"] == history.HISTORY
        and info["source"] == oracle.PINS["annual-evidence.csv.gz"],
        "C108",
    )
    eligible = review.voted(home, "train")
    verify(set(eligible) == set(sum(evidence.GROUPS[:2], ())), "training comparison only")
    score = home / "assessment-01"
    digest = records.data(score / "report.json", review.ASSESS)["files"]["train/controls.tsv"]
    pins = {
        r["site"]: r["pin"]
        for r in csv.DictReader(
            inventory.pinned(score / "train/controls.tsv", digest).decode().splitlines(), delimiter="\t"
        )
    }
    refs = {
        r["site"]: r
        for r in history.read_csv(root / secondary.INDEX, "C108-669.csv", history.HISTORY)
        if r["site"] in eligible
    }
    rebuilt = history.read_csv(root, anchors.SCREEN, anchors.PIN)
    verify(not any(x["site"] in eligible for x in rebuilt), "reconstructed endpoint available")
    annual = [r for r in oracle.catalog(root / oracle.PHYSICAL, "annual-evidence.csv.gz") if r["site"] in eligible]
    train = info["roles"]["train"]["pin"]
    result = []
    with np.load(io.BytesIO(inventory.pinned(prev / "train.npz", train)), allow_pickle=False) as old:
        for key in eligible:
            y = refs[key]
            (i,) = np.flatnonzero(old["site"] == key)
            path = home / "results" / "nine-01" / "train" / key
            m, pin = records.read(path, guard.CODE, key, "nine", tables=False)
            verify(
                pin == pins[key]
                and m["status"] == "complete"
                and m["job"] == "17804075"
                and y["access"] == "compare_only"
                and y["trajectory"] == "natural"
                and y["training_authorized_by_index"] == "0"
                and y["commit"] == review.ARCHIVE
                and y["physics"] == history.TREE
                and y["receipt_sha256"] == old["receipt"][i]
                and y["platform"] == old["platform"][i] == "Linux"
                and y["calendar"] == "noleap"
                and y["seconds"] == "1800"
                and y["precision"] == "CPU x64"
                and y["first_k"] == "1"
                and y["end_k"] == "876000"
                and y["cold"] == "NONE x 3"
                and y["original_def_sha256"] == m["prior"]["original"]
                and y["prior_used_sha"] == m["prior"]["used"]
                and y["forcing_co2_manifest"] == DRIVERS
                and all(float(y[k]) == v for k, v in m["input"]["effective"].items()),
                key,
            )
            check_catalog(m["input"]["weather"], drivers)
            z = sorted((r for r in annual if r["site"] == key), key=lambda r: int(r["year"]))
            verify(
                [int(r["year"]) for r in z] == list(oracle.YEARS)
                and all(int(r["k_end"]) == (j + 1) * 17520 for j, r in enumerate(z)),
                "clock",
            )
            ref = old["ends"][i]
            np.testing.assert_array_equal(ref, [[float(r[f + "_end"]) for f in ("agb", "bgb")] for r in z])
            now = records.load(path, m, "history")["days"][364::365, 2:4]
            for j, field in enumerate(("AGB", "BGB")):
                row = compare(key, field, now[:, j], ref[:, j])
                row.update(compact_pin=pin, C108_pin=y["receipt_sha256"])
                result.append(row)
                print(key, field, row["d_1961"], row["d_1995"])
    if write:
        out = home / "historical-01"
        out.mkdir()
        report = dict(
            script=sha(Path(__file__).read_bytes()),
            files={"train.tsv": summary.write_rows(out / "train.tsv", result)},
            assessment=review.ASSESS,
            annual=info["source"],
            index=INDEX,
            train=train,
            C108=history.HISTORY,
            code=review.ARCHIVE,
            tree=history.TREE,
            catalog=CATALOG,
            rebuilt=anchors.PIN,
            years_checked=50 * len(eligible),
            remote_drivers_rehashed=False,
            current_pair=False,
            release=False,
            training=False,
        )
        print("receipt", records.write(out / "report.json", records.encode(report)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    analyze(args.root.resolve(strict=True), args.write)
