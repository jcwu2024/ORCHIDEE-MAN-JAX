"""Cross-check the current main directory and its two *secondary* 7-day natural trajectories.

As with the primary comparison, this module opens only physical inputs/outputs for
explicitly authorised station IDs. Never concatenate a second run onto the first.
"""

import argparse
import csv
import gzip
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import archive, baseline, compare, evidence, ledger, oracle, references
from . import inventory as inv

INDEX = Path("outputs/reviews/main-physics-20261228/unresolved-68-and-reference/reference")
FAMILY = ("255.0-101.0", "277.0-105.0")
DIRECTORY = "41eafb3a6de8c5bb032318896e2dc2a963dbdbee75d7c9616b6a479f687b3bcd"
YEARS = "f33ed5043c09d70163d4a3cf8913056351216001122853ef138a73c689b91f03"


def sources(root):
    master = inv.pinned(root / INDEX / "current-full.csv", DIRECTORY)
    years = gzip.decompress(inv.pinned(root / INDEX / "checksums.csv.gz", YEARS))
    entries = list(csv.DictReader(master.decode("utf-8-sig").splitlines()))
    stamps = list(csv.DictReader(years.decode("utf-8-sig").splitlines()))
    links = {(x["site"], x["path"], int(x["year"])): x for x in stamps}
    verify(
        len(entries) == len(set((r["site"], r["secondary"]) for r in entries)) == 67
        and len(stamps) == len(links) == 3350
        and sorted(r["site"] for r in entries if r["secondary"] == "1") == list(FAMILY),
        "index",
    )
    return entries, links


def authorised(index, row):
    p = row["paper"]
    verify(row["isolation"] != "test" and row["reference"] and row["site"] == index["site"], "no holdout route")
    expected = dict(
        access="compare_only",
        trajectory="natural",
        pft="14",
        original_calibration="1",
        start_year="1961",
        end_year="2010",
        first_k="1",
        end_k="876000",
        calendar="noleap",
        seconds="1800",
        cold="NONE x 3",
        precision="CPU x64",
        current_tree=references.ENGINE,
        full_50y_half_hour_verified="0",
        training_authorized_by_index="0",
        physics=references.ENGINE,
        source_sha256=references.SOURCE,
        config_sha256=p["config"],
        original_def_sha256=p["original_sha"],
        annual_years="50",
    )
    verify(
        all(index[k] == v for k, v in expected.items())
        and [float(index[k]) for k in references.PARAMS] == p["parameter_readback"] + [p["arjv"]]
        and (float(index["site_lon"]), float(index["site_lat"])) == (row["longitude"], row["latitude"]),
        "natural bounds",
    )
    verify(index["block_days"] in ("7", "28") and index["secondary"] in ("0", "1"), "index shape")
    if index["secondary"] == "1":
        verify(row["site"] in FAMILY and index["block_days"] == "7", "secondary")


def year28(root, z, meta, links):
    s = z["site"]
    verify(
        meta["schema"] == "28d"
        and z["effective_deck_sha"] == meta["deck"]
        and z["platform"] == meta["platform"]
        and z["record_sha256"] == meta["pin"]
        and z["secondary"] == "0",
        "28 day identity",
    )
    for i, y in enumerate(oracle.YEARS):
        sub = z["folder"] + "/" + str(y)
        a = links.pop((s, sub, y))
        verify(
            a["annual"] == meta["years"][str(y)] and [a["day1"], a["state"]] == meta["stocks"][i], "28d state digests"
        )
        # Reads of the physical year journal suffice: ledger pins were checked while packing native/.
        v = json.loads(inv.pinned(root / sub / "year.json", a["annual"]))
        verify(v["daily"] == a["daily"] and v["final"] == a["state"], "28d ledger digest")


def year7(root, z, row, links):
    secondary = z["secondary"] == "1"
    s = z["site"]
    verify(
        (root / z["folder"]).resolve().is_relative_to(root / "outputs/reviews")
        and z["effective_deck_sha"] in [row["paper"]["local"], row["paper"]["deck"]]
        and z["platform"] == "Windows",
        "7d source",
    )
    path = root / z["folder"]
    journal = json.loads(inv.pinned(path / z["record"], z["record_sha256"]))
    runtime = journal["run_identity"]
    references.runtime(runtime["runtime"])
    verify(
        runtime["initial_source"] == journal["initial_state"] == "cold-start"
        and journal["landpoint_id"] == s
        and journal["compiled_day_block_size"] == 7
        and journal["ready_for_requested_years"]
        and journal["start_year"] == 1961
        and journal["days_per_year"] == [365] * 50
        and journal["requested_years"] == len(journal["years"]) == len(runtime["years"]) == 50,
        "7d full",
    )
    days = []
    states = []
    for i, y in enumerate(oracle.YEARS):
        a = links.pop((s, z["folder"], y))
        r = journal["years"][i]
        verify(
            a["annual"] == (z["record_sha256"] if i == 0 else "")
            and not a["day1"]
            and r["year"] == y
            and r["ready_for_requested_days"]
            and r["closed_modelout_days"] == 365
            and r["source_clock"]
            == dict(calendar="noleap", date0=715765.0, dt=1800.0, first_istp=17520 * i + 1, last_istp=17520 * (i + 1))
            and r["handoff_gap_count_before_year"] == (0 if i else None),
            "7d continuity",
        )
        x = baseline.array(inv.pinned(path / z["daily"].format(year=y), a["daily"]))
        verify(len(x) == 24 and all(v.shape == (365,) and np.isfinite(v).all() for v in x.values()), "daily packet")
        days.append(
            np.column_stack(
                [
                    x["GPP"],
                    x["NPP"],
                    0.02 * sum(x[k] for k in references.AG),
                    0.02 * sum(x[k] for k in references.BG),
                    x["MAINT_RESP"],
                    x["GROWTH_RESP"],
                ]
            )
        )
        if a["state"]:
            inv.pinned(path / z["checkpoint_pattern"].format(year=y), a["state"])
            states.append(y)
    verify(len(states) == int(z["checkpoint_years"]) and (secondary or len(states) == 50), "7d states")
    v = np.concatenate(days)
    verify(abs(v[:, 0] - v[:, 4] - v[:, 5] - v[:, 1]).max() < 1.0e-8, "daily NPP")
    return v, states


def selected(batch, source, receipt):
    file = batch / "seals" / (source + ".tar")
    archive.transported(batch, file)
    verify(
        receipt["site"] in FAMILY and receipt["status"] == "completed" and receipt["role"] == "train", "secondary scope"
    )
    with tarfile.open(file, "r:") as t:
        buf = t.extractfile("train/" + receipt["site"] + "/evidence.zip").read()
    verify(sha(buf) == receipt["pin"], "compact receipt")
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        r = json.loads(z.read("run.json"))
        raw = z.read("plain/daily.npz")
    verify(r["site"] == receipt["site"] and r["retained"]["plain/daily.npz"] == sha(raw), "ledger binding")
    return cold.ledger(baseline.array(raw), receipt["seed"])[:, :6]


def compare_six(control, trial):
    verify(control.shape == trial.shape == (18250, 6), "six-field comparison")
    delta = trial - control
    de = delta[364::365, 2:4]
    stocks = np.vstack([np.zeros(2), de])
    bad = np.flatnonzero((control[:, 0] == 0) != (trial[:, 0] == 0))
    y0 = 365 * 43
    daily = compare.six_fields(control, trial)
    return dict(
        daily=daily,
        end=de[-1].tolist(),
        max_end=abs(de).max(0).tolist(),
        growth=abs(np.diff(stocks, axis=0)).max(0).tolist(),
        first_zero_flip=int(bad[0]) + 1 if len(bad) else None,
        net15=(de[-1] - de[34]).tolist(),
        end2004=de[43].tolist(),
        year2004=compare.six_fields(control[y0 : y0 + 365], trial[y0 : y0 + 365]),
    )


def validate(root, batch, target):
    stations, links = sources(root)
    plan, _, annual = references.read(root, batch)
    checked, parents = evidence.read_all(batch)
    original = baseline.oracles(batch)
    official = {}
    extra = {}
    for z in stations:
        s = z["site"]
        row = plan["sites"][s]
        authorised(z, row)
        meta, x = baseline.native(batch, row)
        if z["block_days"] == "28":
            year28(root, z, meta, links)
        else:
            v, states = year7(root, z, row, links)
            if z["secondary"] == "1":
                candidate = selected(batch, parents[s], checked[s])
                verify(
                    meta["platform"] == checked[s]["host"] == "Linux" and z["use"] == "paired_diagnostic_only",
                    "platform",
                )
                f = original[s]
                extra[s] = dict(
                    states=states,
                    record=z["record_sha256"],
                    current=meta["pin"],
                    compact=checked[s]["pin"],
                    windows_paper=oracle.original_score(oracle.year_means(v), f[1]),
                    linux_paper=oracle.original_score(oracle.year_means(x), f[1]),
                    windows_end_paper=(v[-1, 2:4] - f[2][-1]).tolist(),
                    linux_end_paper=(x[-1, 2:4] - f[2][-1]).tolist(),
                    linux_minus_windows=compare_six(v, x[:, :6]),
                    compact_minus_windows=compare_six(v, candidate),
                    compact_minus_linux=compare_six(x[:, :6], candidate),
                )
                continue
            np.testing.assert_array_equal(v, x)
        score = oracle.original_score(oracle.year_means(x), original[s][1])
        np.testing.assert_allclose(oracle.year_means(x), annual[s], rtol=0, atol=1.0e-10)
        verify(
            (score["annual"], score["series"]) == (int(z["annual_in"]), int(z["series_in"]))
            and score["passed"] == (z["use"] == "nominal_stock_and_flux_comparison"),
            "main decision",
        )
        official[s] = dict(
            daily=meta["daily"],
            record=z["record_sha256"],
            gate=score["passed"],
            schema=meta["schema"],
            platform=z["platform"],
        )
    verify(not links and set(official) == set(annual) and sorted(extra) == list(FAMILY), "coverage")
    result = dict(
        index=DIRECTORY,
        checksums=YEARS,
        primary=official,
        secondary=extra,
        individual_years=3350,
        training=False,
        release=False,
        assimilation=False,
    )
    print(target, evidence.write_once(target, ledger.dump(result)))
    for s, x in extra.items():
        for k in ("linux_minus_windows", "compact_minus_windows", "compact_minus_linux"):
            y = x[k]
            print(s, k, y["daily"]["first_failed_day"], y["daily"]["zero_mismatch"], y["end"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "target"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    validate(args.root, args.batch, args.target)
