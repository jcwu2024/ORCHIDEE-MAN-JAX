"""Publish the small D3 physical release tables without touching the original station files."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_inputs as inputs
from . import teacher_bulk_report as release
from .delivery_capture import sha, verify


def validate(checks, rows):
    expected = []
    for r in rows:
        if r["base"]:
            expected.extend((r["site"], "base", arm) for arm in bulk.BASE)
        if r["extra"]:
            expected.extend((r["site"], "extra", arm) for arm in bulk.EXTRA)
    verify(expected and expected == [(v["site"], v["group"], v["arm"]) for v in checks], "accepted rows")
    names = ("live_gC", "npp_gC", "canopy", "soil", "evaporation", "energy", "first_max_abs", "base_max_abs")
    peaks = Counter()
    for v in checks:
        verify((int(v["days"]), int(v["clock"]), int(v["fields"])) == (18250, 876000, 54), "cold coverage")
        verify((v["arm"] == "base") == (v["base_max_abs"] != "NA"), "control availability")
        for k in names:
            if v[k] != "NA":
                error = float(v[k])
                verify(np.isfinite(error) and error >= 0, "nonfinite closure")
                peaks[k] = max(peaks[k], error)
    verify(max(peaks["base_max_abs"], peaks["first_max_abs"]) <= 1.0e-8, "changed control")
    return dict(peaks)


def audit(root, rows):
    """Check the original four multipliers and native first-day control without ever opening a holdout."""
    evidence = {}
    for row in rows:
        site = row["site"]
        if not row["base"]:
            continue
        initial, _ = store.sealed(inputs.inputs(root, site), row["inputs"])
        if site in store.SITES:
            folder = root / bulk.D2 / site / "accept01"
        else:
            folder = inputs.successful(root, site, "accept")
        r, _ = store.sealed(folder, row["base"])
        verify(initial["paper"]["site"] == r["site"] == site and r["inputs"] == row["inputs"], "matched controls")
        nominal = initial["paper"]["parameter_readback"]
        for group in ("base", "extra"):
            if not row[group]:
                continue
            a = r if group == "base" else store.sealed(inputs.successful(root, site, "augment"), row[group])[0]
            verify(a["inputs"] == row["inputs"], "same starts and weather")
            for arm, item in a["arms"].items():
                link = item["link"]
                np.testing.assert_array_equal(link["params"], np.asarray(link["scales"]) * np.asarray(nominal))
                if arm == "base":
                    np.testing.assert_array_equal(link["scales"], np.ones(4))
        native = r.get("native_max_abs")
        if site == store.SITES[0]:
            verify(native is None and r["replayed_elements"] > 0, "021 independent evidence")
        else:
            verify(0 <= native <= 1.0e-8 and r["native_fields"] == 44, "native coverage")
        evidence[site] = dict(
            weather=initial["path"], native_error=native, original_50=r["arms"]["base"]["daily"]["max_abs"]
        )
    return dict(
        native_sites=sum(v["native_error"] is not None for v in evidence.values()),
        native_max_abs=max((v["native_error"] or 0.0) for v in evidence.values()),
        exact_baselines=sum(v["original_50"] == 0 for v in evidence.values()),
        weather=dict(Counter(v["weather"] for v in evidence.values())),
    )


def render(root, first, last):
    a = release.read(root, "P1", first)
    b = release.read(root, "P3", last)
    verify(
        a["sites"] == b["sites"][: len(a["sites"])] and all(b["batches"][k] == v for k, v in a["batches"].items()),
        "P1 roster was replaced",
    )
    verify(a["source"] == b["source"] == release.scripts(release.SOURCES), "D3 release implementation")
    collected = {}
    for name, pin in b["tables"].items():
        raw = (release.folder(root, "P3") / name).read_bytes()
        verify(sha(raw) == pin, "unverified table")
        collected["TEACHER_BULK_" + name.split(".")[0].upper() + ".tsv"] = raw
    checks = list(csv.DictReader(io.StringIO(collected["TEACHER_BULK_CHECKS.tsv"].decode("utf8")), delimiter="\t"))
    peaks = validate(checks, b["sites"])
    accepted = audit(root, b["sites"])
    counts = {}
    for cohort in release.NAMES:
        n = len(release.candidates(cohort))
        counts[cohort] = release.tally(b["sites"][:n])
    verify(counts["P3"] == b["totals"] and counts["P1"] == a["totals"], "cumulative totals")
    detail = dict(
        directory=bulk.OUT.as_posix(),
        P1=first,
        P3=last,
        cumulative=counts,
        peaks=peaks,
        controls=accepted,
        **{
            k: b[k] for k in ("batches", "contract", "design", "files", "tables", "cpu_s", "incomplete_cpu", "d2", "d3")
        },
    )
    collected["TEACHER_BULK_MANIFEST.json"] = (
        json.dumps(detail, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf8")
    return collected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--first")
    parser.add_argument("--last")
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    if args.create:
        verify(args.first and args.last, "supply original release digests")
        first, last = args.first, args.last
    else:
        previous = json.loads((bulk.HERE / "TEACHER_BULK_MANIFEST.json").read_bytes())
        first, last = previous["P1"], previous["P3"]
    publication = render(args.root, first, last)
    for k, v in publication.items():
        target = bulk.HERE / k
        if args.create:
            with target.open("xb") as f:
                f.write(v)
        verify(target.read_bytes() == v, "changed publication " + k)
        print(k, sha(v))
