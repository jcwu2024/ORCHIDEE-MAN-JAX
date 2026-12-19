"""Check unassisted public forecasts against split restarts and existing predictions.

The comparison reads completed reports and forecasts only. It is separate from
the standalone forecast and never supplies a trajectory, correction or label.
"""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import compact_package as package
from . import daily_bundle
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def exact(a, b, name):
    """Require the same shape, dtype and bit pattern even at signed zero."""
    verify(
        a.keys() == b.keys() and len(a) > 0,
        f"{name} fields",
    )
    counts = {}
    for key, left in a.items():
        right = b[key]
        verify(
            left.shape == right.shape
            and left.dtype == right.dtype
            and left.dtype.kind in "biuf"
            and np.isfinite(left).all()
            and left.tobytes() == right.tobytes(),
            f"{name} {key}",
        )
        counts[key] = left.size
    return dict(fields=len(counts), values=sum(counts.values()), counts=counts)


def link(full, first, last, previous_sha, days):
    verify(
        "previous" not in full and "previous" not in first and last["previous"] == previous_sha, "restart provenance"
    )
    verify(
        full["days"] == days == first["days"] + last["days"]
        and min(first["days"], last["days"]) > 0
        and full["offset"] == first["offset"] == 0
        and last["offset"] == first["days"],
        "day continuity",
    )
    verify(
        full["initial_clock"] == first["initial_clock"]
        and first["last_clock"] == last["initial_clock"]
        and full["last_clock"] == last["last_clock"],
        "source clock continuity",
    )
    for r in (full, first, last):
        verify(
            r["last_clock"] - r["initial_clock"] == 48 * r["days"]
            and r["contract"] == full["contract"]
            and r["origin"] == full["origin"]
            and r["multipliers"] == [1.0] * 4,
            "forecast identity or clock",
        )


def forecast(folder, manifest):
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    c = r["contract"]
    verify(
        c["case"] == manifest["case"]["derived_case"]
        and c["weights"] == manifest["fit"]["original"]["weights"]
        and r["fit"] == manifest["fit"]["derived"]
        and r["physics"] == manifest["physics"]
        and c["mode"] == manifest["backend"]
        and r["origin"]["bundle"]["site_code"] == manifest["case"]["site"]
        and r["source"] == c["source"] == scripts(tuple(r["source"])),
        "forecast and delivery",
    )
    daily = package.read_npz(folder / "daily.npz", r["daily"])
    final = package.read_npz(folder / "final.npz", r["final"])
    verify(
        all(a.shape[0] == r["days"] for a in daily.values()) and int(final["column.clock"]) == r["last_clock"],
        "data epoch",
    )
    return r, sha(raw), daily, final


def reference(folder, manifest, daily, end):
    raw = (folder / "run.json").read_bytes()
    verify(sha(raw) == json.loads((folder / "complete.json").read_bytes())["run"], "unbound reference")
    ref = json.loads(raw)
    site = manifest["case"]["site"]
    row = ref["sites"][site]
    verify(ref["candidate"] == manifest["candidate"] and row["status"] == "ok", "candidate or station")
    out = dict(report=sha(raw), site=site)
    if "arms" in row:
        base = row["arms"]["base"]
        verify(base["status"] == "ok", "six-year prediction")
        out["final"] = exact(end, package.read_npz(folder / site / "base-end.npz", base["final"]), "reference final")
        digest = base["daily"]
    else:
        # long_gradient stores its daily path, not a terminal array.
        digest = row["base_daily"]
        out["final"] = None
    out["daily"] = exact(daily, package.read_npz(folder / site / "base.npz", digest), "reference daily")
    return out


def run(args):
    t = process_time()
    proc, ident = runtime(args)
    r = identity(args)
    case = args.series
    manifest, msha = daily_bundle.validate(daily_bundle.local(case / "bundle"), ident, r["physics"], args.freeze)
    results = {k: forecast(case / k, manifest) for k in ("full", "head", "tail")}
    full, _, daily, end = results["full"]
    head, h, a, _ = results["head"]
    tail, _, b, final = results["tail"]
    link(full, head, tail, h, manifest["days"])
    verify(daily.keys() == a.keys() == b.keys(), "split fields")
    joined = {k: np.concatenate([a[k], b[k]]) for k in a}
    r.update(
        manifest=msha,
        days=manifest["days"],
        candidate=manifest["candidate"],
        scripts=scripts(("daily_bundle", "bundle_compare")),
        forecasts={
            k: dict(
                report=z,
                **{f: res[f] for f in ("cpu", "cpu_s", "samples", "peak_mib", "days", "daily", "final", "closure")},
            )
            for k, (res, z, _, _) in results.items()
        },
        split_daily=exact(daily, joined, "restart daily"),
        split_final=exact(end, final, "restart final"),
        reference=reference(args.reference, manifest, daily, end),
        cpu_s=process_time() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", r)
    digest = sha((args.output / "run.json").read_bytes())
    write(args.output / "complete.json", dict(run=digest))
    print(r["reference"]["site"], r["days"], r["split_daily"]["values"], r["split_final"]["values"], digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "series", "reference", "output", "freeze"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=16)
    run(parser.parse_args())
