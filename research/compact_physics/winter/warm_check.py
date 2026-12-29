"""One warm station. Separate old/new continuity, instrument controls and platform pairs."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.multisoil_control import delta

from ..global_validation.domain_readback import Records, require
from . import compare, findings, review
from .layer_check import INDEX
from .records import WINTER, digest, join

WINDOW = (17377, 18912)
CLOCKS = (18789, 18791, 18792)


def common_view(k, *series):
    """Exact shared clocks. No filling, moving of observations, or conflating the two AE writes."""
    out = []
    for x in series:
        indices = np.searchsorted(x["clock"], k)
        np.testing.assert_array_equal(x["clock"][indices], k)
        w = {name: v[indices] for name, v in x.items()}
        if "moisture" in w:
            require("mc" not in w, "ambiguous moisture")
            w["mc"] = w.pop("moisture")
        out.append(w)
    return out


def flux(k, reference, legacy, current):
    """All values are W/m². Do not compare an absolute error to the opposite engine's tolerance."""
    a, b, c = (q["soilflx"] for q in (reference, legacy, current))
    require(a.shape == b.shape == c.shape == k.shape, "heat shape")
    limit = 1e-8 + 1e-10 * abs(a)
    x, y = abs(b - a) > limit, abs(c - a) > limit
    counts = {
        "shared": k[x & y].tolist(),
        "old_only": k[x & ~y].tolist(),
        "new_only": k[y & ~x].tolist(),
    }
    detail = []
    for i in np.flatnonzero(x | y | np.isin(k, CLOCKS)):
        detail.append(
            dict(
                k=int(k[i]),
                full=a[i],
                tolerance=limit[i],
                old=b[i],
                new=c[i],
                old_minus_full=b[i] - a[i],
                new_minus_full=c[i] - a[i],
                new_minus_old=c[i] - b[i],
                old_over=bool(x[i]),
                new_over=bool(y[i]),
            )
        )
    return dict(**counts, over_legacy=int(x.sum()), over_current=int(y.sum())), detail


def same_window(full, windows, legacy, current):
    """The four-way subset is additional evidence, never a replacement for the richer pair checks."""
    k = np.arange(WINDOW[0], WINDOW[1] + 1)
    a, w, b, c = common_view(k, full, windows, legacy, current)
    common = sorted((a.keys() & w.keys() & b.keys() & c.keys()) - {"clock"})
    require(
        {"roots", "mc", "liquid", "frozen", "humrel", "soilflx", "soilcap", "temperature", "gpp"} <= set(common),
        "missing warm observables",
    )
    rows, pairs = [], {}
    for label, ref, value in [
        ("old_vs_linux", a, b),
        ("new_vs_linux", a, c),
        ("old_vs_windows", w, b),
        ("new_vs_windows", w, c),
        ("new_vs_old", b, c),
        ("linux_vs_windows_full", w, a),
    ]:
        metrics = {q: compare.compare(ref[q], value[q], k) for q in common}
        pairs[label] = dict(
            values=sum(m["n"] for m in metrics.values()), over=sum(m["over"] for m in metrics.values()), fields=metrics
        )
    hot = {}
    for platform, ref in (("linux", a), ("windows", w)):
        hot[platform], detail = flux(k, ref, b, c)
        rows.extend(dict(reference=platform, **entry) for entry in detail)
    return dict(fields=common, steps=len(k), pairs=pairs, heat=hot), rows


def check(archive, pins):
    index = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(index) == INDEX, "original records")
    old = json.loads(index)
    entries = {"column-warm": old["runs"]["column-warm"], **pins["runs"]}
    require(len(entries) == 3 and len(pins["runs"]) == 2, "unexpected runs")
    sims = review.load(archive, dict(old, runs=entries))
    by_arm = {v.arm: v for v in sims.values()}
    run, ref, legacy = (by_arm[k] for k in ("warm", "full-warm", "legacy-warm"))
    require(run.site == "141.0-075.0" and legacy.meta["legacy"], "wrong replay")
    for other in (ref, legacy):
        run.match(other)
        require(
            other.meta["job"] == pins["job"]
            and other.meta["runtime"]["runtime"] == run.meta["runtime"]["runtime"]
            and other.meta["runtime"]["launcher"] == run.meta["runtime"]["launcher"]
            and other.meta["input"] == run.meta["input"],
            "different job, runtime or annual input hashes",
        )
    # The original column saved raw and half-hour hashes for the entire
    # year. Only the new two records also store per-field January hashes.
    first = legacy.meta["january"]
    require(
        first == ref.meta["january"]
        and [y["year"] for y in first] == [1961, 1962]
        and all(len(y["first_forcing"]) == 14 for y in first),
        "changed January forcing",
    )
    job = review.cost(archive, dict(jobs={pins["job"]: pins["account"]}))["jobs"][pins["job"]]
    require(job["state"] == "COMPLETED" and job["exit"] == "0:0" and job["cpus"] == 1, "incomplete allocation")
    combos = review.diagnose(run, [], ref)
    daily, new = legacy.read("daily"), run.read("daily")
    native = ref.read("daily")["days"]
    old_days, win, _ = run.windows()
    measured = join([ref.read("steps-1961"), ref.read("steps-1962")])
    old_trace = legacy.read("window")
    common, detail = same_window(measured, win, old_trace, run.read("window"))
    require(native.shape == (422, 10) and new["days"].shape == daily["days"].shape == (421, 10), "duration")
    # Previous continuous comparison retained a daily change map, not the old window.
    before = run.meta["old_vs_new"]["changed"]
    summary = delta(daily, new)
    earlier = {k: v for k, v in before.items() if k in daily}
    same = {k: v for k, v in summary["changed"].items() if k != "days"} == earlier
    original = dict(
        daily_change_map_repeated=same,
        audit_repeated=legacy.meta["audit"] == run.meta["old"]["audit"],
        numeric_delta=summary,
        legacy_controls=findings.controls(legacy),
        legacy_budget=findings.budget(daily["days"]),
        native_daily=compare.daily(native, daily["days"], 1),
        windows_daily=compare.daily(old_days, daily["days"], 1),
        legacy_vs_native=compare.half_hours(measured, old_trace),
        legacy_vs_windows=compare.half_hours(win, old_trace),
    )
    return dict(
        index=INDEX,
        station=run.site,
        input_scope="Raw + half-hour hashes on all three Explore runs. January 14-field hashes on full and legacy only.",
        window=WINDOW,
        execution=pins,
        allocation=job,
        timing={k: findings.timings(v.meta) for k, v in by_arm.items()},
        checks=combos["checks"],
        reference=combos["reference"],
        expanded=combos["pair"],
        legacy=original,
        common=common,
        pins=archive.pins,
        note="Primary pair on Explore CPU. Windows full JAX is archival with no full weather byte claim. Historical Compact replay uses Phase, not a binary reproduction.",
        release=False,
        training=False,
        assimilation=False,
    ), detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    args = parser.parse_args()
    archive = Records(args.compact_outputs.resolve(strict=True))
    pins = json.loads(Path(__file__).with_name("WARM.json").read_bytes())
    report, rows = check(archive, pins)
    raw = review.encode(report)
    if args.write:
        require(re.fullmatch("warm-[0-9]{2}", args.write), "folder")
        target = archive.folder / WINTER / args.write
        require(target.resolve() == target and target.parent.is_dir(), "archive")
        target.mkdir()
        with (target / "report.json").open("xb") as f:
            f.write(raw)
        with (target / "flux.tsv").open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("SHA256", digest(raw), report["common"]["heat"], "release=False")


if __name__ == "__main__":
    main()
