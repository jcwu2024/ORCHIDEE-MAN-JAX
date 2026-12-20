"""Pair sealed M96 predictions with M48 controls, preserving all failures and time checks."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import capacity_assess, capacity_weak, rooted_boundary, window_long, window_review
from . import capacity_fit as fit
from . import scale_summary as scale
from . import training_replay as replay
from . import weak_directions as weak
from . import weak_directions_compare as check
from . import window_analysis as analysis
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(scale.SOURCES + capacity_assess.SOURCES + capacity_weak.SOURCES + ("capacity_summary",)))
NAMES = (*scale.CORE, "10A_short", "10B_short", "expanded_short", "matched_short", "expanded_extended")


def probe_costs(root):
    records = []
    for width in (48, 96):
        folder = root / fit.BASE / "probe" / f"m{width}"
        digest = sha(folder / "run.json")
        data = replay.read(folder / "run.json")
        verify(
            replay.read(folder / "complete.json") == dict(run=digest)
            and data["status"] == "ok"
            and data["network"] == dict(seed=17, width=24, memory=width)
            and data["source"] == scripts(tuple(data["source"]))
            and data["plan"] == fit.PLAN_SHA
            and data["site"] == "021.0-111.0"
            and data["arm"] == "base"
            and data["days"] == 2190
            and data["initial"]["parameters"] == 3 * width**2 + 422 * width + 7344,
            "unverified resource check",
        )
        data.update(report=digest)
        records.append(data)
    a, b = records
    verify(
        all(a[k] == b[k] for k in ("input", "source", "environment", "runtime", "plan", "projection", "parameter_axes"))
        and all(a["initial"][k] == b["initial"][k] for k in ("normalizer_sha256", "encoder_sha256"))
        and a["identity"]["cpu"] == b["identity"]["cpu"]
        and a["initial"]["initialized_equal_to_archive"],
        "resource comparison identity",
    )
    ratios = {}
    for k in ("conditional", "joint", "forward", "parameter_reverse"):
        for r in records:
            entry = r["phases"][k]
            verify(
                entry["status"] == "ok"
                and len(entry["samples"]) == 3
                and all(s["output_sha256"] == entry["warmup"]["output_sha256"] for s in entry["samples"]),
                "unstable repeated probe",
            )
            if k == "parameter_reverse":
                verify(
                    entry["warmup"]["values"]["forward_abs_difference"] <= 1e-8,
                    "forward and differentiated scalar disagree",
                )
            for unit in ("wall_s", "cpu_s"):
                vals = [x["timing"][unit] for x in entry["samples"]]
                verify(min(vals) > 0 and entry["median_" + unit] == np.median(vals), "invalid warm timings")
        ratios[k] = {
            unit: b["phases"][k]["median_" + unit] / a["phases"][k]["median_" + unit] for unit in ("wall_s", "cpu_s")
        }
    return dict(reports=[r["report"] for r in records], ratios=ratios)


def matched_schedule(narrow, wide):
    verify(
        narrow["network"] == replay.CONFIG
        and wide["network"] == capacity_assess.NETWORK
        and narrow["parameters"] == 34512
        and wide["parameters"] == 75504
        and all(
            narrow[k] == wide[k] for k in ("physics", "roster", "rate", "completed", "epochs", "batch", "arms", "days")
        ),
        "architecture or training budget mismatch",
    )
    singles = 0
    examples = 0
    for a, b in zip(narrow["history"], wide["history"], strict=True):
        verify(a["epoch"] == b["epoch"] and a["step"] == b["step"], "update order")
        singles += int(len(a["examples"]) == 1)
        for x, y in zip(a["examples"], b["examples"], strict=True):
            verify(x["key"] == y["key"] and x.get("years", 6) == y["years"], "sample or duration mismatch")
            examples += 1
    verify(len(narrow["history"]) == narrow["completed"], "truncated update stream")
    return dict(example_count=examples, singletons=singles, steps=narrow["completed"])


def normalization(first, second):
    """The encoder precedes width-dependent random draws. Compare iteration zero only."""
    a, norm_a, _ = rooted_boundary.load_fit(first, 0)
    b, norm_b, _ = rooted_boundary.load_fit(second, 0)
    norm = replay.compare_tree(norm_a, norm_b)
    weather = replay.compare_tree(*[tuple(weights[k] for k in ("stem", "temporal", "attention")) for weights in (a, b)])
    verify(norm["max_abs"] == weather["max_abs"] == 0, "normalization or atmospheric encoding initial values differ")
    return dict(normalization=norm, encoder=weather)


def weak_reference(root, task, mode, reference, costs, name):
    base, suffix = window_review.locations(root, task, mode)
    path = base / "weak" / suffix
    record, digest = weak.complete_report(path)
    labels = check.readback(path, record)
    verify(reference["resources"][name + "_weak"]["report"] == digest, "baseline weak reference changed")
    costs["m48_" + name + "_weak"] = scale.costs(record, path)
    return record, labels


def cost_of_old_pretraining(parent, r):
    """The old six-year pretraining receipt has no per-phase load timers."""
    result = scale.costs(r, parent)
    result.update(
        legacy=True,
        steps=r["completed"],
        years=sum(6 * len(x["examples"]) for x in r["history"]),
        updates_cpu_s=sum(x["cpu_s"] for x in r["history"]),
    )
    return result


def update_costs(record):
    return dict(
        steps=record["completed"],
        saved=len(record["checkpoints"]),
        examples=sum(len(row["examples"]) for row in record["history"]),
        cpu_s=sum(row["cpu_s"] for row in record["history"]),
        wall_s=sum(row["wall_s"] for row in record["history"]),
    )


def matched_runs(root, ident, name, reference, pre, models, dev, long, diagnostics, resources, controls):
    task, mode = name.rsplit("_", 1)
    suffix = Path(task) / mode
    home = root / fit.BASE
    base, path = window_review.locations(root, task, mode)
    first, second = "m48_" + name, "m96_" + name
    historical = {}
    a, archives = scale.trial(root, name, {}, historical)
    for key, details in historical.items():
        verify(details["report"] == reference["resources"][key]["report"], "changed M48 result")
        resources["m48_" + key] = details
    folder = home / "fit" / suffix
    b = fit.verify_fit(root, folder)
    verify(
        b["task"] == task
        and b["mode"] == mode
        and a["contract"]["years"] == b["contract"]["years"]
        and a["contract"]["schedule"] == b["contract"]["schedule"],
        "unmatched joint batches or durations",
    )
    models[first], models[second] = a, b
    resources[second + "_fit"] = dict(**scale.costs(b, folder), work=analysis.costs(b))
    controls[name] = dict(joint=matched_schedule(a, b), update_costs=[update_costs(a), update_costs(b)])
    if task not in pre:
        pre_a = fit.history(root, "pre")[0] if task == "core29" else base / "fit" / task / "pre"
        pre_b = home / "fit" / task / "pre"
        r1, digest = weak.complete_report(pre_a)
        r2 = fit.verify_fit(root, pre_b, pre=True)
        verify(
            digest == a["starting"]["report"] and sha(pre_b / "run.json") == b["starting"]["report"],
            "pretraining provenance",
        )
        if task == "core29":
            resources["m48_core29_pre"] = cost_of_old_pretraining(pre_a, r1)
        resources["m96_" + task + "_pre"] = dict(**scale.costs(r2, pre_b), work=analysis.costs(r2))
        controls[task + "_pre"] = dict(
            pre=matched_schedule(r1, r2),
            update_costs=[update_costs(r1), update_costs(r2)],
            **normalization(pre_a, pre_b),
        )
        pre[task] = r2
    verify(sha(home / "fit" / task / "pre" / "run.json") == b["starting"]["report"], "noncanonical pretraining path")
    for kind, original in archives.items():
        location = home / kind / suffix
        rec, actual, n = capacity_assess.readback(root, location, ident)
        verify(
            rec["fit"]["report"] == sha(folder / "run.json")
            and rec["kind"] == kind
            and rec["fit"] != original["fit"]
            and Path(rec["fit_path"]).resolve() == folder.resolve(),
            "wide raw evaluation",
        )
        resources[second + "_" + kind] = dict(**scale.costs(rec, location), trajectories=n)
        verify(resources[second + "_" + kind]["report"] == actual, "wide result changed")
        storage = dev if kind == "validation" else long
        storage[first] = original
        storage[second] = rec
    if task in capacity_assess.LONG_TASKS:
        d1, labels = weak_reference(root, task, mode, reference, resources, name)
        folder2 = home / "weak" / suffix
        d2, digest, raw = capacity_weak.readback(root, folder2)
        verify(
            raw == labels
            and len(raw) == 7
            and d2["candidate"]["fit"]["report"] == sha(folder / "run.json")
            and d1["candidate"]["fit"]["report"] == sha(base / "fit" / path / "run.json")
            and d1["summary"]["comparison"]["overlap_failed"] == d2["summary"]["comparison"]["overlap_failed"] == 0,
            "weak control labels or forecast identity",
        )
        diagnostics[first], diagnostics[second] = d1, d2
        resources[second + "_weak"] = scale.costs(d2, folder2)
        verify(resources[second + "_weak"]["report"] == digest, "weak result changed")


def comparisons(names):
    pairs = {"width_" + name: ("m48_" + name, "m96_" + name, False) for name in names}
    for key, (a, b, window) in scale.PAIRS.items():
        if {a, b} <= set(names):
            pairs["wide_" + key] = ("m96_" + a, "m96_" + b, window)
    return pairs


def assemble(root, ident, scope):
    names = scale.CORE if scope == "core" else NAMES
    home = root / fit.BASE
    baseline = window_review.locations(root, "core29" if scope == "core" else "expanded", "short")[0] / "summary"
    ref, sealed = weak.complete_report(baseline)
    verify(ref["source"] == scripts(scale.SOURCES) and ref["scope"] == scope, "baseline summary identity")
    pre, models, dev, long, diagnostics, resources = {}, {}, {}, {}, {}, {}
    controls = dict(probes=probe_costs(root), replays=fit.check_replays(root))
    for mode in ("pre", "short"):
        folder = home / "control" / mode
        resources["control_" + mode] = scale.costs(replay.read(folder / "run.json"), folder)
    for name in names:
        matched_runs(root, ident, name, ref, pre, models, dev, long, diagnostics, resources, controls)
        print("verified", name, flush=True)
    controls["length29"] = scale.match_windows(models["m96_core29_short"], models["m96_core29_extended"])
    if scope == "all":
        controls.update(
            length58=scale.match_windows(models["m96_expanded_short"], models["m96_expanded_extended"]),
            matched_prefix=scale.check_prefix(pre["expanded"], pre["matched"]),
            equal_budget=scale.budget(pre, {name: models["m96_" + name] for name in names}),
        )
    items = {k: {entry: scale.stations(v, long.get(k), entry) for entry in analysis.BACKENDS} for k, v in dev.items()}
    for name in names:
        verify(items["m48_" + name] == ref["models"][name], "baseline score mismatch")
    pairs = {}
    for label, (first, second, window) in comparisons(names).items():
        pair = analysis.compare(dev, long, first, second, window_long.MAIN, window_long.EXTRA, window=window)
        if first in diagnostics and second in diagnostics:
            for backend in analysis.BACKENDS:
                pair[backend]["weak"] = scale.perturbations(diagnostics[first], diagnostics[second], backend)
        pairs[label] = pair
    training = {
        k: dict(
            steps=r["completed"],
            sites=len(r["contract"]["years"]),
            years=r["contract"]["total_years"],
            pretraining=r["starting"],
            weights=r["checkpoints"][str(r["completed"])]["sha"],
        )
        for k, r in models.items()
    }
    verify(sealed == sha(baseline / "run.json"), "M48 summary changed")
    return dict(
        scope=scope,
        controls=controls,
        baseline=sealed,
        training=training,
        models=items,
        comparisons=pairs,
        weak_coverage={k: r["summary"]["comparison"] for k, r in diagnostics.items()},
        resources=resources,
    )


def run(args):
    start, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    report = assemble(args.root, ident, args.scope)
    tables = scale.tables(report)
    digests = scale.export(args.output, tables)
    verify(source == scripts(SOURCES), "source changed during verification")
    result = dict(
        **identity(args),
        source=source,
        runtime=ident,
        **report,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **digests))
    print(result["cpu_s"], result["wall_s"], result["peak_mib"], flush=True)
    for row in tables["scores"]:
        if row["backend"] == "strict":
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--scope", choices=("core", "all"), required=True)
    run(parser.parse_args())
