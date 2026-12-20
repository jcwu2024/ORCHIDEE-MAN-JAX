"""Verified comparisons for one ablation against the registered M48 training and forecasts."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import architecture_assess as assess
from . import architecture_fit as fit
from . import architecture_predict as pred
from . import architecture_weak, capacity_assess, capacity_summary, rooted_boundary, window_long, window_review
from . import scale_summary as scale
from . import training_replay as replay
from . import weak_directions as weak
from . import window_analysis as analysis
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(
    dict.fromkeys(
        capacity_summary.SOURCES + fit.SOURCES + assess.SOURCES + architecture_weak.SOURCES + ("architecture_summary",)
    )
)
NAMES = capacity_summary.NAMES


def probe_costs(root, variant):
    verify(variant in assess.VARIANTS, "ineligible network")
    receipts = fit.probe_receipts(root)
    home = root / fit.BASE
    records = []
    for network in ("control", variant):
        item, digest = fit.receipt(home / "probe" / network)
        verify(digest == receipts[network], "cost measurement changed")
        records.append(item)
    a, b = records
    verify(
        all(a[k] == b[k] for k in ("input", "source", "environment", "runtime", "plan", "projection", "parameter_axes"))
        and a["identity"]["cpu"] == b["identity"]["cpu"],
        "unmatched probe",
    )
    ratios = {}
    for k in fit.probe.PHASES:
        for r in records:
            entry = r["phases"][k]
            if k == "parameter_reverse":
                verify(
                    entry["warmup"]["values"]["forward_abs_difference"] <= 1e-8,
                    "forward and differentiated scalar disagree",
                )
            for unit in ("wall_s", "cpu_s"):
                values = [x["timing"][unit] for x in entry["samples"]]
                verify(min(values) > 0 and entry["median_" + unit] == np.median(values), "invalid warm timings")
        ratios[k] = {u: b["phases"][k]["median_" + u] / a["phases"][k]["median_" + u] for u in ("wall_s", "cpu_s")}
    return dict(reports=receipts, ratios=ratios)


def matched_schedule(narrow, candidate, variant):
    verify(
        narrow["network"] == replay.CONFIG
        and variant in assess.VARIANTS
        and candidate["network"] == pred.config(variant)
        and candidate["variant"] == variant
        and narrow["parameters"] == 34512
        and candidate["parameters"] == pred.COUNTS[variant]
        and all(
            narrow[k] == candidate[k]
            for k in ("physics", "roster", "rate", "completed", "epochs", "batch", "arms", "days")
        ),
        "architecture or training budget mismatch",
    )
    singles = 0
    examples = 0
    for a, b in zip(narrow["history"], candidate["history"], strict=True):
        verify(a["epoch"] == b["epoch"] and a["step"] == b["step"], "update order")
        singles += int(len(a["examples"]) == 1)
        for x, y in zip(a["examples"], b["examples"], strict=True):
            verify(x["key"] == y["key"] and x.get("years", 6) == y["years"], "sample or duration mismatch")
            examples += 1
    verify(len(narrow["history"]) == narrow["completed"], "truncated update stream")
    return dict(example_count=examples, singletons=singles, steps=narrow["completed"])


def initialization(a, b, variant):
    """Only the registered encoder or 24 gate biases can differ at step zero."""
    verify(variant in assess.VARIANTS, "initialization variant")
    first = set(a)
    changed = "temporal" if variant == "attention" else "input"
    expected = (first - {"temporal"}) | {"transformer"} if variant == "attention" else first
    verify(set(b) == expected and changed in first, "unexpected parameter groups")
    keys = sorted(first - {changed})
    if variant == "timescale":

        def same(p):
            w, bias = p["input"]
            return w, bias[:24], bias[48:]

        extra = replay.compare_tree(same(a), same(b))
        verify(extra["max_abs"] == 0, "other retention weights or biases changed")
    else:
        extra = None
    common = replay.compare_tree(*(tuple(p[k] for k in keys) for p in (a, b)))
    verify(common["max_abs"] == 0, "shared initial layers changed")
    return dict(shared=common, other_gate_values=extra, replaced=changed)


def normalization(first, second, variant):
    from . import architecture_network

    a, norm_a, _ = rooted_boundary.load_fit(first, 0)
    b, norm_b, meta = pred.load_fit(second, 0)
    verify(meta["network"] == pred.config(variant), "candidate initialization")
    norm = replay.compare_tree(norm_a, norm_b)
    seed = replay.compare_tree(architecture_network.initialize(**meta["network"]), b)
    verify(norm["max_abs"] == seed["max_abs"] == 0, "weather scaling or initialization mismatch")
    return dict(normalization=norm, seed=seed, **initialization(a, b, variant))


def has_long_reference(task):
    """Long and single-direction readbacks are run for the same three training groups."""
    return task in capacity_assess.LONG_TASKS


def matched_runs(root, ident, variant, name, reference, pre, models, dev, long, diagnostics, resources, controls):
    task, mode = name.rsplit("_", 1)
    suffix = Path(task) / mode
    home = root / fit.BASE / variant
    base, path = window_review.locations(root, task, mode)
    first, second = "m48_" + name, variant + "_" + name
    historical = {}
    a, archives = scale.trial(root, name, {}, historical)
    for key, details in historical.items():
        verify(details["report"] == reference["resources"][key]["report"], "changed M48 result")
        resources["m48_" + key] = details
    folder = home / "fit" / suffix
    b = fit.verify_fit(root, folder)
    verify(
        b["variant"] == variant
        and b["task"] == task
        and b["mode"] == mode
        and a["contract"]["years"] == b["contract"]["years"]
        and a["contract"]["schedule"] == b["contract"]["schedule"],
        "unmatched joint batches or durations",
    )
    models[first], models[second] = a, b
    resources[second + "_fit"] = dict(**scale.costs(b, folder), work=analysis.costs(b))
    controls[name] = dict(
        joint=matched_schedule(a, b, variant),
        update_costs=[capacity_summary.update_costs(a), capacity_summary.update_costs(b)],
    )
    if task not in pre:
        pre_a = fit.capacity.history(root, "pre")[0] if task == "core29" else base / "fit" / task / "pre"
        pre_b = home / "fit" / task / "pre"
        r1, digest = weak.complete_report(pre_a)
        r2 = fit.verify_fit(root, pre_b, pre=True)
        verify(
            digest == a["starting"]["report"] and sha(pre_b / "run.json") == b["starting"]["report"],
            "pretraining provenance",
        )
        if task == "core29":
            resources["m48_core29_pre"] = capacity_summary.cost_of_old_pretraining(pre_a, r1)
        resources[variant + "_" + task + "_pre"] = dict(**scale.costs(r2, pre_b), work=analysis.costs(r2))
        controls[task + "_pre"] = dict(
            pre=matched_schedule(r1, r2, variant),
            update_costs=[capacity_summary.update_costs(r1), capacity_summary.update_costs(r2)],
            **normalization(pre_a, pre_b, variant),
        )
        pre[task] = r2
    verify(sha(home / "fit" / task / "pre" / "run.json") == b["starting"]["report"], "noncanonical pretraining path")
    for kind, original in archives.items():
        location = home / kind / suffix
        rec, actual, n = assess.readback(root, location, ident)
        verify(
            rec["fit"]["report"] == sha(folder / "run.json")
            and rec["kind"] == kind
            and rec["fit"] != original["fit"]
            and Path(rec["fit_path"]).resolve() == folder.resolve(),
            "candidate raw evaluation",
        )
        resources[second + "_" + kind] = dict(**scale.costs(rec, location), trajectories=n)
        verify(resources[second + "_" + kind]["report"] == actual, "candidate result changed")
        storage = dev if kind == "validation" else long
        storage[first] = original
        storage[second] = rec
    if has_long_reference(task):
        d1, labels = capacity_summary.weak_reference(root, task, mode, reference, resources, name)
        folder2 = home / "weak" / suffix
        d2, digest, raw = architecture_weak.readback(root, folder2)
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


def comparisons(names, variant):
    verify(variant in assess.VARIANTS, "candidate comparisons")
    pairs = {"structure_" + name: ("m48_" + name, variant + "_" + name, False) for name in names}
    for key, (a, b, window) in scale.PAIRS.items():
        if {a, b} <= set(names):
            pairs[variant + "_" + key] = (variant + "_" + a, variant + "_" + b, window)
    return pairs


def assemble(root, ident, scope, variant):
    verify(variant in assess.VARIANTS, "registered candidate")
    names = scale.CORE if scope == "core" else NAMES
    home = root / fit.BASE
    baseline = window_review.locations(root, "core29" if scope == "core" else "expanded", "short")[0] / "summary"
    ref, sealed = weak.complete_report(baseline)
    verify(ref["source"] == scripts(scale.SOURCES) and ref["scope"] == scope, "baseline summary identity")
    pre, models, dev, long, diagnostics, resources = {}, {}, {}, {}, {}, {}
    costs = probe_costs(root, variant)
    controls = dict(probes=costs, replays=fit.check_replays(root, costs["reports"]))
    for mode in ("pre", "short"):
        folder = home / "control" / mode
        resources["control_" + mode] = scale.costs(replay.read(folder / "run.json"), folder)
    for name in names:
        matched_runs(root, ident, variant, name, ref, pre, models, dev, long, diagnostics, resources, controls)
        print("verified", name, flush=True)
    controls["length29"] = scale.match_windows(models[variant + "_core29_short"], models[variant + "_core29_extended"])
    if scope == "all":
        controls.update(
            length58=scale.match_windows(models[variant + "_expanded_short"], models[variant + "_expanded_extended"]),
            matched_prefix=scale.check_prefix(pre["expanded"], pre["matched"]),
            equal_budget=scale.budget(pre, {name: models[variant + "_" + name] for name in names}),
        )
    items = {k: {entry: scale.stations(v, long.get(k), entry) for entry in analysis.BACKENDS} for k, v in dev.items()}
    for name in names:
        verify(items["m48_" + name] == ref["models"][name], "baseline score mismatch")
    pairs = {}
    for label, (first, second, window) in comparisons(names, variant).items():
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
        variant=variant,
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
    report = assemble(args.root, ident, args.scope, args.variant)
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
    parser.add_argument("--variant", choices=assess.VARIANTS, required=True)
    run(parser.parse_args())
