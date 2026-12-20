"""Explain preference reversals across existing fixed interventions without live model calls."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import (
    capacity_fit,
    capacity_summary,
    compact_package,
    daily_inverse,
    scale_summary,
    shared_data,
    shared_score,
    spatial_evidence,
    weak_directions,
    window_assess,
    window_fit,
    window_review,
)
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("RESPONSE_CHOICES_PLAN.md")
PROTOCOL = "04244302b8d0bd0f9ea714b265b74e6625fe7d22258f0ebaae34a77218dde835"
SOURCES = tuple(dict.fromkeys(capacity_summary.SOURCES + ("response_choices", "daily_inverse")))
ARMS = window_assess.ARMS
TOL = 1e-10


def best(scores):
    verify(set(scores) == set(ARMS) and np.isfinite(list(scores.values())).all(), "three finite scores")
    optimum = min(scores.values())
    candidates = [k for k, v in scores.items() if np.isclose(v, optimum, rtol=TOL, atol=TOL)]
    return candidates[0] if len(candidates) == 1 else "tie"


def half_squared(x):
    return float(0.5 * (x @ x))


def separate(physical, hybrid, target):
    """Fit-window choices with a single shared weight vector, including the zero move."""
    verify(set(physical) == set(hybrid) == set(ARMS) and target in ARMS, "wrong comparison")
    y = physical[target]
    scale = daily_inverse.normalize(y)
    verify(scale.shape == (78,) and (scale > 0).all() and np.isfinite(scale).all(), "fixed observation scale")
    r = (physical["base"] - y) / scale
    bias = (hybrid["base"] - physical["base"]) / scale
    entries = {}
    for k in ARMS:
        p = (physical[k] - physical["base"]) / scale
        h = (hybrid[k] - hybrid["base"]) / scale
        values = dict(
            physical=half_squared((physical[k] - y) / scale),
            shared=half_squared(r + h),
            own=half_squared((hybrid[k] - y) / scale),
        )
        change_p = float(r @ p) + half_squared(p)
        change_h = float(r @ h) + half_squared(h)
        projection = float(bias @ h)
        delta = [
            values["physical"] - half_squared(r),
            values["shared"] - half_squared(r),
            values["own"] - half_squared(r + bias),
        ]
        np.testing.assert_allclose(delta, [change_p, change_h, change_h + projection], atol=1e-8, rtol=1e-10)
        entries[k] = dict(
            **values,
            physical_change=change_p,
            response_term=change_h - change_p,
            baseline_term=projection,
            own_change=delta[2],
        )
    for key in ("physical_change", "baseline_term", "response_term"):
        verify(entries["base"][key] == 0, "nonzero no-move comparison")
    picked = {field: best({k: e[field] for k, e in entries.items()}) for field in ("physical", "shared", "own")}
    verify(picked["physical"] in (target, "tie"), "clean physical identity")
    return picked, entries


def change_in_physics(physical, target, selected):
    if selected == "tie":
        return None
    y = physical[target]
    scale = daily_inverse.normalize(y)
    return half_squared((physical[selected] - y) / scale) - half_squared((physical["base"] - y) / scale)


def observations(obs):
    verify(tuple(obs) == ARMS, "changed parameter arm order")
    for v in obs.values():
        verify(v.shape == (2190, 6) and np.isfinite(v).all(), "six complete no-leap years")
    return [
        {k: np.asarray(daily_inverse.observe(v[window])) for k, v in obs.items()}
        for window in (slice(0, 1095), slice(1095, 2190))
    ]


def evaluate(fit, later, candidate):
    """No later data, selected model, or residual anchor enters the own-score minimum."""
    choices, terms = [], []
    for target in ARMS:
        ranking, parts = separate(fit, candidate, target)
        row = dict(target=target, **ranking)
        for method in ("shared", "own"):
            row[method + "_fit_delta"] = change_in_physics(fit, target, ranking[method])
            row[method + "_future_delta"] = change_in_physics(later, target, ranking[method])
        choices.append(row)
        terms.extend(dict(target=target, step=k, **v) for k, v in parts.items())
    return choices, terms


def collect(root, ident, scope):
    """Only the six-year validation panel is touched. Verify both original fit reports and loaded arrays."""
    wide = scope == "wide"
    first = "core29" if scope == "core" else "expanded"
    folder = window_review.locations(root, first, "short")[0] / "summary"
    registered, baseline = weak_directions.complete_report(folder)
    expected = "core" if scope == "core" else "all"
    verify(
        registered["scope"] == expected and registered["source"] == scripts(scale_summary.SOURCES), "baseline summary"
    )
    names = scale_summary.CORE if scope == "core" else scale_summary.ALL
    second = None
    if wide:
        summary, second = weak_directions.complete_report(root / capacity_fit.BASE / "summary")
        verify(
            summary["scope"] == "all"
            and summary["baseline"] == baseline
            and summary["source"] == scripts(capacity_summary.SOURCES),
            "unverified capacity report",
        )
    paths = {}
    for name in names:
        task, mode = name.rsplit("_", 1)
        base, suffix = window_review.locations(root, task, mode)
        paths["m48_" + name] = (base / "validation" / suffix, registered["resources"][name + "_validation"]["report"])
        if wide and name in capacity_summary.NAMES:
            paths["m96_" + name] = (
                root / capacity_fit.BASE / "validation" / task / mode,
                summary["resources"]["m96_" + name + "_validation"]["report"],
            )
    physical = {}
    panel = root / window_fit.BASE / "compact_20261219/panel"
    roster = shared_data.roster(panel, "validation")
    verify(
        len(roster["rows"]) == 8 and sum(row["status"] == "admitted" for row in roster["rows"]) == 7, "fixed validation"
    )
    labels, terms, choices, status = [], [], [], []
    for model, (path, digest) in paths.items():
        report, actual = weak_directions.complete_report(path)
        verify(
            digest == actual
            and report["roster"] == roster
            and tuple(report["arms"]) == ARMS
            and report["group"] == "validation"
            and report["fit"]["network"]["memory"] == int(model[1:3]),
            "wrong development model or group",
        )
        for row in roster["rows"]:
            site = row["site"]
            entry = report["sites"][site]
            if site not in physical and row["status"] == "admitted":
                case = shared_data.load_case(panel, ident, report["physics"], row)
                raw, proof = window_assess.reference(panel, row, case, report["physics"])
                physical[site] = (raw, proof, observations(raw))
                labels.append(dict(site=site, reference=proof))
            for backend in window_assess.BACKENDS:
                item = entry[backend]
                key = dict(model=model, backend=backend, site=site)
                status.append(dict(**key, status=item["status"]))
                if item["status"] != "ok":
                    verify(
                        (site in physical and item["status"] == "model_failed")
                        or (site not in physical and item["status"].startswith("physical_")),
                        "unresolved technical failure",
                    )
                    continue
                raw, proof, windows = physical[site]
                verify(spatial_evidence.close(proof, entry["reference"]), "physical labels changed")
                arrays = {
                    k: compact_package.read_npz(path / site / backend / f"{k}.npz", item["arms"][k]["daily"])["obs"]
                    for k in ARMS
                }
                verify(spatial_evidence.close(item["score"], shared_score.score(raw, arrays)), "prediction mismatch")
                fitted = {k: np.asarray(daily_inverse.observe(arrays[k][:1095])) for k in ARMS}
                picks, changes = evaluate(*windows, fitted)
                choices.extend(dict(**key, **v) for v in picks)
                terms.extend(dict(**key, **v) for v in changes)
        verify(sha(path / "run.json") == digest, "changed assessment")
        print("read", model, flush=True)
    proofs = dict(baseline=baseline, wide=second, labels=labels, reports={k: d for k, (_, d) in paths.items()})
    return dict(choices=choices, terms=terms, status=status, counts=counts(choices, status)), proofs


def counts(choices, status):
    rows = []
    for model in dict.fromkeys(x["model"] for x in status):
        for backend in window_assess.BACKENDS:
            subset = [v for v in choices if v["model"] == model and v["backend"] == backend]
            cohort = Counter(v["status"] for v in status if v["model"] == model and v["backend"] == backend)
            verify(sum(cohort.values()) == 8 and len(subset) == 3 * cohort["ok"], "missing choices")
            for target in ("base", "changed"):
                data = [r for r in subset if (r["target"] == "base") == (target == "base")]
                for method in ("own", "shared"):
                    chosen = [r for r in data if r[method] != "tie"]
                    delta = [r[method + "_future_delta"] for r in chosen]
                    rows.append(
                        dict(
                            model=model,
                            backend=backend,
                            truth=target,
                            method=method,
                            admitted=7,
                            complete=cohort["ok"],
                            n=len(data),
                            ties=len(data) - len(chosen),
                            correct=sum(r[method] == r["target"] for r in chosen),
                            stay=sum(r[method] == "base" for r in chosen),
                            wrong_move=sum(r[method] not in ("base", r["target"]) for r in chosen),
                            future_better=sum(v < -TOL for v in delta),
                            future_worse=sum(v > TOL for v in delta),
                            future_same=sum(abs(v) <= TOL for v in delta),
                        )
                    )
    return rows


def run(args):
    start, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    verify(sha(PLAN) == PROTOCOL, "protocol changed")
    tables, evidence = collect(args.root, ident, args.scope)
    verify(source == scripts(SOURCES) and sha(PLAN) == PROTOCOL, "inputs changed")
    digests = scale_summary.export(args.output, tables)
    report = dict(
        **identity(args),
        protocol=PROTOCOL,
        runtime=ident,
        source=source,
        scope=args.scope,
        evidence=evidence,
        counts=tables["counts"],
        wall_s=perf_counter() - start,
        cpu_s=process_time() - c,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", report)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **digests))
    print(report["cpu_s"], report["wall_s"], report["peak_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--scope", choices=("core", "all", "wide"), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
