"""Read-only three-option diagnostic for the two architecture ablations."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import architecture_summary as comparison
from . import (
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
from . import response_choices as choices
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN, PROTOCOL, ARMS = choices.PLAN, choices.PROTOCOL, choices.ARMS
SOURCES = tuple(dict.fromkeys(comparison.SOURCES + choices.SOURCES + ("architecture_choices",)))


def validate_report(report, variant, name, roster, digest, actual):
    task, mode = name.rsplit("_", 1)
    verify(
        variant in comparison.assess.VARIANTS
        and name in comparison.NAMES
        and digest == actual
        and report["roster"] == roster
        and tuple(report["arms"]) == ARMS
        and report["group"] == report["kind"] == "validation"
        and report["fit"]["network"] == comparison.pred.config(variant)
        and report["variant"] == variant
        and report["task"] == task
        and report["mode"] == mode
        and report["source"] == scripts(comparison.assess.SOURCES),
        "wrong development model or group",
    )


def collect(root, ident, variant):
    verify(variant in comparison.assess.VARIANTS, "registered candidate required")
    base = window_review.locations(root, "expanded", "short")[0]
    registered, baseline = weak_directions.complete_report(base / "summary")
    prior, prior_digest = weak_directions.complete_report(base / "choices")
    home = root / comparison.fit.BASE / variant
    summary, current = weak_directions.complete_report(home / "summary")
    verify(
        registered["source"] == scripts(scale_summary.SOURCES)
        and registered["scope"] == "all"
        and prior["source"] == scripts(choices.SOURCES)
        and prior["protocol"] == PROTOCOL
        and prior["scope"] == "all"
        and prior["evidence"]["baseline"] == baseline
        and prior["runtime"] == ident
        and summary["scope"] == "all"
        and summary["variant"] == variant
        and summary["baseline"] == baseline
        and summary["source"] == scripts(comparison.SOURCES),
        "sealed baseline and comparison required",
    )
    paths = {}
    for name in comparison.NAMES:
        task, mode = name.rsplit("_", 1)
        model = variant + "_" + name
        paths[model] = (home / "validation" / task / mode, summary["resources"][model + "_validation"]["report"])
    physical = {}
    panel = root / window_fit.BASE / "compact_20261219/panel"
    roster = shared_data.roster(panel, "validation")
    verify(
        len(roster["rows"]) == 8 and sum(row["status"] == "admitted" for row in roster["rows"]) == 7, "fixed validation"
    )
    labels, terms, picked, status = [], [], [], []
    for model, (path, digest) in paths.items():
        report, actual = weak_directions.complete_report(path)
        validate_report(report, variant, model.removeprefix(variant + "_"), roster, digest, actual)
        for row in roster["rows"]:
            site = row["site"]
            entry = report["sites"][site]
            if site not in physical and row["status"] == "admitted":
                case = shared_data.load_case(panel, ident, report["physics"], row)
                raw, proof = window_assess.reference(panel, row, case, report["physics"])
                physical[site] = (raw, proof, choices.observations(raw))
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
                picks, changes = choices.evaluate(*windows, fitted)
                picked.extend(dict(**key, **v) for v in picks)
                terms.extend(dict(**key, **v) for v in changes)
        verify(sha(path / "run.json") == digest, "changed assessment")
        print("read", model, flush=True)
    verify(
        spatial_evidence.close(prior["evidence"]["labels"], labels), "physical reference differs from M48 diagnostic"
    )
    proofs = dict(
        baseline=baseline,
        baseline_choices=prior_digest,
        assessment=current,
        labels=labels,
        reports={k: d for k, (_, d) in paths.items()},
    )
    return dict(choices=picked, terms=terms, status=status, counts=choices.counts(picked, status)), proofs


def run(args):
    start, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    verify(sha(PLAN) == PROTOCOL, "protocol changed")
    tables, evidence = collect(args.root, ident, args.variant)
    verify(source == scripts(SOURCES) and sha(PLAN) == PROTOCOL, "inputs changed")
    digests = scale_summary.export(args.output, tables)
    report = dict(
        **identity(args),
        protocol=PROTOCOL,
        runtime=ident,
        source=source,
        scope="all",
        variant=args.variant,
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
    parser.add_argument("--variant", choices=comparison.assess.VARIANTS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
