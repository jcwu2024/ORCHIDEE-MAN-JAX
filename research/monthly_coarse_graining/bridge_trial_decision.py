"""Two-seed, same-site paired assessment of registered M48 fits."""

import argparse
import os
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("name", "baseline"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_annual as annual
from . import bridge_enrich_summary as gates
from . import bridge_expand_readback as expand
from . import bridge_fit_summary as paired
from . import bridge_pair_assess_summary as joint
from . import bridge_pair_summary as comparison
from . import bridge_trial_assess as trial
from . import bridge_trials as registry
from . import seed_summary, weak_directions, window_analysis
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS, BACKENDS, MAIN = trial.SEEDS, annual.BACKENDS, annual.MAIN
LEGACY = ("historical", "joint", "expand")
LEAF_CONTRASTS = (("leaf_pair", "joint"), ("leaf", "joint"), ("leaf_pair", "leaf"))


def summary_path(root, name, baseline):
    for label in (name, baseline):
        trial.forecast_path(root, label, SEEDS[0], "summary")
    verify(name != baseline, "paired comparison needs different models")
    return Path(root) / trial.BASE / name / "decision" / baseline


def protocols(name, baseline):
    transfer = sha(registry.TRANSFER_PLAN)
    verify(transfer == registry.TRANSFER_SHA, "registered same-site transfer protocol")
    result = dict(transfer=transfer, scoring=trial.pair.batch.protocol_digest(), choices=trial.choice_protocol())
    if (name, baseline) in LEAF_CONTRASTS:
        from . import bridge_leaf_objective as leaf

        result["leaf"] = sha(leaf.PLAN)
        verify(result["leaf"] == leaf.PLAN_SHA, "registered B24b protocol")
    return result


def source_ids():
    return (
        trial.source_ids()
        | comparison.source_ids()
        | expand.source_ids()
        | scripts(("bridge_enrich_summary", "bridge_trial_decision", "window_analysis"))
    )


def load_model(root, name, seed, ident):
    """The three existing references keep their original, independently verified forecast receipts."""
    if name not in LEGACY:
        return trial.load_summary(root, name, seed, ident)
    fit, meta, _, ck, proof = registry.accepted(root, name, seed, ident)
    if name == "historical":
        tables, evidence = comparison.historical(root, seed, ident)
        folder = trial.pair.original.historical_path(root, "long", seed)
    elif name == "joint":
        parent = root / trial.pair.BASE / "assess" / "joint" / str(seed)
        tables, evidence = joint.load_summary(root, parent / "summary", name, seed, ident)
        folder = parent / "long"
    else:
        tables, evidence = expand.load_summary(root, seed, ident)
        folder = expand.assess.forecast_path(root, "long", seed)
    record, digest = weak_directions.complete_report(folder)
    dependencies = {Path(p).resolve(): h for p, h in evidence["proof"].items()}
    verify(
        record.get("objective", name) == name
        and record["seed"] == seed
        and record["kind"] == "long"
        and record["fit"] == evidence["fit"] == ck
        and record["training_windows"] == meta["contract"]["years"]
        and dependencies[Path(fit).resolve()] == ck["report"]
        and dependencies[folder.resolve()] == digest,
        "registered reference and its original long forecast",
    )
    tables.update(trial.annual_tables(folder, dict(record, objective=name), digest))
    if "successful" not in evidence:
        evidence["successful"] = read_json(Path(evidence["path"]) / "run.json", evidence["report"])["successful"]
    trial.check_tables(tables, name, seed, evidence["successful"])
    evidence.update(
        fit_path=str(Path(fit).resolve()),
        trial_proof=proof,
        starting=meta.get("starting"),
        training_windows=meta["contract"]["years"],
        seals={p: sha(Path(p) / "complete.json") for p in evidence["proof"]},
    )
    return tables, evidence


def check_models(evidence, name, baseline):
    """Require both seeds and the exact actual exposure, retaining differences between methods."""
    for label in (baseline, name):
        pair = [evidence[f"{label}/{seed}"] for seed in SEEDS]
        verify(pair[0]["training_windows"] == pair[1]["training_windows"], "training cohort changed between seeds")
        years = pair[0]["training_windows"]
        verify(
            len(years) == 58
            and set(years.values()) == {6, 24}
            and all(years.get(s) == 24 for s in MAIN)
            and sum(x == 24 for x in years.values()) in (8, 20),
            "actual training exposure",
        )
        for seed, item in zip(SEEDS, pair, strict=True):
            verify(item["fit"]["network"] == trial.pair.evaluator.network("m48", seed), "same-seed M48 network")
    for seed in SEEDS:
        before, after = (evidence[f"{label}/{seed}"] for label in (baseline, name))
        if (name, baseline) in LEAF_CONTRASTS:
            verify(
                before["starting"] == after["starting"]
                and before["starting"]["step"] == 1450
                and before["fit"]["step"] == after["fit"]["step"] == 232
                and before["training_windows"] == after["training_windows"],
                "B24b shared initialization, training windows and update count",
            )


def annual_intervals(tables):
    """Verify the physical values on all planned sites, including failed forecasts."""
    intervals, physical = {}, {}
    slots = {(b, s, y) for b in BACKENDS for s in MAIN for y in annual.YEARS}
    period_slots = {(b, s, w, v) for b in BACKENDS for s in MAIN for w in annual.WINDOWS for v in annual.OBS}
    for (name, seed), data in tables.items():
        trajectory = data["annual_trajectories"]
        keys = {(r["backend"], r["site"], int(r["year"])) for r in trajectory}
        verify(len(trajectory) == len(keys) and keys == slots, "planned annual trajectory slots")
        for r in trajectory:
            verify(r["objective"] == name and int(r["seed"]) == seed, "annual trajectory model")
            key = r["site"], int(r["year"])
            ref = tuple(paired.number(r[f"{v}_physical"]) for v in annual.OBS)
            verify(all(x is not None for x in ref), "missing physical annual values")
            verify(physical.setdefault(key, ref) == ref, "different same-site annual physical target")
        rows = data["annual_periods"]
        keys = {(r["backend"], r["site"], r["window"], r["variable"]) for r in rows}
        verify(len(rows) == len(keys) and keys == period_slots, "planned annual period slots")
        for r in rows:
            verify(r["objective"] == name and int(r["seed"]) == seed, "annual period model")
            values = {k: paired.number(r[k]) for k in (*annual.METRICS, "abs_bias", "abs_end_error")}
            verify(
                r["status"] in ("ok", "failed")
                and all((v is not None) == (r["status"] == "ok") for v in values.values()),
                "annual period availability",
            )
            if r["status"] == "ok":
                verify(
                    values["mae"] >= 0
                    and values["rmse"] >= 0
                    and values["abs_bias"] == abs(values["bias"])
                    and values["abs_end_error"] == abs(values["end_error"]),
                    "annual period error magnitude",
                )
            intervals[name, seed, r["backend"], r["site"], r["window"], r["variable"]] = dict(
                status=r["status"], **values
            )
    return intervals


def scalar_site_values(intervals, model, seeds, backend, window, variable, metric):
    """Take the magnitude of each seed's error before taking its site mean."""
    signed, magnitudes, counts = {}, {}, {}
    for site in MAIN:
        points = [intervals[model, s, backend, site, window, variable][metric] for s in seeds]
        available = [x for x in points if x is not None]
        counts[site] = len(available)
        if len(available) == len(seeds):
            signed[site] = fmean(available)
            magnitudes[site] = fmean(map(abs, available))
    return signed, magnitudes, counts


def annual_pairs(intervals, name, baseline):
    summary, sites = [], []
    groups = [("seed", seed, (seed,)) for seed in SEEDS] + [("two_seed_site_mean", None, SEEDS)]
    for aggregation, seed, seeds in groups:
        for backend in BACKENDS:
            for window in annual.WINDOWS:
                for variable in annual.OBS:
                    for metric in annual.METRICS:
                        header = dict(
                            model=name,
                            objective=name,
                            reference=baseline,
                            aggregation=aggregation,
                            seed=seed,
                            backend=backend,
                            window=window,
                            variable=variable,
                            metric=metric,
                            unit=annual.UNITS[variable],
                        )
                        before, after = (
                            scalar_site_values(intervals, label, seeds, backend, window, variable, metric)
                            for label in (baseline, name)
                        )
                        signed = window_analysis.paired(before[0], after[0])
                        mag = window_analysis.paired(before[1], after[1])
                        leave = mag["leave_one_out"]
                        summary.append(
                            dict(
                                **header,
                                expected=len(MAIN),
                                required_seeds=len(seeds),
                                before_n=len(before[0]),
                                after_n=len(after[0]),
                                n=mag["n"],
                                missing_before=",".join(s for s in MAIN if s not in before[0]),
                                missing_after=",".join(s for s in MAIN if s not in after[0]),
                                before_mean=signed["before"]["mean"],
                                after_mean=signed["after"]["mean"],
                                mean_change=signed["delta"]["mean"],
                                before_magnitude=mag["before"]["mean"],
                                after_magnitude=mag["after"]["mean"],
                                magnitude_change=mag["delta"]["mean"],
                                before_available_mean=signed["available"][0]["mean"],
                                after_available_mean=signed["available"][1]["mean"],
                                before_available_magnitude=mag["available"][0]["mean"],
                                after_available_magnitude=mag["available"][1]["mean"],
                                reduction_pct=None if mag["relative_pct"] is None else -mag["relative_pct"],
                                improved=mag["improved"],
                                worse=mag["worse"],
                                tied=mag["tied"],
                                loo_n=len(leave),
                                loo_min=min(leave.values(), default=None),
                                loo_max=max(leave.values(), default=None),
                                loo_unstable=mag["unstable"],
                            )
                        )
                        for site in MAIN:
                            value = mag["by_site"].get(site, {}).get("delta")
                            sites.append(
                                dict(
                                    **header,
                                    site=site,
                                    required_seeds=len(seeds),
                                    before_seed_n=before[2][site],
                                    after_seed_n=after[2][site],
                                    before_status="ok"
                                    if site in before[0]
                                    else ("failed" if len(seeds) == 1 else "incomplete"),
                                    after_status="ok"
                                    if site in after[0]
                                    else ("failed" if len(seeds) == 1 else "incomplete"),
                                    before=before[0].get(site),
                                    after=after[0].get(site),
                                    change=signed["by_site"].get(site, {}).get("delta"),
                                    before_magnitude=before[1].get(site),
                                    after_magnitude=after[1].get(site),
                                    magnitude_change=value,
                                    result=None
                                    if value is None
                                    else "improved"
                                    if value < 0
                                    else "worse"
                                    if value > 0
                                    else "tied",
                                    loo_common_n=mag["n"] - 1 if site in leave else None,
                                    leave_one_out_magnitude_change=leave.get(site),
                                    leave_one_out_signed_change=signed["leave_one_out"].get(site),
                                )
                            )
    return summary, sites


def gate_rows(rows, values, name, baseline):
    result = []
    for seed in SEEDS:
        for backend in BACKENDS:
            before, after = (values[m, seed][backend] for m in (baseline, name))
            decisions = [r for r in rows["decisions"] if (r["seed"], r["backend"]) == (seed, backend)]
            record = dict(objective=name, reference=baseline, seed=seed, backend=backend)
            record.update(gates.long_gate(rows["annual_pairs"], baseline, seed, backend))
            record.update(gates.development_gate(before, after, decisions))
            record["biomass_eligible"] = all(
                record[f"{k}_eligible"] for k in ("AGB_mae", "BGB_mae", "AGB_end", "BGB_end")
            )
            record["flux_eligible"] = record["GPP_mae_eligible"] and record["NPP_mae_eligible"]
            result.append(record)
    return result


def eligibility(rows, name, baseline):
    verify(
        len(rows) == len(SEEDS) * len(BACKENDS)
        and {(r["seed"], r["backend"]) for r in rows} == {(s, b) for s in SEEDS for b in BACKENDS},
        "complete trial pair gate grid",
    )
    result = dict(objective=name, reference=baseline)
    for domain in ("biomass", "flux", "development"):
        for backend in BACKENDS:
            result[f"{domain}_{backend}_both_seeds"] = all(
                r[f"{domain}_eligible"] for r in rows if r["backend"] == backend
            )
        result[f"{domain}_eligible"] = all(result[f"{domain}_{b}_both_seeds"] for b in BACKENDS)
    leaf = (name, baseline) in LEAF_CONTRASTS
    result["b24b_original_scope_eligible"] = (
        all(result[f"{d}_eligible"] for d in ("biomass", "flux", "development")) if leaf else None
    )
    return result


def collect(root, ident, name, baseline):
    evidence, tables, values, rows = {}, {}, {}, defaultdict(list)
    for seed in SEEDS:
        for model in (baseline, name):
            tables[model, seed], evidence[f"{model}/{seed}"] = load_model(root, model, seed, ident)
            print("paired", model, seed, flush=True)
    check_models(evidence, name, baseline)
    for key, data in tables.items():
        model, seed = key
        values[key] = comparison.model_values(data, model, seed)
        for table, records in data.items():
            rows["raw_choices" if table == "choices" else table].extend(records)
        rows["exposure"].extend(
            dict(objective=model, seed=seed, site=s, training_years=y)
            for s, y in evidence[f"{model}/{seed}"]["training_windows"].items()
        )
    comparison.add_comparison(rows, tables, values, name, baseline)
    rows["original_gates"] = rows.pop("gates")
    rows["annual_pairs"], rows["annual_pair_sites"] = annual_pairs(annual_intervals(tables), name, baseline)
    rows["gates"] = gate_rows(rows, values, name, baseline)
    combined = eligibility(rows["gates"], name, baseline)
    for backend in BACKENDS:
        combined[f"original_gate_{backend}_both_seeds"] = all(
            r["full_eligible"] for r in rows["original_gates"] if r["backend"] == backend
        )
    combined["original_gate_eligible"] = all(combined[f"original_gate_{b}_both_seeds"] for b in BACKENDS)
    rows["eligibility"] = [combined]
    pairs = (len(SEEDS) + 1) * len(BACKENDS) * len(annual.WINDOWS) * len(annual.OBS) * len(annual.METRICS)
    verify(
        len(rows["attempts"]) == 68 * 4
        and len(rows["development"]) == 16 * 4
        and len(rows["endpoints"]) == 20 * 4
        and len(rows["work"]) == 3 * 4
        and len(rows["pairs"]) == 36
        and len(rows["sites"]) == 270
        and len(rows["choices"]) == 96
        and len(rows["decisions"]) == 64
        and len(rows["original_gates"]) == len(rows["gates"]) == 4
        and len(rows["annual_pairs"]) == pairs
        and len(rows["annual_pair_sites"]) == pairs * len(MAIN)
        and len(rows["exposure"]) == 58 * 4,
        "complete original and annual comparison denominators",
    )
    return rows, evidence


def check_evidence(evidence):
    comparison.check_evidence(evidence)
    for item in evidence.values():
        trial.check_dependencies(item["proof"], item["seals"])
        path, ck = Path(item["fit_path"]), item["fit"]
        meta = read_json(path / "run.json", ck["report"])
        verify(
            trial.pair.shared_assess.provenance(path, ck["step"], meta["roster"]) == ck
            and sha(path / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"],
            "changed fitted M48 checkpoint",
        )


def run(args):
    started = process_time(), perf_counter()
    verify(args.root.resolve() == trial.ROOT.resolve(), "fixed trial comparison physical root")
    verify(
        args.output.resolve() == summary_path(args.root, args.name, args.baseline).resolve()
        and not args.output.exists(),
        "fresh registered pair output",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    source, registered_protocols = source_ids(), protocols(args.name, args.baseline)
    registry_digest, worktree = trial.registry_source(), worktree_identity()
    rows, evidence = collect(args.root, ident, args.name, args.baseline)
    check_evidence(evidence)
    verify(
        source == source_ids()
        and registered_protocols == protocols(args.name, args.baseline)
        and registry_digest == trial.registry_source(),
        "changed paired assessment sources, protocol or registry",
    )
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_TRIAL_DECISION_{k.upper()}": v for k, v in rows.items() if v}
    )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocols=registered_protocols,
        registry_source=registry_digest,
        objective=args.name,
        reference=args.baseline,
        main=list(MAIN),
        seeds=list(SEEDS),
        backends=list(BACKENDS),
        inputs=evidence,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"][0],
        **trial.resources(proc, args.cpu, started),
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["counts"], record["eligibility"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
