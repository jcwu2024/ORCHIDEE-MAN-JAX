"""B27b enrich versus high8, using the original sealed B23 readbacks."""

import argparse
import os
from collections import defaultdict
from itertools import product
from pathlib import Path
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
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--kind", choices=("decision", "water"), required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_enrich_assess as old_assess
from . import bridge_enrich_process as old_process
from . import bridge_enrich_process_summary as old_report
from . import bridge_enrich_readback as old_readback
from . import bridge_trial_decision as decision
from . import bridge_trial_water as water
from . import bridge_trials as registry
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

NAME, BASELINE = "enrich", "high8"
NAMES = (BASELINE, NAME)
SEEDS = registry.SEEDS
PLAN = Path(__file__).with_name("BRIDGE_COVERAGE_PROTOCOL.md")
PLAN_SHA = "d84b5f27b3b52179550076724b1f23a60ab709320a5080f6fb4f5b1a588d5170"


def location(root, kind):
    verify(kind in ("decision", "water"), "B27 comparison kind")
    return decision.summary_path(root, NAME, BASELINE) if kind == "decision" else water.location(root, NAME, BASELINE)


def sources(kind):
    common = scripts(("bridge_coverage_legacy",))
    if kind == "decision":
        return common | decision.source_ids() | old_readback.source_ids()
    return common | water.source_ids() | scripts(old_report.source_files())


def protocols(kind):
    digest = sha(PLAN)
    verify(digest == PLAN_SHA, "registered B27 coverage protocol")
    result = dict(coverage=digest, enrich=old_assess.protocol_digest())
    if kind == "decision":
        result.update(decision.protocols(NAME, BASELINE))
    else:
        verify(sha(water.PLAN) == water.PLAN_SHA, "registered ordinary process protocol")
        result["process"] = water.PLAN_SHA
    return result


def old_decision(root, seed, ident):
    fit, meta, _, ck, proof = registry.accepted(root, NAME, seed, ident)
    tables, evidence = old_readback.load_summary(root, seed, ident)
    folder = old_assess.forecast_path(root, seed, "long")
    record, digest = decision.weak_directions.complete_report(folder)
    paths = {Path(p).resolve(): h for p, h in evidence["proof"].items()}
    verify(
        record["objective"] == NAME
        and record["seed"] == seed
        and record["kind"] == "long"
        and record["fit"] == evidence["fit"] == ck
        and record["training_windows"] == evidence["training_windows"] == meta["contract"]["years"]
        and record["rotation"] == evidence["rotation"] == old_assess.rotation_proof(meta)
        and paths[folder.resolve()] == digest
        and paths[Path(fit).resolve()] == ck["report"],
        "B23 original assessment and accepted final fit",
    )
    tables.update(decision.trial.annual_tables(folder, record, digest))
    decision.trial.check_tables(tables, NAME, seed, evidence["successful"])
    evidence.update(
        fit_path=str(Path(fit).resolve()),
        trial_proof=proof,
        seals={p: sha(Path(p) / "complete.json") for p in evidence["proof"]},
    )
    return tables, evidence


def matched_decision(evidence):
    decision.check_models(evidence, NAME, BASELINE)
    for seed in SEEDS:
        a, b = (evidence[f"{name}/{seed}"] for name in NAMES)
        verify(
            a["starting"] == b["starting"]
            and a["starting"]["step"] == 1450
            and a["fit"]["step"] == b["fit"]["step"] == 232
            and a["training_windows"] == b["training_windows"]
            and a["trial_proof"]["schedule"] == b["trial_proof"]["schedule"]
            and a["trial_proof"]["nlong"] == b["trial_proof"]["nlong"] == 8,
            "B27 contrast matched starting weights, eight long records and schedule",
        )


def b25_development(gate_rows, choices):
    """The additional B25 original-physics future protection, independent of the existing table."""
    result = []
    for gate in gate_rows:
        seed, backend = gate["seed"], gate["backend"]
        groups = {
            r["truth"]: r
            for r in choices
            if (r["seed"], r["backend"], r["band"], r["method"]) == (seed, backend, "all7", "own")
        }
        verify(set(groups) == {"base", "changed"}, "B25 original own-choice development groups")
        before = sum(r["before_future_worse"] for r in groups.values())
        after = sum(r["after_future_worse"] for r in groups.values())
        planned = sum(r["planned"] for r in groups.values())
        common = sum(r["common"] for r in groups.values())
        verify(planned == 21, "B25 three original choices at each of seven sites")
        protected = common == planned and after <= before
        result.append(
            dict(
                objective=NAME,
                reference=BASELINE,
                seed=seed,
                backend=backend,
                planned=planned,
                common=common,
                before_future_worse=before,
                after_future_worse=after,
                base_before_future_worse=groups["base"]["before_future_worse"],
                base_after_future_worse=groups["base"]["after_future_worse"],
                changed_before_future_worse=groups["changed"]["before_future_worse"],
                changed_after_future_worse=groups["changed"]["after_future_worse"],
                future_protection_eligible=protected,
                development_eligible=gate["development_eligible"],
                b25_development_eligible=protected and gate["development_eligible"],
            )
        )
    verify(len(result) == 4, "B25 separate two-seed two-entry development protection")
    return result


def collect_decision(root, ident):
    tables, evidence, values, rows = {}, {}, {}, defaultdict(list)
    for seed in SEEDS:
        for name in NAMES:
            tables[name, seed], evidence[f"{name}/{seed}"] = (
                old_decision(root, seed, ident) if name == NAME else decision.load_model(root, name, seed, ident)
            )
    matched_decision(evidence)
    for key, data in tables.items():
        name, seed = key
        values[key] = decision.comparison.model_values(data, name, seed)
        for table, records in data.items():
            rows["raw_choices" if table == "choices" else table].extend(records)
        rows["exposure"].extend(
            dict(objective=name, seed=seed, site=s, training_years=y)
            for s, y in evidence[f"{name}/{seed}"]["training_windows"].items()
        )
    decision.comparison.add_comparison(rows, tables, values, NAME, BASELINE)
    rows["original_gates"] = rows.pop("gates")
    rows["annual_pairs"], rows["annual_pair_sites"] = decision.annual_pairs(
        decision.annual_intervals(tables), NAME, BASELINE
    )
    rows["gates"] = decision.gate_rows(rows, values, NAME, BASELINE)
    combined = decision.eligibility(rows["gates"], NAME, BASELINE)
    for backend in decision.BACKENDS:
        combined[f"original_gate_{backend}_both_seeds"] = all(
            r["full_eligible"] for r in rows["original_gates"] if r["backend"] == backend
        )
    combined["original_gate_eligible"] = all(combined[f"original_gate_{b}_both_seeds"] for b in decision.BACKENDS)
    rows["eligibility"] = [combined]
    rows["b25_development"] = b25_development(rows["gates"], rows["decisions"])
    verify(
        len(rows["attempts"]) == 272
        and len(rows["development"]) == 64
        and len(rows["endpoints"]) == 80
        and len(rows["work"]) == 12
        and len(rows["pairs"]) == 36
        and len(rows["sites"]) == 270
        and len(rows["choices"]) == 96
        and len(rows["decisions"]) == 64
        and len(rows["annual_pairs"]) == 576
        and len(rows["annual_pair_sites"]) == 4608
        and len(rows["exposure"]) == 232,
        "B27 complete original and annual comparison grids",
    )
    decision.check_evidence(evidence)
    return rows, evidence


def old_water_report(root, ident, data, sites):
    folder = root / old_process.BASE / "process" / "report"
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", seal["run"])
    expected = {
        "MEANS",
        "PAIRS",
        "SITE_PAIRS",
        "ATTEMPTS",
        "FAILURES",
        "SITES",
        "ARM_LEVELS",
        "ARM_RESPONSE",
        "LEVELS",
        "RESPONSE",
        "READBACK",
        "COST",
    }
    verify(
        seal == {"run": seal["run"]}
        and record["protocol"] == old_process.PLAN_SHA == sha(old_process.PLAN)
        and record["source"] == scripts(old_report.source_files())
        and record["runtime"] == ident
        and record["environment"] == old_report.ENV
        and record["selection"] == data.evidence
        and set(record["files"]) == expected
        and set(record["rotation"]) == set(map(str, SEEDS)),
        "sealed B23 independent process report",
    )
    files = {
        name: dict(**item, path=str(folder / ("BRIDGE_ENRICH_PROCESS_" + name + ".tsv")))
        for name, item in record["files"].items()
    }
    verify(all(sha(Path(item["path"])) == item["sha"] for item in files.values()), "B23 process summary changed")
    rows = water.read_table(Path(files["SITES"]["path"]), files["SITES"], ("mode", "seed", "site"))
    arms = water.read_table(Path(files["ATTEMPTS"]["path"]), files["ATTEMPTS"], ("mode", "seed", "site", "arm"))
    verify(
        set(rows) == set(product(old_report.MODES, SEEDS, sites))
        and set(arms) == set(product(old_report.MODES, SEEDS, sites, water.audit.ARMS))
        and files["READBACK"]["count"] == 4
        and files["COST"]["count"] == 4,
        "B23 full independent process report grid",
    )
    proof = dict(
        folder=str(folder),
        run=seal["run"],
        seal=sha(folder / "complete.json"),
        files=files,
        rotation=record["rotation"],
        groups=record["groups"],
        **{k: record[k] for k in ("cpu_s", "wall_s", "peak_mib", "peak_private_mib")},
    )
    return record, rows, arms, proof


def strip_old_site(row, record, seed, site):
    """Only B23's extra cohort/pair labels are removed from the water metric schema."""
    rotated = record["rotation"][str(seed)]["rotated_sites"]
    verify(
        row["co2_group"] == old_report.group_of(site, record["groups"])
        and row["enriched"] == str(site in rotated)
        and row["paired_seed"] == str(site in record["common_seed"][str(seed)])
        and row["paired_both"] == str(site in record["common_all_modes_both_seeds"]),
        "B23 original cohort and paired site flags",
    )
    return {k: v for k, v in row.items() if k not in ("co2_group", "enriched", "paired_seed", "paired_both")}


def old_water_model(root, seed, ident, data, sites, report):
    summary, rows, arms, source = report
    folder = root / old_process.BASE / "process" / str(seed)
    joint_folder = root / old_process.pair.BASE / "process" / "joint" / str(seed)
    record, digest = old_process.sealed(folder, seed)
    joint, joint_digest = old_process.pair.sealed(joint_folder, "joint", seed)
    fit, meta, ck, trial_proof = water.process.accepted_model(root, NAME, seed, ident, data)
    full, joint_ck, rotation, groups = old_process.fit_evidence(root, meta, ck, seed, ident, data)
    old_report.check_pairing(
        record,
        joint,
        full,
        joint_ck,
        rotation,
        groups,
        ident,
        data,
        sites,
        old_process.pair.b5.control_receipt(root, seed),
    )
    verify(
        summary["evidence"][f"{NAME}/{seed}"] == digest
        and summary["evidence"][f"joint/{seed}"] == joint_digest
        and summary["checkpoints"][f"{NAME}/{seed}"] == full
        and summary["checkpoints"][f"joint/{seed}"] == joint_ck
        and summary["rotation"][str(seed)] == rotation
        and summary["groups"] == groups,
        "B23 independent summary bound to original signed processes and teacher",
    )
    normalized = {s: strip_old_site(rows[NAME, seed, s], summary, seed, s) for s in sites}
    attempts = {(s, a): arms[NAME, seed, s, a] for s in sites for a in water.audit.ARMS}
    for (site, _), row in attempts.items():
        verify(
            row["co2_group"] == old_report.group_of(site, groups)
            and row["enriched"] == str(site in rotation["rotated_sites"]),
            "B23 original arm cohort flags",
        )
    evidence = dict(
        run=digest,
        folder=str(folder),
        fit=str(fit),
        checkpoint=ck,
        trial_proof=trial_proof,
        summary=source["run"],
        rotation=rotation,
        joint_checkpoint=joint_ck,
        tables={k: source["files"][k] for k in ("SITES", "ATTEMPTS")},
        joint_process=dict(folder=str(joint_folder), run=joint_digest, seal=sha(joint_folder / "complete.json")),
    )
    return record, folder, meta, normalized, attempts, evidence


def water_model(root, seed, ident, data, sites, name, report):
    raw = (
        old_water_model(root, seed, ident, data, sites, report)
        if name == NAME
        else water.trial_model(root, name, seed, ident)
    )
    record, folder, meta, rows, attempts, evidence = raw
    years = meta["contract"]["years"]
    verify(
        record["sites"] == sites
        and record["runtime"] == ident
        and record["selection"] == data.evidence
        and set(years) == set(sites),
        "B27 same ordinary stations, physical labels and runtime",
    )
    rows, checked = water.check_attempts(folder, record, name, name, seed, data, rows, attempts, years)
    evidence["seal"] = sha(folder / "complete.json")
    evidence["starting"] = meta["starting"]
    return dict(
        sites=rows,
        attempts=checked,
        years=years,
        epochs=meta["epochs"],
        total_years=meta["contract"]["total_years"],
        step=meta["completed"],
        costs={k: record.get(k) for k in ("cpu", "cpu_s", "wall_s", "peak_mib", "peak_private_mib", "git")},
    ), evidence


def water_tables(models, sites, groups):
    physical = water.check_physical(models, sites)
    means, pairs, paired_sites, zero = water.comparisons(models, NAMES, groups)
    gates, stable = water.gates(pairs)
    group_of = {s: g for g, members in groups.items() if g != "all58" for s in members}
    attempts = [dict(**r, group=group_of[r["site"]]) for m in models.values() for r in m["attempts"]]
    scores = [dict(**row, group=group_of[s]) for m in models.values() for s, row in m["sites"].items()]
    for r in paired_sites:
        r["group"] = group_of[r["site"]]
    verify(len(scores) == 232 and len(attempts) == 1160, "B27 ordinary process denominator")
    return dict(
        MEANS=means,
        PAIRS=pairs,
        SITE_PAIRS=paired_sites,
        ZERO_RESPONSE=zero,
        PHYSICAL_RESPONSE=physical,
        GATES=gates,
        EXPOSURE=water.exposures(models, groups),
        SITES=scores,
        ATTEMPTS=attempts,
        FAILURES=[r for r in attempts if r["status"] == "failed"],
        COST=[dict(mode=m, seed=i, **model["costs"]) for (m, i), model in models.items()],
    ), stable


def check_water_evidence(evidence, report):
    def check(path, run, seal):
        folder = Path(path)
        verify(sha(folder / "run.json") == run and sha(folder / "complete.json") == seal, "changed B27 water source")

    check(report["folder"], report["run"], report["seal"])
    verify(all(sha(Path(t["path"])) == t["sha"] for t in report["files"].values()), "changed B23 report table")
    for item in evidence.values():
        check(item["folder"], item["run"], item["seal"])
        ck, path = item["checkpoint"], Path(item["fit"])
        check(path, ck["report"], item["trial_proof"]["seal"])
        meta = read_json(path / "run.json", ck["report"])
        verify(
            sha(path / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"]
            and all(sha(Path(t["path"])) == t["sha"] for t in item["tables"].values()),
            "changed B27 water checkpoint or process table",
        )
        if "joint_process" in item:
            joint = item["joint_process"]
            check(joint["folder"], joint["run"], joint["seal"])


def collect_water(root, ident):
    data = water.process.trace.inputs(root, ident)
    sites = [water.process.trace.REFERENCE] + [s for s in data.rows if s != water.process.trace.REFERENCE]
    groups, selection = water.load_groups(root, sites)
    report = old_water_report(root, ident, data, sites)
    models, evidence = {}, {}
    for name, seed in product(NAMES, SEEDS):
        models[name, seed], evidence[f"{name}/{seed}"] = water_model(root, seed, ident, data, sites, name, report)
    for seed in SEEDS:
        a, b = (models[m, seed] for m in NAMES)
        ea, eb = (evidence[f"{m}/{seed}"] for m in NAMES)
        verify(
            a["years"] == b["years"]
            and a["step"] == b["step"] == 232
            and a["total_years"] == b["total_years"] == 9840
            and a["epochs"] == b["epochs"] == 4
            and ea["starting"] == eb["starting"]
            and ea["trial_proof"]["schedule"] == eb["trial_proof"]["schedule"],
            "B27 matched training start and budget in ordinary process comparison",
        )
    tables, stable = water_tables(models, sites, groups)
    check_water_evidence(evidence, report[3])
    verify(
        sha(root / water.study.OUTPUT / "selection.json") == selection["expand_selection"]
        and sha(root / water.study.OUTPUT.parent.parent / "reference" / "selection.json") == selection["b1_selection"],
        "changed B15 station group selections",
    )
    return tables, dict(
        groups=groups,
        selection=selection,
        physical_selection=data.evidence,
        evidence=evidence,
        legacy_summary=report[3],
        stable=stable,
    )


def run(args):
    started = process_time(), perf_counter()
    root = args.root.resolve()
    verify(
        root == decision.trial.ROOT.resolve()
        and args.output.resolve() == location(root, args.kind).resolve()
        and not args.output.exists(),
        "fresh B27 legacy comparison root",
    )
    proc, ident = runtime(args)
    ids = identity(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    source, protocol, registry_digest = sources(args.kind), protocols(args.kind), decision.trial.registry_source()
    if args.kind == "decision":
        rows, evidence = collect_decision(root, ident)
        fields = dict(
            objective=NAME,
            reference=BASELINE,
            main=list(decision.MAIN),
            seeds=list(SEEDS),
            backends=list(decision.BACKENDS),
            inputs=evidence,
            eligibility=rows["eligibility"][0],
            b25_development_eligible=all(r["b25_development_eligible"] for r in rows["b25_development"]),
            counts={k: len(v) for k, v in rows.items()},
        )
    else:
        water.process.trace.batch_parents.check_runtime(args, ids)
        rows, fields = collect_water(root, ident)
        fields.update(baseline=BASELINE, candidate=NAME, protocol=water.PLAN_SHA)
    verify(
        source == sources(args.kind)
        and protocol == protocols(args.kind)
        and registry_digest == decision.trial.registry_source(),
        "changed B27 bridge sources or protocol",
    )
    if args.kind == "decision":
        hashes = decision.seed_summary.scale.export(
            args.output, {f"BRIDGE_TRIAL_DECISION_{k.upper()}": v for k, v in rows.items() if v}
        )
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        fields["files"] = {
            name: (
                water.audit.save(args.output / ("BRIDGE_TRIAL_WATER_" + name + ".tsv"), table)
                if table
                else water.process.read.save(args.output / ("BRIDGE_TRIAL_WATER_" + name + ".tsv"), table)
            )
            for name, table in rows.items()
        }
        hashes = {}
    record = dict(
        **ids,
        worktree=worktree_identity(),
        runtime=ident,
        environment=ENV,
        source=source,
        protocols=protocol,
        registry_source=registry_digest,
        **fields,
        **decision.trial.resources(proc, args.cpu, started),
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(args.kind, NAME, BASELINE, record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
