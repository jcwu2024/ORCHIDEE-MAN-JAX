"""One verified M48 trial: original development, long forecasts and independent scores."""

import argparse
import json
import os
import re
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
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--kind", choices=("validation", "long", "summary"), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from . import bridge_annual as annual
from . import bridge_fit_summary as paired
from . import bridge_pair_assess as pair
from . import bridge_pair_assess_summary as scores
from . import seed_summary, weak_directions
from .compact_audit import read_json, sha
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT, SEEDS, KINDS, STEPS = pair.ROOT, pair.SEEDS, pair.KINDS, pair.STEPS
BASE = pair.original.BRIDGE / "trials"
ANNUAL_TABLES = ("annual_trajectories", "annual_periods", "annual_original_scores", "annual_attempts")
TABLES = (*scores.TABLES, *ANNUAL_TABLES)


def forecast_path(root, name, seed, kind):
    verify(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) is not None and seed in SEEDS and kind in (*KINDS, "summary"),
        "registered trial assessment scope",
    )
    return Path(root) / BASE / name / "assess" / str(seed) / kind


def registry_source():
    return scripts(("bridge_trials",))["bridge_trials"]


def source_ids():
    # Adding a registered trial does not invalidate sealed forecasts of existing trials.
    return scores.source_ids() | scripts(("bridge_annual", "bridge_trial_assess"))


def choice_protocol():
    digest = sha(seed_summary.choices.PLAN)
    verify(digest == seed_summary.choices.PROTOCOL, "fixed three-choice protocol")
    return digest


def registered(root, name, seed, ident):
    from . import bridge_trials as registry

    forecast_path(root, name, seed, "summary")
    verify(registry.BASE == BASE and tuple(registry.SEEDS) == SEEDS, "trial registry location")
    path, meta, active, ck, proof = registry.accepted(root, name, seed, ident)
    path = Path(path).resolve()
    rows = meta["roster"]["rows"]
    years = meta["contract"]["years"]
    verify(
        meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["completed"] == ck["step"] == STEPS
        and meta["control"] is False
        and meta["contract"]["seed"] == seed
        and meta["runtime"] == ident
        and meta["network"] == ck["network"] == pair.evaluator.network("m48", seed)
        and meta["parameters"] == pair.evaluator.COUNTS["m48"]
        and meta["physics"] == pair.long.long_panel.PHYSICS
        and meta["arms"] == list(pair.weak_directions.FIT_ARMS)
        and meta["roster"]["group"] == "train"
        and len(rows) == len(active) == 58
        and active == {r["site"] for r in rows if r["status"] == "admitted"} == set(years)
        and set(years.values()) == {6, 24}
        and len([s for s in active if years[s] == 24]) in (8, 20)
        and all(years.get(s) == 24 for s in pair.long.MAIN)
        and isinstance(proof, dict),
        "registered trial M48 fit and actual training windows",
    )
    # Normalize the model-specific receipt to its JSON representation before comparing it.
    return path, meta, active, ck, json.loads(json.dumps(proof, allow_nan=False))


def fit_fields(name, seed, inputs):
    path, meta, _, ck, proof = inputs
    return dict(
        name=name,
        objective=name,
        seed=seed,
        fit_kind="trial",
        fit_objective=meta["objective"],
        fit=ck,
        fit_path=str(path),
        trial_proof=proof,
        starting=meta["starting"],
        training_protocol=meta["contract"]["protocol"],
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        network=meta["network"],
    )


def check_identity(record, name, seed, inputs):
    expected = fit_fields(name, seed, inputs)
    verify(
        all(record[k] == v for k, v in expected.items())
        and re.fullmatch(r"[0-9a-f]{64}", record["registry_source"]) is not None,
        "trial assessment identity or accepted model proof changed",
    )


def check_unchanged(inputs, source, registry_digest, protocol):
    path, meta, _, ck, _ = inputs
    verify(
        source == source_ids()
        and registry_digest == registry_source()
        and protocol == pair.batch.protocol_digest()
        and pair.shared_assess.provenance(path, STEPS, meta["roster"]) == ck
        and pair.spatial_evidence.digest(path / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"],
        "changed trial checkpoint, scorer or registry during this assessment",
    )


def assessment_record(args, ident, ids, source, registry_digest, inputs):
    _, meta, _, ck, _ = inputs
    return dict(
        **ids,
        **fit_fields(args.name, args.seed, inputs),
        format=1,
        kind=args.kind,
        variant=meta["variant"],
        task=meta["task"],
        mode=meta["mode"],
        group="validation" if args.kind == "validation" else "train",
        runtime=ident,
        environment=dict(ENV),
        source=source,
        registry_source=registry_digest,
        protocol=pair.batch.protocol_digest(),
        parameters=meta["parameters"],
        **pair.evaluator.fingerprints(ck, meta["physics"]),
        obs=list(OBS),
        sites={},
        builds={},
    )


def resources(proc, cpu, started):
    result = dict(
        cpu_s=process_time() - started[0],
        wall_s=perf_counter() - started[1],
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(result["peak_mib"] < 3072 and proc.cpu_affinity() == [cpu], "trial memory and CPU limit")
    return result


def forecast(args, ident, context, inputs, proc, started):
    path, meta, active, ck, _ = inputs
    source, registry_digest = context["source"], context["registry_source"]
    ids = {k: v for k, v in context.items() if k not in ("source", "registry_source")}
    record = assessment_record(args, ident, ids, source, registry_digest, inputs)
    verify(record["physics"] == meta["physics"], "accepted physical tree")
    panel = args.root / pair.long.PANEL
    roster = pair.capacity.original_roster(args.root, meta, active, args.kind)
    if args.kind == "validation":
        development = pair.original.development_roster(panel, active)
        record.update(roster=development, plan=record["protocol"], arms=list(pair.dev.ARMS), historical={})
        items = development["rows"]
    else:
        old, new, manifests = pair.long.frozen_references(args.root, roster)
        record.update(
            roster=meta["roster"],
            reference_roster=roster,
            physical=manifests,
            windows=pair.long.WINDOWS,
            score_floor=pair.shared_score.FLOOR,
        )
        items = pair.long.SITES
    forecasts = pair.evaluator.predictors(path, meta, ck, record["builds"])
    args.output.mkdir(exist_ok=False, parents=True)

    def persist():
        record.update(resources(proc, args.cpu, started))
        write(args.output / "run.json", record)

    persist()
    for item in items:
        if args.kind == "validation":
            site = item["site"]
            entry = pair.cross.validation_site(panel, item, ident, record["physics"], forecasts, args.output / site)
            statuses = {b: entry[b]["status"] for b in pair.dev.BACKENDS}
        else:
            site = item
            entry = pair.cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            statuses = {b: v["status"] for b, v in entry.get("backends", {}).items()}
        record["sites"][site] = entry
        persist()
        print(args.name, args.seed, site, entry["status"], statuses, flush=True)
    if args.kind == "validation":
        verify(pair.original.development_roster(panel, active) == development, "changed development roster")
        summary = pair.dev.summarize(record["sites"])
    else:
        verify(pair.long.frozen_references(args.root, roster)[2] == manifests, "changed long physical reference")
        summary = pair.long.summarize(record["sites"])
    verify(pair.capacity.original_roster(args.root, meta, active, args.kind) == roster, "changed reference roster")
    check_unchanged(inputs, source, registry_digest, record["protocol"])
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", pair.capacity.seal(record, sha(args.output / "run.json")))
    return record


def read_forecast(root, name, seed, kind, ident, inputs, source, *, raw):
    """Validate a forecast receipt, optionally repeating its original daily and final-state audit."""
    path = forecast_path(root, name, seed, kind).resolve()
    record, digest = weak_directions.complete_report(path)
    _, meta, active, ck, _ = inputs
    protocol = pair.batch.protocol_digest()
    seal = read_json(path / "complete.json")
    verify(record["kind"] == kind, "wrong trial forecast domain")
    check_identity(record, name, seed, inputs)
    pair.evaluator.verify_receipt(record, digest, seal, meta, ck, ident, source, protocol)
    n = None
    if raw:
        roster = pair.capacity.original_roster(root, meta, active, kind)
        if kind == "validation":
            pair.evaluator.verify_development(
                record, pair.original.development_roster(root / pair.long.PANEL, active), protocol
            )
            n = pair.review.check_validation(root, path, record, ident, {})
        else:
            pair.evaluator.verify_long(record, meta, roster)
            n = pair.review.check_long(root, path, record, ident)
        verify(sha(path / "run.json") == digest and read_json(path / "complete.json") == seal, "changed raw forecast")
    return record, digest, n


def readback(root, folder, ident):
    root, folder = Path(root), Path(folder).resolve()
    verify(root.resolve() == ROOT.resolve(), "fixed trial physical root")
    parts = folder.relative_to((root / BASE).resolve()).parts
    verify(len(parts) == 4 and parts[1] == "assess" and parts[3] in KINDS, "trial forecast path")
    name, _, seed, kind = parts
    verify(folder == forecast_path(root, name, int(seed), kind).resolve(), "canonical trial forecast path")
    source, registry_digest = source_ids(), registry_source()
    inputs = registered(root, name, int(seed), ident)
    record, digest, n = read_forecast(root, name, int(seed), kind, ident, inputs, source, raw=True)
    check_unchanged(inputs, source, registry_digest, record["protocol"])
    return record, digest, n


def annual_tables(folder, record, digest):
    """Use the independently verified long scores; preserve physical years for failed entries."""
    results = {}
    for site in annual.MAIN:
        entry = record["sites"][site]
        verify(entry["role"] == "main" and entry["status"] in ("ok", "model_failed"), "original eight site status")
        physical = None
        for backend in annual.BACKENDS:
            attempt = entry["backends"][backend]
            modeled, original = None, None
            if attempt["status"] == "ok":
                scores_by_year = attempt["periods"]["annual"]
                verify(
                    tuple((r["first_year"], r["last_year"], r["days"]) for r in scores_by_year)
                    == tuple((y, y, 365) for y in annual.YEARS),
                    "original annual clock",
                )
                ref, modeled = (
                    np.array([[r[k][v] for v in annual.OBS] for r in scores_by_year], dtype=np.float64)
                    for k in ("physical", "predicted")
                )
                verify(np.isfinite(ref).all() and np.isfinite(modeled).all(), "finite annual values")
                if physical is not None:
                    np.testing.assert_array_equal(physical, ref)
                physical = ref
                original = {
                    w: {k: attempt["periods"][w][k] for k in ("T", "components", "stock_end_error")}
                    for w in annual.WINDOWS
                }
            else:
                verify(
                    attempt["status"] == "failed" and attempt["reason"] and "periods" not in attempt,
                    "failed annual forecast",
                )
            results[record["objective"], record["seed"], backend, site] = dict(
                status=attempt["status"],
                reason=attempt.get("reason"),
                modeled=modeled,
                original_scores=original,
                reference_sha=entry["reference"],
                daily_sha=attempt.get("daily"),
                final_sha=attempt.get("final"),
                attempt_sha=attempt["attempt_receipt"],
                report=digest,
                checkpoint=record["fit"]["weights"],
                parameters=entry["parameters"],
                training_years=record["training_windows"][site],
            )
        if physical is None:
            ref, _ = annual.reference(folder / site, entry)
            physical = annual.annual_values(ref)
        for backend in annual.BACKENDS:
            results[record["objective"], record["seed"], backend, site]["physical"] = physical
    trajectories, periods, original, attempts = annual.site_tables(results)
    tables = (trajectories, list(periods.values()), original, attempts)
    return {
        name: [dict(objective=record["objective"], **r) for r in rows]
        for name, rows in zip(ANNUAL_TABLES, tables, strict=True)
    }


def check_tables(tables, name, seed, success):
    verify(set(tables) == set(TABLES) and set(success) == set(KINDS), "trial score tables")
    for rows in tables.values():
        verify(all(r["objective"] == name and int(r["seed"]) == seed for r in rows), "trial score identity")
    paired.check_attempts(tables, (name,))
    verify(
        len(tables["attempts"]) == 68
        and len(tables["development"]) == 16
        and len(tables["endpoints"]) == 20
        and len(tables["overview"]) == 2
        and len(tables["work"]) == 3
        and len(tables["choices"]) == 3 * sum(int(r["development_n"]) for r in tables["overview"])
        and len(tables["terms"]) == 3 * len(tables["choices"]),
        "trial original scoring denominators",
    )
    for kind, domain in (("validation", "development"), ("long", "long")):
        verify(
            sum(r["domain"] == domain and r["status"] == "ok" for r in tables["attempts"]) == success[kind],
            "trial independently read trajectory count",
        )
    states = {
        (r["backend"], r["site"]): r["status"]
        for r in tables["attempts"]
        if r["domain"] == "long" and r["site"] in annual.MAIN
    }
    good_long = {(r["backend"], r["site"]) for r in tables["attempts"] if r["domain"] == "long" and r["status"] == "ok"}
    raw_years = {(r["backend"], r["site"], int(r["year"])) for r in tables["annual"]}
    verify(
        len(tables["annual"]) == len(raw_years)
        and raw_years == {(*slot, year) for slot in good_long for year in annual.YEARS},
        "trial complete successful annual source grid",
    )
    slots = {(b, s) for b in annual.BACKENDS for s in annual.MAIN}
    verify(set(states) == slots, "trial eight main annual stations")
    dimensions = {
        "annual_trajectories": ("year", tuple(str(y) for y in annual.YEARS)),
        "annual_periods": ("window", tuple(annual.WINDOWS)),
        "annual_original_scores": ("window", tuple(annual.WINDOWS)),
    }
    for table, (field, values) in dimensions.items():
        rows = tables[table]
        extra = ("variable",) if table == "annual_periods" else ()
        keys = {(r["backend"], r["site"], str(r[field]), *(r[k] for k in extra)) for r in rows}
        expected = {
            (*slot, val, *var)
            for slot in slots
            for val in values
            for var in (tuple((v,) for v in annual.OBS) if extra else ((),))
        }
        verify(len(rows) == len(keys) and keys == expected, "trial annual grid " + table)
    verify(
        len(tables["annual_attempts"]) == len(slots)
        and {(r["backend"], r["site"]) for r in tables["annual_attempts"]} == slots,
        "trial annual attempts",
    )
    for table in ANNUAL_TABLES:
        verify(
            all(r["status"] == states[r["backend"], r["site"]] for r in tables[table]),
            "trial annual failure status " + table,
        )
    for row in tables["annual_trajectories"]:
        for name in annual.OBS:
            verify(paired.number(row[f"{name}_physical"]) is not None, "missing annual reference")
            verify(
                (paired.number(row[f"{name}_predicted"]) is not None) == (row["status"] == "ok"),
                "scored failed annual forecast",
            )


def dependencies(paths, fit, records, receipts):
    proof = {str(fit.resolve()): records["validation"]["fit"]["report"]}
    proof.update({str(paths[k].resolve()): receipts[k] for k in KINDS})
    seals = {p: sha(Path(p) / "complete.json") for p in proof}
    return proof, seals


def check_dependencies(proof, seals):
    verify(set(proof) == set(seals), "trial dependency seals")
    verify(
        all(sha(Path(p) / "run.json") == h and sha(Path(p) / "complete.json") == seals[p] for p, h in proof.items()),
        "changed trial source receipts",
    )


def summarize(args, ident, context, inputs, proc, started):
    paths = {k: forecast_path(args.root, args.name, args.seed, k).resolve() for k in KINDS}
    choice = choice_protocol()
    source, protocol = context["source"], pair.batch.protocol_digest()
    records, digests, success = {}, {}, {}
    for kind in KINDS:
        records[kind], digests[kind], success[kind] = read_forecast(
            args.root, args.name, args.seed, kind, ident, inputs, source, raw=True
        )
    fit, meta, _, _, _ = inputs
    records["fit"] = meta
    proof, seals = dependencies(paths, fit, records, digests)
    tables = scores.extract(args.root, records, paths, ident, success)
    tables.update(annual_tables(paths["long"], records["long"], digests["long"]))
    check_tables(tables, args.name, args.seed, success)
    check_dependencies(proof, seals)
    check_unchanged(inputs, source, context["registry_source"], protocol)
    verify(choice == choice_protocol(), "changed three-choice scorer")
    hashes = seed_summary.scale.export(args.output, {k: v for k, v in tables.items() if v})
    record = dict(
        **context,
        **fit_fields(args.name, args.seed, inputs),
        runtime=ident,
        kind="summary",
        protocol=protocol,
        scoring_protocol=protocol,
        choice_protocol=choice,
        proof=proof,
        seals=seals,
        successful=success,
        counts={k: len(v) for k, v in tables.items()},
        development=list(pair.original.DEVELOPMENT),
        main=list(pair.long.MAIN),
        **resources(proc, args.cpu, started),
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    return record


def load_summary(root, name, seed, ident):
    """Reopen verified tables; later additions to the registry may keep the same accepted proof."""
    root = Path(root)
    verify(root.resolve() == ROOT.resolve(), "fixed trial physical root")
    folder = forecast_path(root, name, seed, "summary").resolve()
    record, digest = weak_directions.complete_report(folder)
    seal = read_json(folder / "complete.json")
    source, registry_digest = source_ids(), registry_source()
    inputs = registered(root, name, seed, ident)
    check_identity(record, name, seed, inputs)
    verify(
        record["kind"] == "summary"
        and record["runtime"] == ident
        and record["source"] == source
        and record["protocol"] == record["scoring_protocol"] == pair.batch.protocol_digest()
        and record["choice_protocol"] == choice_protocol()
        and tuple(record["development"]) == pair.original.DEVELOPMENT
        and tuple(record["main"]) == pair.long.MAIN,
        "trial sealed score identity",
    )
    paths = {k: forecast_path(root, name, seed, k).resolve() for k in KINDS}
    records, digests = {}, {}
    for kind in KINDS:
        records[kind], digests[kind], _ = read_forecast(root, name, seed, kind, ident, inputs, source, raw=False)
    proof, seals = dependencies(paths, inputs[0], records, digests)
    verify(proof == record["proof"] and seals == record["seals"], "changed trial summary dependency")
    counts = record["counts"]
    verify(
        set(counts) == set(TABLES) and set(seal) == {"run", *(k for k, n in counts.items() if n)}, "trial table seals"
    )
    tables = {k: paired.table(folder / (k + ".tsv"), seal[k], n) if n else [] for k, n in counts.items()}
    check_tables(tables, name, seed, record["successful"])
    check_dependencies(proof, seals)
    check_unchanged(inputs, source, registry_digest, record["protocol"])
    verify(sha(folder / "run.json") == digest and read_json(folder / "complete.json") == seal, "changed trial summary")
    return tables, dict(
        **fit_fields(name, seed, inputs),
        path=str(folder),
        report=digest,
        receipt=sha(folder / "complete.json"),
        registry_source=record["registry_source"],
        proof=proof,
        seals=seals,
        successful=record["successful"],
        tables={k: seal.get(k) for k in TABLES},
    )


def run(args):
    started = process_time(), perf_counter()
    verify(args.root.resolve() == ROOT.resolve(), "fixed trial physical root")
    verify(
        args.output.resolve() == forecast_path(args.root, args.name, args.seed, args.kind).resolve()
        and not args.output.exists(),
        "fresh registered trial assessment",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    context = dict(
        **identity(args), worktree=worktree_identity(), source=source_ids(), registry_source=registry_source()
    )
    inputs = registered(args.root, args.name, args.seed, ident)
    if args.kind == "summary":
        return summarize(args, ident, context, inputs, proc, started)
    return forecast(args, ident, context, inputs, proc, started)


if __name__ == "__main__":
    run(cli)
