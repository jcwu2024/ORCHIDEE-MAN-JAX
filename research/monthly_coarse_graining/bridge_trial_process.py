"""One registered final M48 trial on the ordinary 58-site signed process grid."""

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
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", choices=(43, 71), type=int, required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

from . import bridge_direction_process as direction
from . import bridge_direction_process_summary as direction_read
from . import bridge_lag_process_summary as readback
from . import bridge_pair_process as pair
from . import bridge_pair_process_summary as b10
from . import bridge_report as audit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = pair.BASE.parent / "trials"
SEEDS, STEPS, PARAMETERS = (43, 71), (232, 1450), direction.PARAMETERS
trace, read, TABLES = pair.trace, pair.read, pair.TABLES
site_trace = direction.site_trace
REPORTS = ("SITES", "ARM_LEVELS", "ARM_RESPONSE", "ATTEMPTS", "FAILURES", "READBACK")
REQUIRED_SCORES = (
    "h_mae",
    "h_bias",
    "q_mae",
    "q_bias",
    "response_supply_error_abs",
    "response_supply_physical_abs",
    "response_qsurf_error_abs",
    "root_support_miss",
    "root_support_missing",
    "root_support_extra",
    "root_tv",
    "stempdiag_mae",
    "A",
    "B",
    "D",
)


def location(root, name, seed):
    verify(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) is not None and seed in SEEDS,
        "registered process trial name and seed",
    )
    return Path(root) / BASE / name / "process" / str(seed)


def source_ids():
    # Trial registrations can grow while previously accepted per-model proofs stay fixed.
    names = (
        *b10.SOURCES,
        "bridge_direction_process",
        "bridge_direction_process_summary",
        "bridge_lag_process_summary",
        "bridge_trial_process",
    )
    return scripts(tuple(dict.fromkeys(names)))


def model_scope(meta, active, ck, seed, ident, data):
    active = set(active)
    years, rows = meta["contract"]["years"], meta["roster"]["rows"]
    verify(
        seed in SEEDS
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["completed"] == ck["step"]
        and ck["step"] in STEPS
        and meta["control"] is False
        and meta["contract"]["seed"] == seed
        and meta["runtime"] == ident
        and meta["network"] == ck["network"] == trace.seed_fit.configuration("expanded", "short", "m48", seed)
        and meta["parameters"] == PARAMETERS
        and meta["physics"] == trace.replay.PHYSICS
        and meta["arms"] == list(read.ARMS)
        and meta["roster"]["group"] == "train"
        and len(rows) == len(active) == len(data.rows) == 58
        and active == {r["site"] for r in rows if r["status"] == "admitted"} == set(years) == set(data.rows)
        and all(years[s] == 24 for s in data.extended)
        and len(data.extended) == 8
        and set(years.values()) == {6, 24}
        and sum(n == 24 for n in years.values()) in (8, 20),
        "ordinary M48 final checkpoint and actual training windows",
    )


def accepted_model(root, name, seed, ident, data):
    from . import bridge_trials as registry

    location(root, name, seed)
    verify(registry.BASE == BASE and tuple(registry.SEEDS) == SEEDS, "trial registry identity")
    path, meta, active, ck, proof = registry.accepted(root, name, seed, ident)
    verify(isinstance(proof, dict), "registered trial evidence")
    path = Path(path).resolve()
    model_scope(meta, active, ck, seed, ident, data)
    verify(
        ck == trace.shared_assess.provenance(path, ck["step"], meta["roster"])
        and sha(path / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"],
        "registered trial weights and fit receipt",
    )
    return path, meta, ck, json.loads(json.dumps(proof, allow_nan=False))


def fit_fields(name, seed, model):
    path, meta, ck, proof = model
    return dict(
        name=name,
        mode=name,
        seed=seed,
        fit_path=str(path),
        checkpoint=ck,
        trial_proof=proof,
        training_windows=meta["contract"]["years"],
        training_roster=meta["roster"],
        training_protocol=meta["contract"]["protocol"],
        parameters=meta["parameters"],
        network=meta["network"],
        starting=meta.get("starting"),
        fit_objective=meta.get("objective"),
    )


def check_record(record, name, seed, ident, data, model):
    expected = fit_fields(name, seed, model)
    sites = [trace.REFERENCE] + [s for s in data.rows if s != trace.REFERENCE]
    verify(
        all(record[k] == v for k, v in expected.items())
        and record["runtime"] == ident
        and record["environment"] == ENV
        and record["selection"] == data.evidence
        and record["sites"] == sites
        and record["protocol"] == sha(trace.PLAN) == trace.PLAN_SHA
        and record["source"] == source_ids()
        and record["physics"] == trace.replay.PHYSICS,
        "trial process model proof, source or common site roster changed",
    )


def check_reference_controls(folder, record, seen):
    """B18's successful reference arms retain the original signed-control receipt."""
    ticket = audit.read_json(folder / trace.REFERENCE / "site.json", record["receipts"][trace.REFERENCE])
    for arm in read.ARMS:
        if seen[trace.REFERENCE, arm] == "ok":
            c = ticket["arms"][arm]["control"]
            verify(
                c["pass_all"]
                and 0 <= c["max_abs"] <= 1e-8
                and c["mismatch"] == 0
                and c["count"] > 0
                and c["leaves"] > 0,
                "trial public signed reference control",
            )


def independent_readback(folder, record, data, sources):
    """Repeat the B10 raw reduction and verify 48 carried memory values for every success."""
    key = record["mode"], record["seed"]
    sites = record["sites"]
    seen = b10.b5.inspect_trace(folder, record, key[1], key[0])
    check_reference_controls(folder, record, seen)
    bundles = {key: (folder, record)}
    tables = b10.b5.read_tables(folder, record, {key: seen})
    checked = dict(rows=0, max_abs=0.0, memory=0)
    processed = {name: set() for name in tables}
    for index, site in enumerate(sites, 1):
        current = {name: [] for name in TABLES}
        read.site_rows(site, data, bundles, current)
        for name, rows in current.items():
            for row in rows:
                k = audit.key(row, audit.TABLES[name])
                verify(k not in processed[name] and k in tables[name], "trial raw process row identity")
                maximum = readback.check_row(row, tables[name][k])
                checked["rows"] += 1
                checked["max_abs"] = max(checked["max_abs"], maximum)
                processed[name].add(k)
        for arm in read.ARMS:
            if seen[site, arm] == "ok":
                direction_read.check_m48_memory(folder / site / (arm + ".npz"))
                checked["memory"] += 1
        if index % 5 == 0 or index == len(sites):
            print("trial readback", key, index, site, flush=True)
    verify(all(processed[k] == set(tables[k]) for k in tables), "all independently read trial metrics")
    b10.carbon_readback(tables, bundles, sources, sites)
    return tables, seen, checked


def summarize(record, tables, seen, checked):
    levels, changes, scores = b10.process_fields(tables)
    name, seed, years = record["mode"], record["seed"], record["training_windows"]

    def station(site):
        return dict(mode=name, seed=seed, site=site, cohort=audit.cohort(site), training_years=years[site])

    complete = {site for m, i, site in scores if (m, i) == (name, seed)}
    rows = []
    for site in record["sites"]:
        metrics = scores.get((name, seed, site), {})
        row = dict(
            **station(site),
            complete=site in complete,
            **dict.fromkeys(REQUIRED_SCORES),
            h_zero_response_mae=None,
            h_response_minus_zero=None,
        )
        row.update(metrics)
        if metrics:
            zero = metrics["response_supply_physical_abs"]
            row.update(h_zero_response_mae=zero, h_response_minus_zero=metrics["response_supply_error_abs"] - zero)
        rows.append(row)

    def arm_rows(values):
        return [
            dict(**station(site), arm=arm, complete=site in complete, **metrics)
            for (m, i, site, arm), metrics in values.items()
            if (m, i) == (name, seed)
        ]

    attempts = [
        dict(
            **station(site),
            arm=arm,
            status=status,
            reason=tables["failures"].get((name, seed, site, arm), {}).get("reason", ""),
        )
        for (site, arm), status in seen.items()
    ]
    return dict(
        SITES=rows,
        ARM_LEVELS=arm_rows(levels),
        ARM_RESPONSE=arm_rows(changes),
        ATTEMPTS=attempts,
        FAILURES=[r for r in attempts if r["status"] != "ok"],
        READBACK=[dict(mode=name, seed=seed, **checked)],
    )


def sealed(root, name, seed, ident):
    """Revalidate this model's current accepted proof and both sealed output table sets."""
    root = Path(root).resolve()
    folder = location(root, name, seed)
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", seal["run"])
    data = trace.inputs(root, ident)
    model = accepted_model(root, name, seed, ident, data)
    check_record(record, name, seed, ident, data, model)
    verify(
        not (folder / "failure.json").exists()
        and record["sites"] == list(record["receipts"])
        and set(record["files"]) == set(TABLES)
        and set(record["reports"]) == set(REPORTS)
        and record["control"] == pair.b5.control_receipt(root, seed),
        "trial complete process receipt",
    )
    successes, failures = (record["files"][k]["count"] for k in ("supply", "failures"))
    verify(
        seal == dict(run=seal["run"], sites=58, attempts=290, successes=successes, failures=failures)
        and successes + failures == 290
        and record["reports"]["ATTEMPTS"]["count"] == 290
        and record["reports"]["SITES"]["count"] == 58
        and record["readback"]["memory"] == successes,
        "trial complete attempt and raw readback count",
    )
    for key, evidence in record["files"].items():
        verify(sha(folder / (key + ".tsv")) == evidence["sha"], "trial raw table changed")
    for key, evidence in record["reports"].items():
        verify(sha(folder / ("BRIDGE_TRIAL_PROCESS_" + key + ".tsv")) == evidence["sha"], "trial report table changed")
    return record, seal["run"]


def run(args):
    import jax

    cpu, wall = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    folder = args.output
    verify(
        folder.resolve() == location(root, args.name, args.seed).resolve()
        and not folder.exists()
        and sha(trace.PLAN) == trace.PLAN_SHA,
        "registered trial process location",
    )
    data = trace.inputs(root, ident)
    data.cache_size = 1
    roster, sources = audit.source_roster(root, data.evidence)
    verify(list(data.rows) == roster, "trial ordinary six-year physical roster")
    model = accepted_model(root, args.name, args.seed, ident, data)
    fit, meta, ck, _ = model
    p, norm, _ = trace.batch_parents.restore(fit, meta, ck["step"])
    verify(sum(v.size for v in jax.tree.leaves(p)) == PARAMETERS, "trial M48 network parameter count")
    sites = [trace.REFERENCE] + [s for s in data.rows if s != trace.REFERENCE]
    record = dict(
        **ids,
        **fit_fields(args.name, args.seed, model),
        protocol=trace.PLAN_SHA,
        source=source_ids(),
        runtime=ident,
        environment=ENV,
        control=pair.b5.control_receipt(root, args.seed),
        selection=data.evidence,
        sites=sites,
        builds={},
        receipts={},
    )
    compiler = trace.signed_audit.Compiler(record["builds"])
    raw = {name: [] for name in TABLES}
    folder.mkdir(parents=True, exist_ok=False)
    current = None

    def measure():
        memory = process.memory_info()
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=memory.peak_wset / 2**20,
            peak_private_mib=memory.peak_pagefile / 2**20,
        )
        verify(record["peak_mib"] < 3072 and process.cpu_affinity() == [args.cpu], "trial CPU or memory bound")

    try:
        for index, site in enumerate(sites, 1):
            current = site
            target = folder / site
            site_trace(data, site, compiler, p, norm, target)
            record["receipts"][site] = sha(target / "site.json")
            read.site_rows(site, data, {(args.name, args.seed): (folder, record)}, raw)
            measure()
            write(folder / "run.json", record)
            if index % 5 == 0 or index == len(sites):
                print(args.name, args.seed, index, round(record["cpu_s"], 2), flush=True)
        current = None
        verify(len(raw["supply"]) + len(raw["failures"]) == 290, "trial planned 58 × 5 forecasts")
        record["files"] = {name: read.save(folder / (name + ".tsv"), rows) for name, rows in raw.items()}
        del raw
        tables, seen, checked = independent_readback(folder, record, data, sources)
        outcome = summarize(record, tables, seen, checked)
        verify(
            len(outcome["ATTEMPTS"]) == 290
            and len(outcome["SITES"]) == 58
            and checked["memory"] == record["files"]["supply"]["count"],
            "trial complete readback denominator",
        )
        record["reports"] = {
            name: audit.save(folder / ("BRIDGE_TRIAL_PROCESS_" + name + ".tsv"), rows)
            if rows
            else read.save(folder / ("BRIDGE_TRIAL_PROCESS_" + name + ".tsv"), rows)
            for name, rows in outcome.items()
        }
        record["readback"] = checked
        check_record(
            record,
            args.name,
            args.seed,
            ident,
            trace.inputs(root, ident),
            accepted_model(root, args.name, args.seed, ident, data),
        )
        verify(record["control"] == pair.b5.control_receipt(root, args.seed), "unchanged B10 signed control")
        measure()
        write(folder / "run.json", record)
        stamp = sha(folder / "run.json")
        write(
            folder / "complete.json",
            dict(
                run=stamp,
                sites=58,
                attempts=290,
                successes=record["files"]["supply"]["count"],
                failures=record["files"]["failures"]["count"],
            ),
        )
        print("complete", args.name, args.seed, stamp, flush=True)
    except Exception as exc:
        write(
            folder / "failure.json",
            dict(
                site=current,
                reason=repr(exc),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                receipts=record["receipts"],
            ),
        )
        raise


if __name__ == "__main__":
    run(args)
