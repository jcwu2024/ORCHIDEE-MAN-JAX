"""Independently read B17 signed archives and compare the registered training-site process scores."""

import argparse
import os
from itertools import product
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
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_lag_process as proc
from . import bridge_pair_process_summary as b10
from . import bridge_report as audit
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASELINE = "joint"
MODES = (BASELINE, *proc.MODES)
COMPARISONS = (("water", "canopy"), (BASELINE, "water"), (BASELINE, "canopy"))
PRIMARY = ("h_mae", "response_supply_error_abs")
COHORTS = b10.COHORTS


def source_files():
    return tuple(dict.fromkeys((*proc.source_files(), *b10.SOURCES, "bridge_lag_process_summary")))


def saved_checkpoint(root, r, mode, seed, ident, data):
    ck = r["checkpoint"]
    expected = root / (proc.pair.BASE if mode == BASELINE else proc.BASE) / "fit" / mode / str(seed)
    verify(root / ck["folder"] == expected, "B17/B10 fit directory")
    training = audit.read_json(expected / "run.json", ck["report"])
    core = {k: ck[k] for k in ("report", "step", "weights", "network")}
    if mode == BASELINE:
        from . import bridge_lag_fit as fit

        start = proc.pair.original_start(root, seed)
        proc.pair.check_fit(training, mode, seed, ident, data, start)
        audit.checked_sources(training["source"], Path(__file__).parent)
        verify(
            ck["report"] == fit.JOINT[seed]
            and ck["start"] == start
            and core == proc.trace.shared_assess.provenance(expected, proc.UPDATES, training["roster"])
            and ck["network"] == start["network"]
            and r["control"] == proc.pair.b5.control_receipt(root, seed),
            "B10 joint reference checkpoint",
        )
        audit.checked(expected / training["checkpoints"][str(proc.UPDATES)]["file"], ck["weights"])
    else:
        verify(ck == proc.checkpoint(root, training, core, mode, seed, ident, data), "B17 readback checkpoint")
    return ck


def inspect_receipts(folder, record, mode, seed):
    """Authenticate site/arm receipts and the complete planned denominator before raw metric readback."""
    verify(
        (record["mode"], record["seed"]) == (mode, seed)
        and len(record["sites"]) == 58
        and record["sites"] == list(record["receipts"])
        and record["physics"] == audit.PHYSICS,
        "process identity",
    )
    cases, tickets = {}, {}
    for site in record["sites"]:
        ticket = audit.read_json(folder / site / "site.json", record["receipts"][site])
        verify(ticket["site"] == site and tuple(ticket["arms"]) == audit.ARMS, "process site or arm roster")
        tickets[site] = ticket
        for arm, item in ticket["arms"].items():
            status = item["status"]
            if status == "ok":
                verify(
                    max(item["closure"].values()) < 1e-8 and item["last_clock"] == 140160, "process carbon and clock"
                )
                if site == proc.trace.REFERENCE:
                    control = item["control"]
                    verify(
                        control["pass_all"]
                        and control["max_abs"] <= 1e-8
                        and control["mismatch"] == 0
                        and control["count"] > 0
                        and control["leaves"] > 0,
                        "public signed forecast control",
                    )
                    if mode in proc.MODES:
                        verify(control["standard"] == "signed", "B17 same candidate control")
                if mode in proc.MODES:
                    memory = item["memory"]
                    verify(
                        memory["elements"] == proc.MEMORY
                        and memory["extra_zero"]
                        and len(memory["initial"]) == 64
                        and len(memory["end"]) == 64,
                        "B17 memory receipt",
                    )
            else:
                verify(status == "failed" and item["reason"], "unspecified process failure")
            cases[site, arm] = status
    return cases, tickets


def load_bundles(root, ident, data):
    sites = [proc.trace.REFERENCE] + [s for s in data.rows if s != proc.trace.REFERENCE]
    tables = {name: {} for name in proc.TABLES}
    bundles, seen, tickets, evidence = {}, {}, {}, {}
    for mode, seed in product(MODES, proc.SEEDS):
        folder = root / (proc.pair.BASE if mode == BASELINE else proc.BASE) / "process" / mode / str(seed)
        loader = proc.pair.sealed if mode == BASELINE else proc.sealed
        r, digest = loader(folder, mode, seed)
        verify(
            r["sites"] == sites and r["selection"] == data.evidence and r["runtime"] == ident,
            "matched training station source",
        )
        saved_checkpoint(root, r, mode, seed, ident, data)
        key = mode, seed
        bundles[key] = (folder, r)
        evidence[f"{mode}/{seed}"] = digest
        seen[key], tickets[key] = inspect_receipts(folder, r, mode, seed)
        current = b10.b5.read_tables(folder, r, {key: seen[key]})
        for name, rows in current.items():
            verify(not tables[name].keys() & rows.keys(), "duplicate process metric")
            tables[name].update(rows)
    return tables, sites, bundles, seen, tickets, evidence


def check_row(observed, stored):
    """Match every B10 table field, including undefined subsets, against an independent raw reduction."""
    verify(set(observed) == set(stored), "raw process metric fields")
    maximum = 0.0
    for name, actual in observed.items():
        expected = stored[name]
        if name in audit.IDENTIFIERS or name in audit.INT_FIELDS:
            verify(actual == expected, ("raw process identifier or integer", name, actual, expected))
        else:
            audit.close(actual, expected, ("raw process metric", name))
            if actual is not None:
                maximum = max(maximum, abs(actual - expected))
    return maximum


def check_memory(path, item):
    # The B10 packet loader has already authenticated the whole archive and
    # checked its clocks and terminal roots. Read only the new carried state.
    with np.load(path, allow_pickle=False) as packet:
        fields = {
            k: packet[k] for k in ("column.memory", "column.clock", "column.roots", "column.humrel", "column.qsurf")
        }
    result = proc.validate_terminal(fields, item["last_clock"])
    verify(
        result["elements"] == item["memory"]["elements"] and result["end"] == item["memory"]["end"],
        "B17 readback carried memory",
    )


def independent_readback(tables, sites, bundles, seen, tickets, data, sources):
    counts = {k: dict(rows=0, max_abs=0.0, memory=0) for k in bundles}
    processed = {name: set() for name in tables}
    for i, site in enumerate(sites, 1):
        current = {name: [] for name in proc.TABLES}
        proc.read.site_rows(site, data, bundles, current)
        for name, rows in current.items():
            for row in rows:
                key = audit.key(row, audit.TABLES[name])
                verify(key not in processed[name] and key in tables[name], ("raw process metric roster", name, key))
                maximum = check_row(row, tables[name][key])
                counts[key[:2]]["rows"] += 1
                counts[key[:2]]["max_abs"] = max(counts[key[:2]]["max_abs"], maximum)
                processed[name].add(key)
        for key, (folder, _) in bundles.items():
            if key[0] in proc.MODES:
                for arm in audit.ARMS:
                    if seen[key][site, arm] == "ok":
                        check_memory(folder / site / (arm + ".npz"), tickets[key][site]["arms"][arm])
                        counts[key]["memory"] += 1
        if i % 5 == 0 or i == len(sites):
            print("readback", i, site, flush=True)
    for name, keys in processed.items():
        verify(keys == set(tables[name]), ("missing independently read process metrics", name))
    # Independently reconstruct the common six-carbon A, original-base B,
    # perturbation D and their components from the authenticated daily records.
    b10.carbon_readback(tables, bundles, sources, sites)
    return counts


def comparisons(scores, sites, metrics):
    absolute, pairs = [], []
    for cohort in COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), proc.SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            valid = {m: b10.grouped_sites(scores, domain, (m,), seeds) for m in MODES}
            for metric in metrics:
                headers = dict(cohort=cohort, seed=seed, metric=metric, expected=len(domain))
                for mode, keep in valid.items():
                    absolute.append(
                        dict(
                            **headers,
                            mode=mode,
                            n=len(keep),
                            missing=",".join(s for s in domain if s not in keep),
                            mean=b10.average(b10.values(scores, mode, seeds, keep, metric)),
                        )
                    )
                for baseline, candidate in COMPARISONS:
                    keep = b10.grouped_sites(scores, domain, (baseline, candidate), seeds)
                    a, b = (b10.values(scores, m, seeds, keep, metric) for m in (baseline, candidate))
                    delta = [y - x for x, y in zip(a, b, strict=True)]
                    pairs.append(
                        dict(
                            **headers,
                            baseline=baseline,
                            candidate=candidate,
                            n=len(keep),
                            baseline_complete=len(valid[baseline]),
                            candidate_complete=len(valid[candidate]),
                            missing=",".join(s for s in domain if s not in keep),
                            baseline_mean=b10.average(a),
                            candidate_mean=b10.average(b),
                            delta=b10.average(delta),
                            **b10.counts(delta),
                        )
                    )
    return absolute, pairs


def gates(pairs, expected=58, minimum=30):
    selected = [
        dict(
            **row,
            passed=row["n"] == row["expected"] == expected
            and row["delta"] is not None
            and row["delta"] < 0
            and row["lower"] >= minimum,
        )
        for row in pairs
        if row["cohort"] == "all58" and row["seed"] in proc.SEEDS and row["metric"] in PRIMARY
    ]
    verify(
        len(selected) == len(COMPARISONS) * len(proc.SEEDS) * len(PRIMARY)
        and {(r["baseline"], r["candidate"], r["seed"], r["metric"]) for r in selected}
        == {(a, b, s, m) for (a, b), s, m in product(COMPARISONS, proc.SEEDS, PRIMARY)},
        "B17 primary gate completeness",
    )
    stable = {
        f"{b}_vs_{a}": all(r["passed"] for r in selected if (r["baseline"], r["candidate"]) == (a, b))
        for a, b in COMPARISONS
    }
    return selected, stable


def summarize(tables, sites, seen):
    levels, changes, scores = b10.process_fields(tables)
    metrics = tuple(next(iter(scores.values()))) if scores else (*PRIMARY, "A", "B", "D", "q_mae", "root_support_miss")
    verify(set(PRIMARY) <= set(metrics), "B17 primary metric names")
    absolute, pairs = comparisons(scores, sites, metrics)
    gate_rows, stable = gates(pairs)
    common = set(b10.grouped_sites(scores, sites, MODES, proc.SEEDS))
    matched = {(m, i, s) for m, i, s in product(MODES, proc.SEEDS, common)}
    complete = set(scores)
    attempts = []
    for (mode, seed), records in seen.items():
        for (site, arm), status in records.items():
            key = mode, seed, site, arm
            attempts.append(
                dict(
                    mode=mode,
                    seed=seed,
                    site=site,
                    arm=arm,
                    cohort=audit.cohort(site),
                    status=status,
                    reason=tables["failures"].get(key, {}).get("reason", ""),
                )
            )

    def arm_rows(records):
        return [
            dict(mode=m, seed=i, site=s, arm=a, cohort=audit.cohort(s), complete=(m, i, s) in complete, **fields)
            for (m, i, s, a), fields in records.items()
        ]

    outcome = dict(
        MEANS=absolute,
        PAIRS=pairs,
        GATES=gate_rows,
        ATTEMPTS=attempts,
        SITES=[
            dict(
                mode=m,
                seed=i,
                site=s,
                cohort=audit.cohort(s),
                complete=(m, i, s) in complete,
                **scores.get((m, i, s), {}),
            )
            for m, i, s in product(MODES, proc.SEEDS, sites)
        ],
        FAILURES=list(tables["failures"].values()),
        ARM_LEVELS=arm_rows(levels),
        ARM_RESPONSE=arm_rows(changes),
    )
    if common:
        outcome["LEVELS"] = audit.aggregate(b10.b5.by_arm(levels, matched))
        outcome["RESPONSE"] = audit.response_summary(b10.b5.by_arm(changes, matched))
    else:
        outcome["LEVELS"] = []
        outcome["RESPONSE"] = []
    return outcome, sorted(common), stable


def run(args):
    cpu, wall = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    proc.trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / proc.BASE / "process" / "report").resolve()
        and sha(proc.PLAN) == proc.PLAN_SHA
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered B17 summary output",
    )
    code = scripts(source_files())
    data = proc.trace.inputs(root, ident)
    data.cache_size = 1
    roster, sources = audit.source_roster(root, data.evidence)
    verify(list(data.rows) == roster, "B17 training source roster")
    tables, sites, bundles, seen, tickets, evidence = load_bundles(root, ident, data)
    readback = independent_readback(tables, sites, bundles, seen, tickets, data, sources)
    outcome, common, stable = summarize(tables, sites, seen)
    verify(len(outcome["ATTEMPTS"]) == len(MODES) * len(proc.SEEDS) * 58 * len(audit.ARMS), "B17 attempt denominator")
    outcome["READBACK"] = [dict(mode=m, seed=s, **v) for (m, s), v in readback.items()]
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in outcome.items():
        path = args.output / ("BRIDGE_LAG_PROCESS_" + name + ".tsv")
        files[name] = audit.save(path, rows) if rows else proc.read.save(path, rows)
    for _, record in bundles.values():
        proc.unchanged_checkpoint(root, record["checkpoint"])
    verify(
        scripts(source_files()) == code
        and sha(proc.PLAN) == proc.PLAN_SHA
        and process.cpu_affinity() == [args.cpu]
        and process.memory_info().peak_wset < 3 * 2**30
        and proc.trace.inputs(root, ident).evidence == data.evidence
        and all(sha(folder / "run.json") == evidence[f"{m}/{s}"] for (m, s), (folder, _) in bundles.items()),
        "B17 summary source or resource changed",
    )
    memory = process.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=code,
        protocol=proc.PLAN_SHA,
        baseline=BASELINE,
        selection=data.evidence,
        evidence=evidence,
        checkpoints={f"{m}/{s}": r["checkpoint"] for (m, s), (_, r) in bundles.items()},
        common_all_modes_both_seeds=common,
        stable=stable,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=audit.digest(args.output / "run.json")))
    print(stable, result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(cli)
