"""Read back ordinary B18 five-arm process scores against matched B10 joint forecasts."""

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

from . import bridge_direction_process as proc
from . import bridge_lag_process_summary as readback
from . import bridge_pair_process_summary as b10
from . import bridge_report as audit
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASELINE = "joint"
MODES = (BASELINE, proc.MODE)
PRIMARY = ("h_mae", "response_supply_error_abs")


def source_files():
    return tuple(
        dict.fromkeys(
            (
                *proc.source_files(),
                *b10.SOURCES,
                "bridge_lag_process",
                "bridge_lag_process_summary",
                "bridge_direction_process_summary",
            )
        )
    )


def check_pairing(rotate, joint, ck, ref, proof, ident, data, sites, control):
    verify(
        rotate["checkpoint"] == ck
        and rotate["joint_checkpoint"] == joint["checkpoint"] == ref
        and rotate["rotation"] == proof
        and rotate["control"] == joint["control"] == control
        and rotate["runtime"] == joint["runtime"] == ident
        and rotate["selection"] == joint["selection"] == data.evidence
        and rotate["sites"] == joint["sites"] == sites,
        "B18 same-seed ordinary B10 forecast pairing",
    )


def load_bundles(root, ident, data):
    from . import bridge_direction_fit as fit

    sites = [proc.trace.REFERENCE] + [s for s in data.rows if s != proc.trace.REFERENCE]
    tables = {name: {} for name in proc.TABLES}
    bundles, seen, tickets, evidence, rotation = {}, {}, {}, {}, {}
    for seed in proc.SEEDS:
        folder = root / proc.BASE / "process" / str(seed)
        standard = root / proc.pair.BASE / "process" / "joint" / str(seed)
        rotate, digest = proc.sealed(folder, seed)
        joint, joint_digest = proc.pair.sealed(standard, BASELINE, seed)
        meta = fit.verify_fit(root, root / proc.BASE / "fit" / str(seed))
        core = {k: rotate["checkpoint"][k] for k in ("report", "step", "weights", "network")}
        ck, ref, proof = proc.fit_evidence(root, meta, core, seed, ident, data)
        check_pairing(rotate, joint, ck, ref, proof, ident, data, sites, proc.pair.b5.control_receipt(root, seed))
        rotation[seed] = proof
        for mode, path, record, key_digest in (
            (BASELINE, standard, joint, joint_digest),
            (proc.MODE, folder, rotate, digest),
        ):
            key = mode, seed
            bundles[key] = (path, record)
            evidence[f"{mode}/{seed}"] = key_digest
            seen[key], tickets[key] = readback.inspect_receipts(path, record, mode, seed)
            current = b10.b5.read_tables(path, record, {key: seen[key]})
            for name, rows in current.items():
                verify(not tables[name].keys() & rows.keys(), "duplicate ordinary process metric")
                tables[name].update(rows)
    verify(
        all(rotation[43][k] == rotation[71][k] for k in ("selection", "teacher", "rotated_sites")),
        "B18 two seeds share the actual frozen rotation roster",
    )
    return tables, sites, bundles, seen, tickets, evidence, rotation


def check_m48_memory(path):
    with np.load(path, allow_pickle=False) as packet:
        value = packet["column.memory"]
    verify(
        value.shape == (48,) and value.dtype == np.float64 and np.isfinite(value).all(), "ordinary M48 carried memory"
    )


def independent_readback(tables, sites, bundles, seen, tickets, data, sources):
    # Reuse B17's generic B10 table and carbon raw readback. Neither ordinary
    # M48 mode has B17's extra history, so independently check its 48 values.
    result = readback.independent_readback(tables, sites, bundles, seen, tickets, data, sources)
    for key, (folder, _) in bundles.items():
        for (site, arm), status in seen[key].items():
            if status == "ok":
                check_m48_memory(folder / site / (arm + ".npz"))
                result[key]["memory"] += 1
    return result


def comparisons(scores, sites, metrics):
    absolute, pairs = [], []
    for cohort in b10.COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), proc.SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            valid = {m: b10.grouped_sites(scores, domain, (m,), seeds) for m in MODES}
            common = b10.grouped_sites(scores, domain, MODES, seeds)
            for metric in metrics:
                header = dict(cohort=cohort, seed=seed, metric=metric, expected=len(domain))
                for mode, keep in valid.items():
                    absolute.append(
                        dict(
                            **header,
                            mode=mode,
                            n=len(keep),
                            missing=",".join(s for s in domain if s not in keep),
                            mean=b10.average(b10.values(scores, mode, seeds, keep, metric)),
                        )
                    )
                a, b = (b10.values(scores, m, seeds, common, metric) for m in MODES)
                delta = [y - x for x, y in zip(a, b, strict=True)]
                pairs.append(
                    dict(
                        **header,
                        baseline=BASELINE,
                        candidate=proc.MODE,
                        n=len(common),
                        baseline_complete=len(valid[BASELINE]),
                        candidate_complete=len(valid[proc.MODE]),
                        missing=",".join(s for s in domain if s not in common),
                        baseline_mean=b10.average(a),
                        candidate_mean=b10.average(b),
                        delta=b10.average(delta),
                        **b10.counts(delta),
                    )
                )
    return absolute, pairs


def site_pairs(scores, metrics, common, all_common, rotated):
    rows = []
    for seeds, keep in (((43,), common[43]), ((71,), common[71]), (proc.SEEDS, all_common)):
        seed = "both" if len(seeds) == 2 else seeds[0]
        keep = sorted(keep)
        for metric in metrics:
            a, b = (b10.values(scores, m, seeds, keep, metric) for m in MODES)
            rows.extend(
                dict(
                    seed=seed,
                    site=site,
                    cohort=audit.cohort(site),
                    rotated=site in rotated,
                    metric=metric,
                    joint=x,
                    rotate=y,
                    delta=y - x,
                )
                for site, x, y in zip(keep, a, b, strict=True)
            )
    return rows


def summarize(tables, sites, seen, rotated):
    levels, changes, scores = b10.process_fields(tables)
    metrics = tuple(next(iter(scores.values()))) if scores else (*PRIMARY, "A", "B", "D", "q_mae", "root_support_miss")
    verify(set(PRIMARY) <= set(metrics), "B18 ordinary supply metric names")
    means, pairs = comparisons(scores, sites, metrics)
    common = {seed: set(b10.grouped_sites(scores, sites, MODES, (seed,))) for seed in proc.SEEDS}
    all_common = set.intersection(*common.values())
    matched = {(m, seed, site) for m, seed, site in product(MODES, proc.SEEDS, all_common)}
    complete = set(scores)
    rotated = set(rotated)
    attempts = [
        dict(
            mode=m,
            seed=seed,
            site=site,
            arm=arm,
            cohort=audit.cohort(site),
            rotated=site in rotated,
            status=status,
            reason=tables["failures"].get((m, seed, site, arm), {}).get("reason", ""),
        )
        for (m, seed), records in seen.items()
        for (site, arm), status in records.items()
    ]

    def arm_rows(records):
        return [
            dict(
                mode=m,
                seed=seed,
                site=site,
                arm=arm,
                cohort=audit.cohort(site),
                rotated=site in rotated,
                complete=(m, seed, site) in complete,
                **fields,
            )
            for (m, seed, site, arm), fields in records.items()
        ]

    outcome = dict(
        MEANS=means,
        PAIRS=pairs,
        SITE_PAIRS=site_pairs(scores, metrics, common, all_common, rotated),
        ATTEMPTS=attempts,
        FAILURES=list(tables["failures"].values()),
        SITES=[
            dict(
                mode=m,
                seed=seed,
                site=site,
                cohort=audit.cohort(site),
                rotated=site in rotated,
                complete=(m, seed, site) in complete,
                paired_seed=site in common[seed],
                paired_both=site in all_common,
                **scores.get((m, seed, site), {}),
            )
            for m, seed, site in product(MODES, proc.SEEDS, sites)
        ],
        ARM_LEVELS=arm_rows(levels),
        ARM_RESPONSE=arm_rows(changes),
    )
    outcome["LEVELS"] = audit.aggregate(b10.b5.by_arm(levels, matched)) if all_common else []
    outcome["RESPONSE"] = audit.response_summary(b10.b5.by_arm(changes, matched)) if all_common else []
    return outcome, {str(seed): sorted(v) for seed, v in common.items()}, sorted(all_common)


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
        "registered B18 process summary",
    )
    code = scripts(source_files())
    data = proc.trace.inputs(root, ident)
    data.cache_size = 1
    roster, sources = audit.source_roster(root, data.evidence)
    verify(list(data.rows) == roster, "B18 original six-year source roster")
    tables, sites, bundles, seen, tickets, evidence, rotation = load_bundles(root, ident, data)
    checked = independent_readback(tables, sites, bundles, seen, tickets, data, sources)
    outcome, common, all_common = summarize(tables, sites, seen, rotation[43]["rotated_sites"])
    verify(
        len(outcome["ATTEMPTS"]) == len(MODES) * len(proc.SEEDS) * 58 * len(audit.ARMS),
        "B18 ordinary attempt denominator",
    )
    outcome["READBACK"] = [dict(mode=m, seed=seed, **row) for (m, seed), row in checked.items()]
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in outcome.items():
        path = args.output / ("BRIDGE_DIRECTION_PROCESS_" + name + ".tsv")
        files[name] = audit.save(path, rows) if rows else proc.read.save(path, rows)
    for seed in proc.SEEDS:
        proc.unchanged(root, bundles[proc.MODE, seed][1])
    verify(
        scripts(source_files()) == code
        and sha(proc.PLAN) == proc.PLAN_SHA
        and process.cpu_affinity() == [args.cpu]
        and process.memory_info().peak_wset < 3 * 2**30
        and proc.trace.inputs(root, ident).evidence == data.evidence
        and all(sha(folder / "run.json") == evidence[f"{m}/{seed}"] for (m, seed), (folder, _) in bundles.items()),
        "B18 process report source or resources changed",
    )
    memory = process.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=code,
        protocol=proc.PLAN_SHA,
        selection=data.evidence,
        evidence=evidence,
        rotation={str(k): v for k, v in rotation.items()},
        checkpoints={f"{m}/{seed}": r["checkpoint"] for (m, seed), (_, r) in bundles.items()},
        common_seed=common,
        common_all_modes_both_seeds=all_common,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=audit.digest(args.output / "run.json")))
    print(common, result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(cli)
