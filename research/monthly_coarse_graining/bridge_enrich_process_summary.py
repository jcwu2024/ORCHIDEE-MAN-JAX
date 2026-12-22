"""Compare B23 ordinary five-arm forecasts to matched B10 joint process evidence."""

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
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

from . import bridge_direction_process_summary as direction
from . import bridge_enrich_process as proc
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
PRIMARY = ("h_mae", "response_supply_error_abs", "A", "B", "D")


def source_files():
    return tuple(dict.fromkeys((*proc.source_files(), *direction.source_files(), "bridge_enrich_process_summary")))


def check_pairing(enrich, joint, ck, reference, proof, groups, ident, data, sites, control):
    verify(
        enrich["checkpoint"] == ck
        and enrich["joint_checkpoint"] == joint["checkpoint"] == reference
        and enrich["rotation"] == proof
        and enrich["groups"] == groups
        and enrich["control"] == joint["control"] == control
        and enrich["runtime"] == joint["runtime"] == ident
        and enrich["selection"] == joint["selection"] == data.evidence
        and enrich["sites"] == joint["sites"] == sites,
        "B23 same-seed ordinary B10 process pairing",
    )


def load_bundles(root, ident, data):
    from . import bridge_enrich_fit as fit

    sites = [proc.trace.REFERENCE] + [s for s in data.rows if s != proc.trace.REFERENCE]
    tables = {name: {} for name in proc.TABLES}
    bundles, seen, tickets, evidence, rotation, partitions = {}, {}, {}, {}, {}, {}
    for seed in proc.SEEDS:
        folder = root / proc.BASE / "process" / str(seed)
        original = root / proc.pair.BASE / "process" / "joint" / str(seed)
        enrich, digest = proc.sealed(folder, seed)
        joint, joint_digest = proc.pair.sealed(original, BASELINE, seed)
        meta = fit.verify_fit(root, fit.location(root, "fit", seed))
        core = {k: enrich["checkpoint"][k] for k in ("report", "step", "weights", "network")}
        ck, reference, proof, groups = proc.fit_evidence(root, meta, core, seed, ident, data)
        check_pairing(
            enrich, joint, ck, reference, proof, groups, ident, data, sites, proc.pair.b5.control_receipt(root, seed)
        )
        rotation[seed], partitions[seed] = proof, groups
        for mode, path, record, stamp in (
            (BASELINE, original, joint, joint_digest),
            (proc.MODE, folder, enrich, digest),
        ):
            key = mode, seed
            bundles[key], evidence[f"{mode}/{seed}"] = (path, record), stamp
            seen[key], tickets[key] = readback.inspect_receipts(path, record, mode, seed)
            current = b10.b5.read_tables(path, record, {key: seen[key]})
            for name, rows in current.items():
                verify(not (tables[name].keys() & rows.keys()), "B23 duplicate process metrics")
                tables[name].update(rows)
    verify(
        partitions[43] == partitions[71]
        and all(rotation[43][k] == rotation[71][k] for k in ("selection", "teacher", "verification", "rotated_sites")),
        "B23 equal frozen groups and high-CO2 admissions across seeds",
    )
    return tables, sites, bundles, seen, tickets, evidence, rotation, partitions[43]


def domains(sites, groups):
    return dict(
        all58=list(sites),
        long8=[s for s in sites if s in groups["long"]],
        other50=[s for s in sites if s not in groups["long"]],
        fit38=[s for s in sites if s in groups["fit"]],
        diagnostic20=[s for s in sites if s in groups["diagnostic"]],
        diagnostic12=[s for s in sites if s in groups["short"]],
    )


def comparisons(scores, sites, metrics, groups):
    means, pairs = [], []
    for cohort, domain in domains(sites, groups).items():
        for seeds in ((43,), (71,), proc.SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            valid = {m: b10.grouped_sites(scores, domain, (m,), seeds) for m in MODES}
            common = b10.grouped_sites(scores, domain, MODES, seeds)
            for metric in metrics:
                header = dict(cohort=cohort, seed=seed, metric=metric, expected=len(domain))
                for mode, keep in valid.items():
                    means.append(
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
    return means, pairs


def group_of(site, groups):
    return "fit38" if site in groups["fit"] else "long8" if site in groups["long"] else "diagnostic12"


def site_pairs(scores, metrics, common, pooled, groups, enriched):
    rows = []
    for seeds, keep in (((43,), common[43]), ((71,), common[71]), (proc.SEEDS, pooled)):
        seed = "both" if len(seeds) == 2 else seeds[0]
        for metric in metrics:
            a, b = (b10.values(scores, m, seeds, keep, metric) for m in MODES)
            rows.extend(
                dict(
                    seed=seed,
                    site=s,
                    cohort=audit.cohort(s),
                    co2_group=group_of(s, groups),
                    enriched=s in enriched,
                    metric=metric,
                    joint=x,
                    enrich=y,
                    delta=y - x,
                )
                for s, x, y in zip(keep, a, b, strict=True)
            )
    return rows


def summarize(tables, sites, seen, groups, enriched):
    levels, changes, scores = b10.process_fields(tables)
    metrics = tuple(next(iter(scores.values()))) if scores else (*PRIMARY, "q_mae", "root_support_miss")
    verify(set(PRIMARY) <= set(metrics), "B23 original primary supply and carbon metrics")
    means, pairs = comparisons(scores, sites, metrics, groups)
    common = {seed: b10.grouped_sites(scores, sites, MODES, (seed,)) for seed in proc.SEEDS}
    pooled = b10.grouped_sites(scores, sites, MODES, proc.SEEDS)
    matched = {(m, seed, site) for m, seed, site in product(MODES, proc.SEEDS, pooled)}
    complete = set(scores)

    def station(site):
        return dict(cohort=audit.cohort(site), co2_group=group_of(site, groups), enriched=site in enriched)

    def arm_rows(records):
        return [
            dict(mode=m, seed=i, site=s, arm=a, **station(s), complete=(m, i, s) in complete, **fields)
            for (m, i, s, a), fields in records.items()
        ]

    attempts = [
        dict(
            mode=m,
            seed=i,
            site=s,
            arm=a,
            **station(s),
            status=status,
            reason=tables["failures"].get((m, i, s, a), {}).get("reason", ""),
        )
        for (m, i), records in seen.items()
        for (s, a), status in records.items()
    ]
    outcome = dict(
        MEANS=means,
        PAIRS=pairs,
        SITE_PAIRS=site_pairs(scores, metrics, common, pooled, groups, enriched),
        ATTEMPTS=attempts,
        FAILURES=list(tables["failures"].values()),
        SITES=[
            dict(
                mode=m,
                seed=i,
                site=s,
                **station(s),
                complete=(m, i, s) in complete,
                paired_seed=s in common[i],
                paired_both=s in pooled,
                **scores.get((m, i, s), {}),
            )
            for m, i, s in product(MODES, proc.SEEDS, sites)
        ],
        ARM_LEVELS=arm_rows(levels),
        ARM_RESPONSE=arm_rows(changes),
        LEVELS=audit.aggregate(b10.b5.by_arm(levels, matched)) if pooled else [],
        RESPONSE=audit.response_summary(b10.b5.by_arm(changes, matched)) if pooled else [],
    )
    return outcome, {str(i): v for i, v in common.items()}, pooled


def run(args):
    cpu, wall = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    proc.trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / proc.BASE / "process" / "report").resolve()
        and not args.output.exists()
        and sha(proc.PLAN) == proc.PLAN_SHA
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered B23 process summary",
    )
    code = scripts(source_files())
    data = proc.trace.inputs(root, ident)
    data.cache_size = 1
    roster, sources = audit.source_roster(root, data.evidence)
    verify(list(data.rows) == roster, "B23 original ordinary six-year roster")
    tables, sites, bundles, seen, tickets, evidence, rotation, groups = load_bundles(root, ident, data)
    checked = direction.independent_readback(tables, sites, bundles, seen, tickets, data, sources)
    outcome, common, pooled = summarize(tables, sites, seen, groups, rotation[43]["rotated_sites"])
    verify(
        len(outcome["ATTEMPTS"]) == len(MODES) * len(proc.SEEDS) * 58 * len(audit.ARMS),
        "B23 complete ordinary attempt denominator",
    )
    outcome["READBACK"] = [dict(mode=m, seed=i, **row) for (m, i), row in checked.items()]
    outcome["COST"] = [
        dict(mode=m, seed=i, **{k: r.get(k) for k in ("cpu", "cpu_s", "wall_s", "peak_mib", "peak_private_mib", "git")})
        for (m, i), (_, r) in bundles.items()
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in outcome.items():
        path = args.output / ("BRIDGE_ENRICH_PROCESS_" + name + ".tsv")
        files[name] = audit.save(path, rows) if rows else proc.read.save(path, rows)
    for seed in proc.SEEDS:
        proc.unchanged(root, bundles[proc.MODE, seed][1])
    verify(
        scripts(source_files()) == code
        and sha(proc.PLAN) == proc.PLAN_SHA
        and process.cpu_affinity() == [args.cpu]
        and process.memory_info().peak_wset < 3 * 2**30
        and proc.trace.inputs(root, ident).evidence == data.evidence
        and all(sha(folder / "run.json") == evidence[f"{m}/{i}"] for (m, i), (folder, _) in bundles.items()),
        "B23 unchanged process report sources or resources",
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
        groups=groups,
        checkpoints={f"{m}/{i}": r["checkpoint"] for (m, i), (_, r) in bundles.items()},
        common_seed=common,
        common_all_modes_both_seeds=pooled,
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
    run(args)
