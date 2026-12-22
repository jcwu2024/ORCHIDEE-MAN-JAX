"""B20 independently read ordinary process archives, paired supply scores and rainfall memories."""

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

from . import bridge_lag_process_summary as readback
from . import bridge_pair_process_summary as b10
from . import bridge_rain_process as proc
from . import bridge_report as audit
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASELINE = "joint"
MODES = (BASELINE, *proc.MODES)
COMPARISONS = (("weather", "living"), ("today", "weather"), ("today", "living"), *((BASELINE, m) for m in proc.MODES))
PRIMARY = ("h_mae", "response_supply_error_abs")
ZERO = "response_supply_physical_abs"


def source_files():
    return tuple(
        dict.fromkeys((*proc.source_files(), *b10.SOURCES, "bridge_lag_process_summary", "bridge_rain_process_summary"))
    )


def saved_checkpoint(root, r, mode, seed, ident, data):
    ck = r["checkpoint"]
    expected = root / (proc.pair.BASE if mode == BASELINE else proc.BASE) / "fit" / mode / str(seed)
    verify(root / ck["folder"] == expected, "B20/B10 fit directory")
    training = audit.read_json(expected / "run.json", ck["report"])
    core = {k: ck[k] for k in ("report", "step", "weights", "network")}
    if mode == BASELINE:
        from . import bridge_rain_fit as fit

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
        verify(ck == proc.checkpoint(root, training, core, mode, seed, ident, data), "B20 readback checkpoint")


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
            "matched B20 training station source",
        )
        saved_checkpoint(root, r, mode, seed, ident, data)
        key = mode, seed
        bundles[key] = (folder, r)
        evidence[f"{mode}/{seed}"] = digest
        seen[key], tickets[key] = readback.inspect_receipts(folder, r, mode, seed)
        current = b10.b5.read_tables(folder, r, {key: seen[key]})
        for name, rows in current.items():
            verify(not tables[name].keys() & rows.keys(), "duplicate process metric")
            tables[name].update(rows)
    return tables, sites, bundles, seen, tickets, evidence


def load_memory(path, item, mode):
    # The full packet was authenticated and its B10 fields were independently
    # scored before this read. Only read the terminal state fields here.
    with np.load(path, allow_pickle=False) as packet:
        fields = {
            k: packet[k] for k in ("column.memory", "column.clock", "column.roots", "column.humrel", "column.qsurf")
        }
    checked = proc.validate_terminal(fields, item["last_clock"], mode)
    receipt = item["memory"]
    verify(
        receipt["extra_zero"]
        and len(receipt["initial"]) == 64
        and all(receipt[k] == checked[k] for k in ("elements", "end", "rain_sha", "rain_elements")),
        "B20 readback carried memory",
    )
    return fields["column.memory"][-proc.RAIN :]


def memory_rows(mode, seed, site, tails):
    """Retain the arm and station distribution; living differences have no forced minimum."""
    arm_rows = []
    base = tails.get("base")
    first = next(iter(tails.values())) if tails else None
    for arm, tail in tails.items():
        verify(
            tail.shape == (proc.RAIN,) and tail.dtype == np.float64 and np.isfinite(tail).all() and (tail >= 0).all(),
            "B20 rainfall tail",
        )
        if mode == "today":
            np.testing.assert_array_equal(tail, 0.0)
        proc.weather_consistency(mode, tail, first)
        diff = np.abs(tail - base) if base is not None and arm != "base" else None
        arm_rows.append(
            dict(
                mode=mode,
                seed=seed,
                site=site,
                arm=arm,
                cohort=audit.cohort(site),
                rain_min=float(tail.min()),
                rain_max=float(tail.max()),
                rain_mean=float(tail.mean()),
                rain_sum=float(tail.sum()),
                rain_nonzero=int(np.count_nonzero(tail)),
                abs_base_diff_max=float(diff.max()) if diff is not None else None,
                abs_base_diff_mean=float(diff.mean()) if diff is not None else None,
                different_components=int(np.count_nonzero(diff)) if diff is not None else None,
            )
        )
    spread = np.ptp(np.stack(list(tails.values())), axis=0) if len(tails) >= 2 else None
    defined = [r for r in arm_rows if r["different_components"] is not None]
    site_row = dict(
        mode=mode,
        seed=seed,
        site=site,
        cohort=audit.cohort(site),
        planned=len(audit.ARMS),
        successful=len(tails),
        complete=set(tails) == set(audit.ARMS),
        base_available=base is not None,
        spread_max=float(spread.max()) if spread is not None else None,
        spread_mean=float(spread.mean()) if spread is not None else None,
        varying_components=int(np.count_nonzero(spread)) if spread is not None else None,
        varying_arms=sum(row["different_components"] > 0 for row in defined) if defined else None,
        compared_arms=len(defined),
        any_difference=bool(np.any(spread > 0)) if spread is not None else None,
    )
    return arm_rows, site_row


def distribution(site_rows, sites):
    """Summarize terminal arm spread among complete stations with explicit denominators."""
    rows = []
    for mode, seed, cohort in product(proc.MODES, proc.SEEDS, b10.COHORTS):
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        chosen = [r for r in site_rows if (r["mode"], r["seed"]) == (mode, seed) and r["site"] in domain]
        verify(len(chosen) == len(domain), "B20 memory distribution denominator")
        complete = [r for r in chosen if r["complete"]]
        spread = np.array([r["spread_max"] for r in complete])
        rows.append(
            dict(
                mode=mode,
                seed=seed,
                cohort=cohort,
                planned=len(domain),
                complete=len(complete),
                nonzero=sum(r["any_difference"] for r in complete),
                zero=sum(not r["any_difference"] for r in complete),
                spread_min=float(spread.min()) if spread.size else None,
                spread_mean=float(spread.mean()) if spread.size else None,
                spread_q25=float(np.quantile(spread, 0.25)) if spread.size else None,
                spread_median=float(np.median(spread)) if spread.size else None,
                spread_q75=float(np.quantile(spread, 0.75)) if spread.size else None,
                spread_p90=float(np.quantile(spread, 0.9)) if spread.size else None,
                spread_max=float(spread.max()) if spread.size else None,
                mean_varying_components=b10.average([r["varying_components"] for r in complete]),
                mean_varying_arms=b10.average([r["varying_arms"] for r in complete]),
            )
        )
    return rows


def independent_readback(tables, sites, bundles, seen, tickets, data, sources):
    counts = readback.independent_readback(tables, sites, bundles, seen, tickets, data, sources)
    arm_rows, site_rows = [], []
    for key, (folder, _) in bundles.items():
        mode, seed = key
        if mode not in proc.MODES:
            continue
        for site in sites:
            tails = {}
            for arm in audit.ARMS:
                if seen[key][site, arm] == "ok":
                    item = tickets[key][site]["arms"][arm]
                    if site == proc.trace.REFERENCE:
                        verify(item["control"]["standard"] == "signed", "B20 same candidate standard control")
                    tails[arm] = load_memory(folder / site / (arm + ".npz"), item, mode)
                    counts[key]["memory"] += 1
            arms, station = memory_rows(mode, seed, site, tails)
            arm_rows.extend(arms)
            site_rows.append(station)
    return counts, arm_rows, site_rows


def comparisons(scores, sites, metrics):
    absolute, pairs, site_pairs = [], [], []
    for cohort in b10.COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), proc.SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            valid = {m: b10.grouped_sites(scores, domain, (m,), seeds) for m in MODES}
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
                for baseline, candidate in COMPARISONS:
                    keep = b10.grouped_sites(scores, domain, (baseline, candidate), seeds)
                    a, b = (b10.values(scores, m, seeds, keep, metric) for m in (baseline, candidate))
                    delta = [y - x for x, y in zip(a, b, strict=True)]
                    pairs.append(
                        dict(
                            **header,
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
                    if cohort == "all58" and metric in PRIMARY:
                        site_pairs.extend(
                            dict(
                                seed=seed,
                                site=site,
                                cohort=audit.cohort(site),
                                metric=metric,
                                baseline=baseline,
                                candidate=candidate,
                                baseline_value=x,
                                candidate_value=y,
                                delta=y - x,
                            )
                            for site, x, y in zip(keep, a, b, strict=True)
                        )
    return absolute, pairs, site_pairs


def zero_comparisons(scores, sites):
    """For h, a zero predicted contrast has the observed contrast amplitude as MAE."""
    physical = {}
    for (_, _, site), score in scores.items():
        value = score[ZERO]
        verify(np.isfinite(value) and value >= 0, "B20 physical zero response")
        if site in physical:
            audit.close(value, physical[site], ("B20 model-independent physical zero response", site))
        else:
            physical[site] = value
    rows, site_rows = [], []
    for cohort in b10.COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), proc.SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            for mode in MODES:
                keep = b10.grouped_sites(scores, domain, (mode,), seeds)
                candidate = b10.values(scores, mode, seeds, keep, "response_supply_error_abs")
                baseline = [physical[s] for s in keep]
                delta = [x - y for x, y in zip(candidate, baseline, strict=True)]
                rows.append(
                    dict(
                        cohort=cohort,
                        seed=seed,
                        mode=mode,
                        expected=len(domain),
                        n=len(keep),
                        missing=",".join(s for s in domain if s not in keep),
                        candidate_mean=b10.average(candidate),
                        zero_mean=b10.average(baseline),
                        delta=b10.average(delta),
                        **b10.counts(delta),
                    )
                )
                if cohort == "all58":
                    site_rows.extend(
                        dict(seed=seed, mode=mode, site=s, cohort=audit.cohort(s), candidate=x, zero=y, delta=x - y)
                        for s, x, y in zip(keep, candidate, baseline, strict=True)
                    )
    return rows, site_rows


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
        "B20 primary gate completeness",
    )
    stable = {
        f"{b}_vs_{a}": all(r["passed"] for r in selected if (r["baseline"], r["candidate"]) == (a, b))
        for a, b in COMPARISONS
    }
    return selected, stable


def summarize(tables, sites, seen):
    levels, changes, scores = b10.process_fields(tables)
    metrics = (
        tuple(next(iter(scores.values()))) if scores else (*PRIMARY, ZERO, "A", "B", "D", "q_mae", "root_support_miss")
    )
    verify({*PRIMARY, ZERO} <= set(metrics), "B20 primary and physical response metrics")
    absolute, pairs, site_pairs = comparisons(scores, sites, metrics)
    gate_rows, stable = gates(pairs)
    zero, zero_sites = zero_comparisons(scores, sites)
    common = set(b10.grouped_sites(scores, sites, MODES, proc.SEEDS))
    matched = {(m, i, s) for m, i, s in product(MODES, proc.SEEDS, common)}
    complete = set(scores)
    attempts = [
        dict(
            mode=m,
            seed=i,
            site=s,
            arm=a,
            cohort=audit.cohort(s),
            status=status,
            reason=tables["failures"].get((m, i, s, a), {}).get("reason", ""),
        )
        for (m, i), records in seen.items()
        for (s, a), status in records.items()
    ]

    def arm_rows(records):
        return [
            dict(mode=m, seed=i, site=s, arm=a, cohort=audit.cohort(s), complete=(m, i, s) in complete, **fields)
            for (m, i, s, a), fields in records.items()
        ]

    outcome = dict(
        MEANS=absolute,
        PAIRS=pairs,
        SITE_PAIRS=site_pairs,
        GATES=gate_rows,
        ZERO_RESPONSE=zero,
        ZERO_SITES=zero_sites,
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
    outcome["LEVELS"] = audit.aggregate(b10.b5.by_arm(levels, matched)) if common else []
    outcome["RESPONSE"] = audit.response_summary(b10.b5.by_arm(changes, matched)) if common else []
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
        "registered B20 summary output",
    )
    code = scripts(source_files())
    data = proc.trace.inputs(root, ident)
    data.cache_size = 1
    roster, sources = audit.source_roster(root, data.evidence)
    verify(list(data.rows) == roster, "B20 original source roster")
    tables, sites, bundles, seen, tickets, evidence = load_bundles(root, ident, data)
    checked, memory_arms, memory_sites = independent_readback(tables, sites, bundles, seen, tickets, data, sources)
    outcome, common, stable = summarize(tables, sites, seen)
    verify(len(outcome["ATTEMPTS"]) == len(MODES) * len(proc.SEEDS) * 58 * len(audit.ARMS), "B20 attempt denominator")
    outcome.update(
        READBACK=[dict(mode=m, seed=s, **row) for (m, s), row in checked.items()],
        RAIN_ARMS=memory_arms,
        RAIN_SITES=memory_sites,
        RAIN_SUMMARY=distribution(memory_sites, sites),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in outcome.items():
        path = args.output / ("BRIDGE_RAIN_PROCESS_" + name + ".tsv")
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
        "B20 summary source or resources changed",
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
