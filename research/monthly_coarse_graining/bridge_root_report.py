"""B21 independent readback of the four daily root-entry interventions on frozen B10 joint."""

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

from . import bridge_lag_process_summary as old_readback
from . import bridge_pair_process as parent
from . import bridge_pair_process_summary as b10
from . import bridge_report as audit
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = parent.BASE.parent / "root"
MODES = ("free", "network", "uptake", "both")
SEEDS = (43, 71)
BASELINE = "free"
CANDIDATES = ("both", "network", "uptake")
PRIMARY = ("h_mae", "response_supply_error_abs", "A", "B", "D")
ZERO = "response_supply_physical_abs"
CARBON = tuple(f"{score}_{var}" for score in ("A", "B", "D") for var in b10.shared_score.OBS)
EXTRA = (
    "h_bias",
    "q_mae",
    "q_bias",
    "humrel_mae",
    "humrel_bias",
    "qsurf_mae",
    "qsurf_bias",
    "root_support_miss",
    "root_support_missing",
    "root_support_extra",
    "root_tv",
    "light_switch_rate",
    "response_supply_predicted_abs",
    ZERO,
    "response_qsurf_error_abs",
    "response_qsurf_physical_abs",
    *CARBON,
)
CONTRIBUTIONS = (
    *PRIMARY,
    "q_mae",
    "response_qsurf_error_abs",
    "root_support_miss",
    "root_support_missing",
    "root_support_extra",
    "root_tv",
    *CARBON,
)


def source_files():
    from . import bridge_root_probe as probe

    return tuple(dict.fromkeys((*probe.SOURCES, *b10.SOURCES, "bridge_lag_process_summary", "bridge_root_report")))


def check_pairing(record, old, old_digest, ident, data, sites, seed):
    verify(
        record["seed"] == old["seed"] == seed
        and record["parent"] == old_digest
        and record["checkpoint"] == old["checkpoint"]
        and record["runtime"] == old["runtime"] == ident
        and record["sites"] == old["sites"] == sites
        and record["selection"] == old["selection"] == data.evidence
        and tuple(record["receipts"]) == MODES,
        "B21 same B10 joint checkpoint, inputs and station roster",
    )
    for mode in MODES:
        verify(list(record["receipts"][mode]) == sites, "B21 complete mode receipt roster")


def inspect_probe(folder, record, mode, seed):
    """Authenticate each receipt and require the intervention controls on every successful arm."""
    seen, tickets = {}, {}
    for site in record["sites"]:
        ticket = audit.read_json(folder / site / "site.json", record["receipts"][site])
        verify(
            ticket["site"] == site and ticket["mode"] == mode and tuple(ticket["arms"]) == audit.ARMS,
            "B21 site and arm roster",
        )
        tickets[site] = ticket
        for arm, item in ticket["arms"].items():
            status = item["status"]
            if status == "ok":
                control = item["control"]
                verify(
                    control["pass_all"]
                    and 0 <= control["max_abs"] <= 1e-8
                    and control["mismatch"] == 0
                    and control["full"] == (mode == "free")
                    and control["checked"] > 0
                    and item["uses"]["year_openings"] == 6
                    and (mode not in ("free", "both") or item["uses"]["different_days"] == 0)
                    and item["last_clock"] == 140160
                    and max(item["closure"].values()) < 1e-8,
                    ("B21 archived arm control", mode, seed, site, arm),
                )
            else:
                verify(status == "failed" and item["reason"], "B21 specified failed attempt")
            seen[site, arm] = status
    return seen, tickets


def load_bundles(root, ident, data):
    from . import bridge_root_probe as probe

    verify(probe.BASE == BASE and probe.MODES == MODES and probe.SEEDS == SEEDS, "B21 protocol and groups")
    sites = [parent.trace.REFERENCE] + [s for s in data.rows if s != parent.trace.REFERENCE]
    bundles, seen, tickets, old_tables, older, evidence, jobs, pilot_attempts = {}, {}, {}, {}, {}, {}, {}, []
    for seed in SEEDS:
        folder = root / BASE / "probe" / str(seed)
        record, digest = probe.sealed(folder, seed)
        original = root / parent.BASE / "process" / "joint" / str(seed)
        old, old_digest = parent.sealed(original, "joint", seed)
        check_pairing(record, old, old_digest, ident, data, sites, seed)
        verify(record["source"] == scripts(probe.SOURCES), "B21 probe sources")
        pilot_folder = root / BASE / "pilot" / str(seed)
        pilot, pilot_digest = probe.sealed(pilot_folder, seed, "pilot")
        verify(
            record["pilot"] == pilot_digest
            and pilot["sites"] == [parent.trace.REFERENCE]
            and all(pilot[k] == record[k] for k in ("runtime", "checkpoint", "selection", "parent")),
            "B21 pilot provenance",
        )
        old_seen, old_tickets = old_readback.inspect_receipts(original, old, "joint", seed)
        older[seed] = old_seen, old_tickets
        old_tables[seed] = b10.b5.read_tables(original, old, {("joint", seed): old_seen})
        evidence[str(seed)] = dict(probe=digest, pilot=pilot_digest, joint=old_digest, checkpoint=record["checkpoint"])
        jobs[seed] = (folder, record, original, old, pilot_folder, pilot)
        for mode in MODES:
            sub = dict(record, mode=mode, receipts=record["receipts"][mode])
            key = mode, seed
            bundles[key] = folder / mode, sub
            seen[key], tickets[key] = inspect_probe(folder / mode, sub, mode, seed)
            pilot_sub = dict(pilot, mode=mode, receipts=pilot["receipts"][mode])
            _, pilot_tickets = inspect_probe(pilot_folder / mode, pilot_sub, mode, seed)
            for arm, item in pilot_tickets[parent.trace.REFERENCE]["arms"].items():
                pilot_attempts.append(attempt_row(mode, seed, parent.trace.REFERENCE, arm, item))
    return sites, bundles, seen, tickets, old_tables, older, evidence, jobs, pilot_attempts


def compare_metric_row(free, joint):
    """The B10 numerical comparison is reused, with discrepancies retained for diagnosis."""
    verify(set(free) == set(joint), "B21 free/B10 metric schema")
    differences, maximum, count = [], 0.0, 0
    for name, actual in free.items():
        expected = joint[name]
        if name == "reason":
            continue  # Failed attempts have an independent status/reason table.
        if name in audit.IDENTIFIERS:
            verify(actual == ("free" if name == "mode" else expected), ("B21 free/B10 identity", name))
            continue
        count += 1
        if actual is not None and expected is not None:
            maximum = max(maximum, abs(actual - expected))
        try:
            if name in audit.INT_FIELDS:
                verify(actual == expected, ("B21 free/B10 count", name))
            else:
                audit.close(actual, expected, ("B21 free/B10 score", name))
        except ValueError:
            differences.append(dict(field=name, actual=actual, original=expected))
    return count, maximum, differences


def compare_free(site, seed, current, older, seen, old_tickets, tickets):
    checks, discrepancies, status = [], [], []
    for arm in audit.ARMS:
        new = tickets["free", seed][site]["arms"][arm]
        old = old_tickets[site]["arms"][arm]
        status.append(
            dict(
                seed=seed,
                site=site,
                arm=arm,
                free_status=seen["free", seed][site, arm],
                joint_status=old["status"],
                free_reason=new.get("reason", ""),
                joint_reason=old.get("reason", ""),
                same=new["status"] == old["status"],
            )
        )
    for name in parent.TABLES:
        a = {("joint", *key[1:]): value for key, value in current[name].items() if key[:3] == ("free", seed, site)}
        b = {key: value for key, value in older[name].items() if key[:3] == ("joint", seed, site)}
        keys = a.keys() & b.keys()
        count, maximum, mismatches = 0, 0.0, 0
        for key in sorted(keys):
            n, peak, differences = compare_metric_row(a[key], b[key])
            count += n
            maximum = max(maximum, peak)
            mismatches += len(differences)
            discrepancies.extend(
                dict(seed=seed, site=site, table=name, key="/".join(str(v) for v in key[3:]), **row)
                for row in differences
            )
        checks.append(
            dict(
                seed=seed,
                site=site,
                table=name,
                free=len(a),
                joint=len(b),
                common=len(keys),
                free_only=len(a.keys() - b.keys()),
                joint_only=len(b.keys() - a.keys()),
                fields=count,
                max_abs=maximum,
                mismatches=mismatches,
                consistent=set(a) == set(b) and mismatches == 0,
            )
        )
    return checks, discrepancies, status


def independent_readback(sites, data, sources, bundles, seen, tickets, old_tables, older):
    """Recompute the B10 metrics one site at a time, then retain only the diagnostic rows."""
    levels, changes, scores, failures = {}, {}, {}, []
    free_checks, differences, free_status = [], [], []
    for i, site in enumerate(sites, 1):
        rows = {name: [] for name in parent.TABLES}
        parent.read.site_rows(site, data, bundles, rows)
        tables = {name: audit.index(rows[name], audit.TABLES[name]) for name in parent.TABLES}
        audit.table_invariants(
            tables, {(*key, site, arm): attempts[site, arm] for key, attempts in seen.items() for arm in audit.ARMS}
        )
        # Compare original B10 aggregate tables before adding the extra base and
        # component carbon metrics that were not in the B10 raw scores table.
        for seed in SEEDS:
            checked, delta, statuses = compare_free(site, seed, tables, old_tables[seed], seen, older[seed][1], tickets)
            free_checks.extend(checked)
            differences.extend(delta)
            free_status.extend(statuses)
        b10.carbon_readback(tables, bundles, sources, [site])
        a, b, c = b10.process_fields(tables)
        levels.update(a)
        changes.update(b)
        scores.update(c)
        failures.extend(tables["failures"].values())
        if i % 5 == 0 or i == len(sites):
            print("readback", i, site, flush=True)
    return levels, changes, scores, failures, free_checks, differences, free_status


def comparisons(scores, sites, metrics):
    absolute, pairs, site_rows = [], [], []
    for cohort in b10.COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), SEEDS):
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
                for candidate in CANDIDATES:
                    keep = b10.grouped_sites(scores, domain, (BASELINE, candidate), seeds)
                    a, b = (b10.values(scores, m, seeds, keep, metric) for m in (BASELINE, candidate))
                    delta = [y - x for x, y in zip(a, b, strict=True)]
                    pairs.append(
                        dict(
                            **header,
                            baseline=BASELINE,
                            candidate=candidate,
                            n=len(keep),
                            baseline_complete=len(valid[BASELINE]),
                            candidate_complete=len(valid[candidate]),
                            missing=",".join(s for s in domain if s not in keep),
                            baseline_mean=b10.average(a),
                            candidate_mean=b10.average(b),
                            delta=b10.average(delta),
                            **b10.counts(delta),
                        )
                    )
                    if cohort == "all58" and metric in PRIMARY:
                        site_rows.extend(
                            dict(
                                seed=seed,
                                site=s,
                                cohort=audit.cohort(s),
                                metric=metric,
                                candidate=candidate,
                                free=x,
                                intervention=y,
                                delta=y - x,
                            )
                            for s, x, y in zip(keep, a, b, strict=True)
                        )
    return absolute, pairs, site_rows


def zero_comparisons(scores, sites):
    physical = {}
    for (_, _, site), score in scores.items():
        value = score[ZERO]
        verify(np.isfinite(value) and value >= 0, "B21 physical contrast")
        if site in physical:
            audit.close(value, physical[site], ("B21 model-independent zero-response error", site))
        else:
            physical[site] = value
    pairs, by_site = [], []
    for cohort in b10.COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            for mode in MODES:
                keep = b10.grouped_sites(scores, domain, (mode,), seeds)
                modeled = b10.values(scores, mode, seeds, keep, "response_supply_error_abs")
                zero = [physical[s] for s in keep]
                delta = [a - b for a, b in zip(modeled, zero, strict=True)]
                pairs.append(
                    dict(
                        cohort=cohort,
                        seed=seed,
                        mode=mode,
                        expected=len(domain),
                        n=len(keep),
                        missing=",".join(s for s in domain if s not in keep),
                        candidate_mean=b10.average(modeled),
                        zero_mean=b10.average(zero),
                        delta=b10.average(delta),
                        **b10.counts(delta),
                    )
                )
                if cohort == "all58":
                    by_site.extend(
                        dict(mode=mode, seed=seed, site=s, cohort=audit.cohort(s), candidate=a, zero=b, delta=a - b)
                        for s, a, b in zip(keep, modeled, zero, strict=True)
                    )
    return pairs, by_site


def gates(pairs, expected=58, minimum=30):
    rows = [
        dict(
            **row,
            passed=row["n"] == row["expected"] == expected
            and row["delta"] is not None
            and row["delta"] < 0
            and row["lower"] >= minimum,
        )
        for row in pairs
        if row["cohort"] == "all58" and row["seed"] in SEEDS and row["metric"] in PRIMARY
    ]
    keys = {(r["candidate"], r["seed"], r["metric"]): r["passed"] for r in rows}
    verify(
        len(rows) == len(keys) == len(CANDIDATES) * len(SEEDS) * len(PRIMARY)
        and set(keys) == set(product(CANDIDATES, SEEDS, PRIMARY)),
        "B21 prescribed improvement denominators",
    )
    supply = [
        dict(
            candidate=m,
            seed=s,
            h=keys[m, s, "h_mae"],
            response=keys[m, s, "response_supply_error_abs"],
            passed=keys[m, s, "h_mae"] and keys[m, s, "response_supply_error_abs"],
        )
        for m, s in product(CANDIDATES, SEEDS)
    ]
    stable = {m: {metric: all(keys[m, s, metric] for s in SEEDS) for metric in PRIMARY} for m in CANDIDATES}
    for m in CANDIDATES:
        stable[m]["h_and_response"] = stable[m]["h_mae"] and stable[m]["response_supply_error_abs"]
    return rows, supply, stable


def contributions(scores, sites, metrics=CONTRIBUTIONS):
    """Symmetric order-averaged error reduction over the four-mode complete intersection."""
    rows, by_site = [], []
    for cohort in b10.COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            keep = b10.grouped_sites(scores, domain, MODES, seeds)
            for metric in metrics:
                free, network, uptake, both = (np.asarray(b10.values(scores, m, seeds, keep, metric)) for m in MODES)
                n = 0.5 * ((free - network) + (uptake - both))
                u = 0.5 * ((free - uptake) + (network - both))
                total = free - both
                np.testing.assert_allclose(n + u, total, rtol=1e-12, atol=1e-12)

                def avg(values):
                    return float(values.mean()) if values.size else None

                rows.append(
                    dict(
                        cohort=cohort,
                        seed=seed,
                        metric=metric,
                        expected=len(domain),
                        n=len(keep),
                        missing=",".join(s for s in domain if s not in keep),
                        free=avg(free),
                        network=avg(network),
                        uptake=avg(uptake),
                        both=avg(both),
                        network_contribution=avg(n),
                        uptake_contribution=avg(u),
                        total_reduction=avg(total),
                        network_positive=int((n > 0).sum()),
                        uptake_positive=int((u > 0).sum()),
                        total_positive=int((total > 0).sum()),
                    )
                )
                if cohort == "all58":
                    by_site.extend(
                        dict(
                            seed=seed,
                            site=s,
                            cohort=audit.cohort(s),
                            metric=metric,
                            free=float(a),
                            network=float(b),
                            uptake=float(c),
                            both=float(d),
                            network_contribution=float(x),
                            uptake_contribution=float(y),
                            total_reduction=float(z),
                        )
                        for s, a, b, c, d, x, y, z in zip(keep, free, network, uptake, both, n, u, total, strict=True)
                    )
    return rows, by_site


def attempt_row(mode, seed, site, arm, item):
    control = item.get("control", {})
    return dict(
        mode=mode,
        seed=seed,
        site=site,
        arm=arm,
        cohort=audit.cohort(site),
        status=item["status"],
        reason=item.get("reason", ""),
        cpu_s=item.get("cpu_s"),
        wall_s=item.get("wall_s"),
        control_max_abs=control.get("max_abs"),
        control_mismatch=control.get("mismatch"),
    )


def summarize(levels, changes, scores, failures, sites, seen, tickets):
    metrics = tuple(dict.fromkeys((*PRIMARY, *EXTRA)))
    if scores:
        verify(set(metrics) <= set(next(iter(scores.values()))), "B21 required process and carbon metrics")
    means, pairs, site_pairs = comparisons(scores, sites, metrics)
    gate_rows, supply_gate, stable = gates(pairs)
    zero, zero_sites = zero_comparisons(scores, sites)
    contribution, contribution_sites = contributions(scores, sites)
    common = {s: b10.grouped_sites(scores, sites, MODES, (s,)) for s in SEEDS}
    pooled = b10.grouped_sites(scores, sites, MODES, SEEDS)
    complete = set(scores)
    attempts = []
    for (m, seed), records in seen.items():
        for (site, arm), status in records.items():
            item = tickets[m, seed][site]["arms"][arm]
            verify(status == item["status"], "B21 attempt status changed")
            attempts.append(attempt_row(m, seed, site, arm, item))

    def arm_rows(records):
        return [
            dict(mode=m, seed=i, site=s, arm=a, cohort=audit.cohort(s), complete=(m, i, s) in complete, **v)
            for (m, i, s, a), v in records.items()
        ]

    outcome = dict(
        MEANS=means,
        PAIRS=pairs,
        SITE_PAIRS=site_pairs,
        GATES=gate_rows,
        SUPPLY_GATE=supply_gate,
        ZERO_RESPONSE=zero,
        ZERO_SITES=zero_sites,
        CONTRIBUTIONS=contribution,
        CONTRIBUTION_SITES=contribution_sites,
        ATTEMPTS=attempts,
        FAILURES=failures,
        SITES=[
            dict(
                mode=m,
                seed=i,
                site=s,
                cohort=audit.cohort(s),
                complete=(m, i, s) in complete,
                common_seed=s in common[i],
                common_both=s in pooled,
                **scores.get((m, i, s), {}),
            )
            for m, i, s in product(MODES, SEEDS, sites)
        ],
        ARM_LEVELS=arm_rows(levels),
        ARM_RESPONSE=arm_rows(changes),
    )
    return outcome, common, pooled, stable


def run(args):
    from . import bridge_root_probe as probe

    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    parent.trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / BASE / "report").resolve()
        and sha(probe.PLAN) == probe.PLAN_SHA
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered B21 report",
    )
    code = scripts(source_files())
    data = parent.trace.inputs(root, ident)
    data.cache_size = 1
    roster, sources = audit.source_roster(root, data.evidence)
    verify(list(data.rows) == roster, "B21 original physical source roster")
    sites, bundles, seen, tickets, old_tables, older, evidence, jobs, pilot_attempts = load_bundles(root, ident, data)
    levels, changes, scores, failures, free_checks, differences, statuses = independent_readback(
        sites, data, sources, bundles, seen, tickets, old_tables, older
    )
    outcome, common, pooled, stable = summarize(levels, changes, scores, failures, sites, seen, tickets)
    verify(
        len(outcome["ATTEMPTS"]) == len(MODES) * len(SEEDS) * 58 * len(audit.ARMS), "B21 planned forecast denominator"
    )
    verify(len(pilot_attempts) == len(MODES) * len(SEEDS) * len(audit.ARMS), "B21 planned pilot denominator")
    outcome.update(
        FREE_CHECKS=free_checks, FREE_DIFFERENCES=differences, FREE_STATUS=statuses, PILOT_ATTEMPTS=pilot_attempts
    )
    consistent = {
        str(seed): all(r["consistent"] for r in free_checks if r["seed"] == seed)
        and all(r["same"] for r in statuses if r["seed"] == seed)
        for seed in SEEDS
    }
    outcome["COST"] = [
        dict(
            seed=seed,
            kind=kind,
            cpu_s=r.get("cpu_s"),
            wall_s=r.get("wall_s"),
            peak_mib=r.get("peak_mib"),
            private_mib=r.get("private_mib"),
            cpu=r.get("cpu"),
            git=r.get("git"),
        )
        for seed, (_, record, _, old, _, pilot) in jobs.items()
        for kind, r in (("pilot", pilot), ("probe", record), ("joint_reference", old))
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in outcome.items():
        path = args.output / ("BRIDGE_ROOT_REPORT_" + name + ".tsv")
        files[name] = audit.save(path, rows) if rows else parent.read.save(path, rows)
    verify(
        scripts(source_files()) == code
        and sha(probe.PLAN) == probe.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and parent.trace.inputs(root, ident).evidence == data.evidence
        and all(
            sha(folder / "run.json") == evidence[str(seed)]["probe"]
            and sha(old / "run.json") == evidence[str(seed)]["joint"]
            and sha(pilot / "run.json") == evidence[str(seed)]["pilot"]
            for seed, (folder, _, old, _, pilot, _) in jobs.items()
        ),
        "B21 report source or CPU changed",
    )
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=code,
        protocol=probe.PLAN_SHA,
        selection=data.evidence,
        evidence=evidence,
        common_seed={str(k): v for k, v in common.items()},
        common_both=pooled,
        stable=stable,
        free_matches_joint=consistent,
        free_metric_differences=len(differences),
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=audit.digest(args.output / "run.json")))
    print("complete", stable, consistent, result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(cli)
