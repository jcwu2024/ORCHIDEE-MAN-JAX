"""Read all sealed bridge forecasts and form fixed-panel and paired-site comparisons."""

import argparse
import csv
import os
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

# Establish the same CPU/thread settings before numerical imports.
# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=range(16, 20), required=True)
    options = parser.parse_args()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([options.cpu])

import numpy as np

from . import batch_growth
from . import bridge_eval as trial
from . import compact_package as package
from . import window_long as long
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts
from .spatial_evidence import close
from .weak_directions import complete_report

BACKENDS = long.BACKENDS
GROUPS = tuple(product(trial.FAMILIES, trial.SEEDS))
MODES = trial.MODES
STOCKS = ("AGB", "BGB")
METRICS = (
    "T",
    *long.OBS,
    *(f"{stock}_{key}" for stock in STOCKS for key in ("error", "abs_error", "net_error", "abs_net_error")),
)
GATE = ("T", "AGB_abs_error", "BGB_abs_error")
PROTOCOL_SHA = "c0fe2c64217fb3377dde751a412d6e1c0c258f5097c8488ae6fdee7244140fd0"
SELECTION_SHA = "1f901f5d84f14751212863402247ef76282bf6017b9bcad5a3334236bae3e7af"


def score(reference, forecast, saved):
    """Recreate the six channels and endpoint/net stock errors from daily arrays."""
    periods = long.periods(reference, forecast)
    verify(close(periods, saved), "forecast scoring changed")
    future = periods["future24"]
    result = dict(T=future["T"], **future["components"])
    for stock in STOCKS:
        series = {a["first_year"]: (a["physical"][stock], a["predicted"][stock]) for a in periods["annual"]}
        stats = batch_growth.errors(series)
        error = stats["end_error"]
        net = stats["net_error"]
        verify(close(error, future["stock_end_error"][stock]), "stock error readback")
        physical, predicted = series[2010]
        result.update(
            {
                f"{stock}_physical_end": physical,
                f"{stock}_predicted_end": predicted,
                f"{stock}_error": error,
                f"{stock}_abs_error": abs(error),
                f"{stock}_physical_net": stats["physical_net"],
                f"{stock}_predicted_net": predicted - series[1986][1],
                f"{stock}_net_error": net,
                f"{stock}_abs_net_error": abs(net),
            }
        )
    return result


def evidence(root):
    """Verify all 24 receipts and their frozen checkpoint and raw-array identities."""
    from . import bridge_reference

    output = root / trial.BRIDGE / "eval"
    physical = root / trial.BRIDGE / "reference"
    plan, selection, candidates = bridge_reference.plan_contract(physical)
    sites = tuple(plan["order"])
    verify(selection == SELECTION_SHA and len(set(sites)) == len(candidates) == 4, "four registered station IDs")
    control, control_sha = complete_report(output / trial.CONTROL_RECEIPT)
    verify(
        control["source"] == scripts(trial.SOURCES)
        and all(v["passed"] for v in control["checks"].values())
        and sha(trial.PROTOCOL) == PROTOCOL_SHA,
        "changed control or protocol",
    )
    references, ref_fields = {}, {}
    for row in candidates:
        report, receipt = bridge_reference.validate_site(physical, row, selection, rehash=True)
        site = row["site"]
        references[site] = (report["status"], receipt)
        if report["status"] == "admitted":
            raw = package.read_npz(
                physical / report["input"] / "control" / site / "daily.npz",
                report["checks"]["control"]["daily"],
            )
            ref_fields[site] = {k: raw[k] for k in ("clock", "obs", "carbon.valid")}
    authorities, proof = trial.authorities(root)
    rows, runs = [], []
    source = scripts((*trial.SOURCES, "bridge_reference"))
    for key in trial.GRID:
        family, seed, mode = key
        folder = output / trial.suffix(key)
        record, digest = complete_report(folder)
        expected = authorities[key]
        verify(
            record["status"] == "complete"
            and record["model"] == list(key)
            and record["source"] == source
            and record["protocol"] == PROTOCOL_SHA
            and record["selection"] == selection
            and tuple(record["sites"]) == sites
            and record["origin_batch_summary"] == trial.SUMMARY
            and record["fit"]["report"] == expected["training_report"]
            and record["fit"]["weights"] == expected["weights"]
            and record["fit"]["step"] == int(expected["end"])
            and proof[record["fit_path"]] == expected["training_report"]
            and record["runtime"] == control["runtime"]
            and all(record["training_windows"][s] == 6 for s in sites),
            "different forecast identity",
        )
        fit = Path(record["fit_path"])
        training = read_json(fit / "run.json", expected["training_report"])
        weight = training["checkpoints"][str(training["completed"])]
        verify(
            training["completed"] == record["fit"]["step"]
            and weight["sha"] == record["fit"]["weights"]
            and sha(fit / weight["file"]) == weight["sha"],
            "checkpoint weight file changed after forecasting",
        )
        run_row = dict(
            family=family,
            seed=seed,
            mode=mode,
            run=digest,
            fit=record["fit"]["report"],
            weights=record["fit"]["weights"],
            cpu=record["cpu"],
            cpu_s=record["cpu_s"],
            wall_s=record["wall_s"],
            peak_mib=record["peak_mib"],
        )
        for backend in BACKENDS:
            run_row[backend + "_ok"] = sum(
                v["status"] != "verification_failed" and v.get("backends", {}).get(backend, {}).get("status") == "ok"
                for v in record["sites"].values()
            )
        runs.append(run_row)
        for site in sites:
            item = record["sites"][site]
            report = item["physical"]
            status, receipt = references[site]
            verify((report["status"], report["receipt"]) == (status, receipt), "physical reference changed")
            if status == "admitted":
                data = package.read_npz(folder / site / "reference.npz", item["reference"])
                verify(data.keys() == ref_fields[site].keys(), "reference array schema")
                for k, v in data.items():
                    np.testing.assert_array_equal(v, ref_fields[site][k])
            for backend in BACKENDS:
                row = dict(
                    backend=backend,
                    family=family,
                    seed=seed,
                    mode=mode,
                    site=site,
                    fit=record["fit"]["report"],
                    weights=record["fit"]["weights"],
                    run=digest,
                    physical_receipt=receipt,
                )
                if status != "admitted":
                    row.update(status=status, reason=str(report.get("report", {}).get("reason", status)))
                else:
                    saved = item["backends"][backend]
                    attempt = read_json(folder / site / backend / "attempt.json", saved["attempt_receipt"])
                    verify(
                        close(attempt, {k: v for k, v in saved.items() if k not in ("periods", "attempt_receipt")}),
                        "attempt changed",
                    )
                    comparison = item["comparison"]
                    row.update(
                        status=saved["status"],
                        comparison=comparison["status"],
                        attempt=saved["attempt_receipt"],
                        reason=saved.get("reason", ""),
                    )
                    if item["status"] == "verification_failed":
                        row.update(
                            raw_status=saved["status"],
                            status="verification_failed",
                            reason=item["verification_reason"],
                        )
                    elif saved["status"] == "ok":
                        daily = package.read_npz(folder / site / backend / "base.npz", saved["daily"])
                        final = package.read_npz(folder / site / backend / "base-end.npz", saved["final"])
                        np.testing.assert_array_equal(daily["clock"], data["clock"])
                        verify(
                            bool(np.all(daily["carbon.valid"])) and int(final["column.clock"]) == long.END_CLOCK,
                            "daily cursor or terminal state changed",
                        )
                        row.update(score(data["obs"], daily["obs"], saved["periods"]))
                        negatives = saved["negative"]
                        row["negative_days"] = len(negatives)
                        row.update(
                            last_clock=saved["last_clock"],
                            closure_live_gC=saved["closure"]["live_gC"],
                            closure_npp_gC=saved["closure"]["npp_gC"],
                        )
                        if negatives:
                            row.update(
                                first_negative_clock=negatives[0]["clock"], first_negative_gpp=negatives[0]["gpp"]
                            )
                        row["daily"] = saved["daily"]
                        row["final"] = saved["final"]
                    else:
                        verify(saved["status"] == "failed" and "daily" not in saved, "unmarked scientific failure")
                        event = comparison.get("strict_negative_event") if backend == "strict" else None
                        if event:
                            row.update(first_negative_clock=event["clock"], first_negative_gpp=event["gpp"])
                rows.append(row)
    worker_rows = []
    by_tag = {trial.suffix((r["family"], r["seed"], r["mode"])).as_posix(): r for r in runs}
    completed = set()
    for cpu in range(16, 20):
        worker, digest = complete_report(output / "workers" / f"cpu{cpu}")
        verify(
            worker["status"] == "complete"
            and worker["cpu"] == cpu
            and worker["source"] == source
            and worker["control"] == control_sha
            and worker["protocol"] == PROTOCOL_SHA
            and worker["selection"] == selection
            and worker["runtime"] == control["runtime"]
            and worker["cases"] == list(worker["completed"])
            and worker["physical_sites"] == {site: receipt for site, (_, receipt) in references.items()},
            "worker identity",
        )
        for tag, record in worker["completed"].items():
            verify(
                tag not in completed
                and by_tag[tag]["run"] == record["report"]
                and by_tag[tag]["cpu"] == cpu
                and by_tag[tag]["cpu_s"] == record["cpu_s"],
                "worker forecast receipt",
            )
            completed.add(tag)
        model_cpu = sum(v["cpu_s"] for v in worker["completed"].values())
        worker_rows.append(
            dict(
                cpu=cpu,
                worker=digest,
                models=len(worker["cases"]),
                model_cpu_s=model_cpu,
                input_cpu_s=worker["input_cpu_s"],
                input_wall_s=worker["input_wall_s"],
                cpu_s=worker["cpu_s"],
                wall_s=worker["wall_s"],
                peak_mib=worker["peak_mib"],
                overhead_cpu_s=worker["cpu_s"] - model_cpu,
            )
        )
    verify(completed == set(by_tag), "full worker accounting")
    return sites, rows, runs, worker_rows, control_sha


def means(records):
    """Metrics with a well-defined equal-weight mean; absent data stays blank."""
    if not records:
        return {}
    return {k: fmean(r[k] for r in records) for k in METRICS}


def differences(values, before, after):
    return {k: values[after][k] - values[before][k] for k in METRICS}


def winner(values, metric):
    """Preserve exact ties for descriptive per-metric winners."""
    least = min(v[metric] for v in values.values())
    return ",".join(m for m in MODES if values[m][metric] == least)


def contrast(values, compare, classify):
    """Use each site's equal-weight model mean, then form the site-mean changes."""
    if not values:
        return dict(n_sites=0)
    averages = {m: means([v[m] for v in values.values()]) for m in MODES}
    delta = differences(averages, "short", compare)
    improvements = sum(v[compare]["T"] < v["short"]["T"] for v in values.values())
    gate = delta["T"] < 0 and improvements >= 3 and all(delta[k] <= 0 for k in GATE[1:])
    return dict(
        n_sites=len(values),
        n_better_T=improvements,
        **({"favorable": gate} if classify else {}),
        **{"delta_" + k: d for k, d in delta.items()},
        **{"winner_" + k: winner(averages, k) for k in GATE},
    )


def aggregate(sites, rows):
    """Do not admit a partially successful family/seed to the complete primary cohort."""
    grid = {}
    keys = ("backend", "family", "seed", "mode", "site")
    for row in rows:
        key = tuple(row[k] for k in keys)
        verify(key not in grid, "duplicate forecast row")
        grid[key] = row
    verify(set(grid) == set(product(BACKENDS, trial.FAMILIES, trial.SEEDS, MODES, sites)), "incomplete forecast grid")
    grouped, summary, contrasts, loo = [], [], [], []
    for backend in BACKENDS:
        common = {}
        for family, seed in GROUPS:
            group = (family, seed)
            for site in sites:
                pair = {m: grid[(backend, *group, m, site)] for m in MODES}
                if all(row["status"] == "ok" for row in pair.values()):
                    common[group, site] = pair
            matched = {site: pair for (g, site), pair in common.items() if g == group}
            full = len(matched) == len(sites)
            for m in MODES:
                grouped.append(
                    dict(
                        backend=backend,
                        family=family,
                        seed=seed,
                        mode=m,
                        full=full,
                        n_common=len(matched),
                        n_ok=sum(grid[(backend, *group, m, site)]["status"] == "ok" for site in sites),
                        **means([v[m] for v in matched.values()]),
                    )
                )
            for compare in MODES[1:]:
                contrasts.append(
                    dict(
                        backend=backend,
                        scope="group",
                        family=family,
                        seed=seed,
                        compare=compare,
                        n_groups=int(full),
                        n_pairs=len(matched),
                        **contrast(matched, compare, full),
                    )
                )
        complete = {g for g in GROUPS if all((g, site) in common for site in sites)}
        for group, site in product(GROUPS, sites):
            for m in MODES:
                grid[(backend, *group, m, site)].update(
                    site_matched=(group, site) in common,
                    panel_complete=group in complete,
                )
        for scope, pairs in (
            ("full", {key: value for key, value in common.items() if key[0] in complete}),
            ("matched", common),
        ):
            by_site = defaultdict(dict)
            for (group, site), value in pairs.items():
                by_site[site][group] = value
            values = {
                site: {m: means([p[m] for p in groups.values()]) for m in MODES} for site, groups in by_site.items()
            }
            n_groups = len({g for g, _ in pairs})
            for site, value in values.items():
                for m in MODES:
                    summary.append(
                        dict(
                            backend=backend,
                            scope=scope,
                            site=site,
                            mode=m,
                            n_groups=len(by_site[site]),
                            n_sites=1,
                            n_pairs=len(by_site[site]),
                            **value[m],
                        )
                    )
            for m in MODES:
                summary.append(
                    dict(
                        backend=backend,
                        scope=scope,
                        site="all",
                        mode=m,
                        n_groups=n_groups,
                        n_sites=len(values),
                        n_pairs=len(pairs),
                        **means([v[m] for v in values.values()]),
                    )
                )
            for compare in MODES[1:]:
                contrasts.append(
                    dict(
                        backend=backend,
                        scope=scope,
                        compare=compare,
                        n_groups=n_groups,
                        n_pairs=len(pairs),
                        **contrast(values, compare, scope == "full" and len(values) == len(sites)),
                    )
                )
                if scope == "full" and values:
                    all_sites = contrast(values, compare, True)
                    for site in sites:
                        left = {k: v for k, v in values.items() if k != site}
                        result = contrast(left, compare, False)
                        loo.append(
                            dict(
                                backend=backend,
                                compare=compare,
                                excluded=site,
                                n_groups=n_groups,
                                n_pairs=len(complete) * len(left),
                                **result,
                                **{
                                    "reversed_" + k: np.sign(result["delta_" + k]) != np.sign(all_sites["delta_" + k])
                                    for k in GATE
                                },
                                **{
                                    "winner_reversed_" + k: result["winner_" + k] != all_sites["winner_" + k]
                                    for k in GATE
                                },
                            )
                        )
    for compare in MODES[1:]:
        pair = {r["backend"]: r for r in contrasts if r["scope"] == "full" and r["compare"] == compare}
        for backend in BACKENDS:
            row = pair[backend]
            if all(v["n_groups"] > 0 for v in pair.values()):
                row.update(
                    {
                        "same_entry_winner_" + k: pair["strict"]["winner_" + k] == pair["signed"]["winner_" + k]
                        for k in GATE
                    }
                )
            row["interpretation"] = (
                "not_evaluable"
                if not row["n_groups"]
                else "unfavorable"
                if not row["favorable"]
                else "favorable"
                if backend == "signed"
                else "favorable"
                if row["n_groups"] >= 4 and pair["signed"].get("favorable", False)
                else "preliminary"
            )
    return grouped, summary, contrasts, loo


def old_endpoints(root):
    """Only read the prior sealed in-training long-horizon endpoint table."""
    folder = root / trial.BATCH / "summary"
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", trial.SUMMARY)
    path = folder / "endpoints.tsv"
    verify(
        seal["run"] == trial.SUMMARY
        and sha(path) == seal["endpoints"]
        and tuple(record["main"]) == long.MAIN
        and len(long.MAIN) == 8,
        "frozen historical eight training sites",
    )
    rows = []
    with path.open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r["task"] != "expanded" or int(r["seed"]) not in trial.SEEDS or r["role"] != "main":
                continue
            r["seed"] = int(r["seed"])
            verify(r["site"] in long.MAIN and r["status"] in ("ok", "failed"), "historical main endpoint")
            if r["status"] == "ok":
                r["T"] = float(r["T"])
                for stock in STOCKS:
                    r[stock + "_error"] = float(r[stock + "_error"])
                    r[stock + "_abs_error"] = abs(r[stock + "_error"])
            rows.append(r)
    return rows, seal["endpoints"]


def same_model_transfer(old_sites, new_sites, old_rows, new_rows):
    """Compare old versus new sites with only the same complete model groups."""

    def grid(rows, sites):
        keys = ("backend", "family", "seed", "mode", "site")
        indexed = {tuple(r[k] for k in keys): r for r in rows}
        verify(
            len(indexed) == len(rows)
            and set(indexed) == set(product(BACKENDS, trial.FAMILIES, trial.SEEDS, MODES, sites)),
            "historical or new endpoint grid",
        )
        return indexed

    def complete(indexed, backend, sites):
        return {
            g
            for g in GROUPS
            if all(indexed[(backend, *g, mode, site)]["status"] == "ok" for mode, site in product(MODES, sites))
        }

    def site_means(indexed, backend, groups, sites):
        metrics = ("T", "AGB_error", "BGB_error", *GATE[1:])
        return {
            site: {
                mode: {k: fmean(indexed[(backend, *g, mode, site)][k] for g in groups) for k in metrics}
                for mode in MODES
            }
            for site in sites
        }

    def cohort_values(values, compare, label):
        metrics = tuple(next(iter(values.values()))["short"])
        averages = {m: {k: fmean(v[m][k] for v in values.values()) for k in metrics} for m in MODES}
        result = {f"{label}_{m}_{k}": v[k] for m, v in averages.items() for k in metrics}
        result.update({f"{label}_delta_{k}": averages[compare][k] - averages["short"][k] for k in metrics})
        result.update({f"{label}_winner_{k}": winner(averages, k) for k in GATE})
        result[f"{label}_n_better_T"] = sum(v[compare]["T"] < v["short"]["T"] for v in values.values())
        return result

    old, new = grid(old_rows, old_sites), grid(new_rows, new_sites)
    rows = []
    for backend in BACKENDS:
        before, after = complete(old, backend, old_sites), complete(new, backend, new_sites)
        common = tuple(g for g in GROUPS if g in before & after)
        for scope, groups in [("common_panel", common), *((f"{g[0]}/{g[1]}", (g,)) for g in common)]:
            for compare in MODES[1:]:
                row = dict(
                    backend=backend,
                    scope=scope,
                    compare=compare,
                    old_complete_groups=len(before),
                    new_complete_groups=len(after),
                    common_groups=len(groups),
                    old_sites=len(old_sites),
                    new_sites=len(new_sites),
                    groups=",".join(f"{f}/{s}" for f, s in groups),
                    status="ok" if groups else "not_evaluable",
                )
                if groups:
                    row.update(
                        cohort_values(site_means(old, backend, groups, old_sites), compare, "old"),
                        **cohort_values(site_means(new, backend, groups, new_sites), compare, "new"),
                    )
                    for k in GATE:
                        row["winner_reversed_" + k] = row["old_winner_" + k] != row["new_winner_" + k]
                        row["contrast_sign_reversed_" + k] = np.sign(row["old_delta_" + k]) != np.sign(
                            row["new_delta_" + k]
                        )
                rows.append(row)
    return rows


def table(path, rows):
    """Stable columns, even when failures leave some scientific fields unavailable."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    verify(fields, "empty table")
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def run(root, output):
    from time import perf_counter, process_time

    wall, cpu = perf_counter(), process_time()
    sites, rows, runs, workers, control = evidence(root)
    grouped, summary, contrasts, loo = aggregate(sites, rows)
    old_rows, old_digest = old_endpoints(root)
    transfer = same_model_transfer(long.MAIN, sites, old_rows, rows)
    existing = {(r["backend"], r["compare"], r["excluded"]) for r in loo}
    loo.extend(
        dict(backend=b, compare=c, excluded=s, n_groups=0, n_pairs=0, n_sites=0)
        for b, c, s in product(BACKENDS, MODES[1:], sites)
        if (b, c, s) not in existing
    )
    data = dict(
        SITES=rows,
        RUNS=runs,
        WORKERS=workers,
        GROUPS=grouped,
        SUMMARY=summary,
        CONTRASTS=contrasts,
        LOO=loo,
        TRANSFER=transfer,
    )
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        protocol=PROTOCOL_SHA,
        selection=SELECTION_SHA,
        control=control,
        old_endpoints=old_digest,
        sites=list(sites),
        source=scripts((*trial.SOURCES, "bridge_reference", "bridge_eval_summary", "batch_growth")),
        tables={},
    )
    for name, records in data.items():
        path = output / f"BRIDGE_EVAL_{name}.tsv"
        report["tables"][name] = dict(sha=table(path, records), rows=len(records))
    report.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
    write(output / "run.json", report)
    write(output / "complete.json", dict(run=sha(output / "run.json")))
    for row in contrasts:
        if row["scope"] in ("full", "matched"):
            print(
                row["backend"],
                row["scope"],
                row["compare"],
                row["n_groups"],
                row["n_pairs"],
                row.get("delta_T"),
                row.get("favorable"),
                row.get("interpretation"),
                flush=True,
            )


if __name__ == "__main__":
    from .memory_inputs import runtime

    runtime(options)
    run(options.root, options.output)
