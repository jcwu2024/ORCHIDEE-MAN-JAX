"""Verify the full frozen 48-year cohort before scoring forecasts and transfers.

Reads original receipts plus their numeric payloads. No model trajectories or
parameters are recomputed. Incomplete evaluations remain explicit in the ledger.
"""

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import (
    compact_run,
    confirm_summary,
    daily_run,
    forward_inputs,
    rooted_assess,
    rooted_run,
    shared_inverse,
    shared_transfer,
)
from . import forward_metrics as metrics
from . import forward_run as run48
from .compact_audit import check_file, npz, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(
    dict.fromkeys(
        run48.SOURCES
        + (
            "forward_stats",
            "forward_metrics",
            "shared_transfer",
            "rooted_run",
            "compact_run",
            "compact_score",
            "daily_run",
            "shared_score",
            "compact_audit",
            "compact_package",
        )
    )
)
PATHS = ("physical", "hybrid")
PRIMARY = metrics.PRIMARY_WINDOW
VALUE_KEYS = ("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")


def scope(args):
    contexts = {k: run48.context(args, k) for k in run48.KINDS}
    contract = contexts["reference"][0]
    for k in run48.FITTED:
        current = contexts[k][0]
        verify(
            all(current[key] == contract[key] for key in contract if key not in ("method", "prior", "cpu")),
            "same independent space-time experiment",
        )
    digest = sha(args.audit)
    report = read_json(args.audit, digest)
    shared_transfer.duration(report)
    verify(
        report["source"]["scripts"] == scripts(confirm_summary.SOURCES)
        and report["selection"] == contract["selection"]
        and report["inputs"] == contract["inputs"]
        and report["labels"] == contract["labels"]
        and report["plan"] == contract["trials"]
        and report["candidate"] == contract["candidate"]
        and report["frozen"] == contract["freeze"]
        and report["metric"] == contract["metric"],
        "independent six-year source and audit",
    )
    short = {}
    for k, desc in (("main", "main"), ("metric", "metric_estimator")):
        a = report[desc]
        verify(
            a["run"] == contexts[k][-1]["inverse"] and a["contract"] == contexts[k][0],
            "short audit and long estimate identity",
        )
        table = {(r["site"], r["tag"]): r for r in a["experiments"]}
        keys = {(r["site"], tag) for r in contract["roster"]["rows"] for tag in contract["tags"]}
        verify(table.keys() == keys and len(table) == len(a["experiments"]), "full short target denominator")
        short[k] = table
    return contexts, digest, short


def proof_of_execution(record, ident):
    verify(
        record["physics"] == forward_inputs.PHYSICS
        and record["backend"] == record["runtime"]["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["runtime"]["x64"] is True
        and record["runtime"]["source_sha256"] == ident["source_sha256"],
        "CPU physical implementation",
    )
    verify(
        all(
            record["environment"][k] == "1"
            for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ),
        "one thread",
    )
    verify(record["peak_mib"] > 0 and np.isfinite(record["peak_mib"]), "memory")
    return shared_transfer.duration(record)


def batches(root, contexts, sites, ident):
    """Check launch, membership and completion for each actual batch."""
    allocations = {}
    costs = {}
    for path in sorted((root / "batches").iterdir()):
        if not path.is_dir():
            continue
        digest = read_json(path / "complete.json")["run"]
        record = read_json(path / "run.json", digest)
        kind, *slots = path.name.split("-")
        indexes = run48.choose_slots([int(s) for s in slots])
        expected = [sites[i] for i in indexes]
        verify(
            kind in contexts and record["proof"] == contexts[kind][-1] and list(record["sites"]) == expected,
            "registered batch",
        )
        command = record["command"]
        pos = command.index("--slots") + 1
        verify(
            command[pos : pos + len(slots)] == slots and command[command.index("--kind") + 1] == kind, "batch arguments"
        )
        timing = proof_of_execution(record, ident)
        for code in expected:
            allocations.setdefault((kind, code), []).append((command, record["cpu"], record["git"]))
        costs[path.name] = dict(
            run=digest,
            cpu=record["cpu"],
            git=record["git"],
            peak_mib=record["peak_mib"],
            sites=record["sites"],
            **timing,
        )
    verify(set(allocations) == {(k, s) for k in run48.KINDS for s in sites}, "complete batches by site")
    return allocations, costs


def available(row, skip):
    if skip is not None:
        verify(row["status"] == "unavailable" and all(row[k] == v for k, v in skip.items()), "unchanged exclusion")
        return False
    verify(row["status"] != "unavailable" and all(k in row for k in PATHS), "missing trajectory attempt")
    return True


def inspect_daily(fields, initial, end, path):
    """Independently audit the original daily table, including named carbon records."""
    verify(path in PATHS, "trajectory kind")
    np.testing.assert_array_equal(fields["clock"], run48.CLOCK)
    for i, key in enumerate(VALUE_KEYS):
        np.testing.assert_array_equal(fields["obs"][:, i], fields["carbon." + key])
    if path == "physical":
        return compact_run.audit(fields, initial, end, 0, 1963)
    return daily_run.audit(fields, initial, end)


def trajectory(args, site, arm, packet, case, template, folder, row, path):
    info = row[path]
    root = folder / path
    costs = shared_transfer.duration(info)
    if info["status"] == "failed":
        return None, dict(status="failed", reason=info["reason"], **costs)
    verify(info["status"] == "ok", "trajectory result")
    fields = npz(root / "daily.npz", info["daily"])
    initial = case.state if path == "physical" else template
    if path == "physical":
        meta = read_json(root / "run.json", info["report"])
        verify(
            meta["origin"] == case.origin
            and meta["contract"]["mode"] == "control"
            and meta["contract"]["case"] == case.origin["case"]
            and meta["days"] == run48.N
            and meta["offset"] == 0
            and meta["initial_clock"] == forward_inputs.CLOCK
            and meta["last_clock"] == forward_inputs.LAST_CLOCK
            and meta["source"] == scripts(package.SOURCES + ("compact_run",))
            and meta["source"] == meta["contract"]["source"]
            and meta["physics"] == forward_inputs.PHYSICS
            and meta["cpu"] == row["cpu"]
            and tuple(meta["obs"]) == compact_run.OBS
            and all(meta[k] == info[k] for k in ("daily", "final", "build"))
            and meta["samples"] == [info["sample"]],
            "physical entry point and original input",
        )
        np.testing.assert_array_equal(meta["multipliers"], packet["q"])
        np.testing.assert_array_equal(
            [meta["contract"]["parameters"][key] for key in compact_run.PARAMS], row["parameters"]
        )
        final = npz(root / "final.npz", info["final"])
        baseline = package.flatten(dict(column=initial))
        verify(
            final.keys() == baseline.keys()
            and all(a.shape == baseline[k].shape and a.dtype == baseline[k].dtype for k, a in final.items()),
            "physical final state schema",
        )
        end = package.rebuild(final)["column"]
        prefix = run48.prefix(fields["obs"], run48.reference(args, site, arm, packet))
        verify(info["prefix"] == prefix, "physical prefix changed")
        builds = [info["build"]]
    else:
        meta = info["audit"]
        verify(meta["segments"] == 16 and meta["samples"] == [info["sample"]], "hybrid segments")
        end = rooted_run.restore(template, root, info["final"])
        builds = list(meta["builds"].values())
        prefix = None
    actual = inspect_daily(fields, initial, end, path)
    for key, value in actual.items():
        shared_transfer.close(meta[key], value, "trajectory " + key)
    verify(meta["closure"] == info["closure"], "closure changed")
    sample = shared_transfer.duration(info["sample"])
    verify(sample["cpu_s"] > 0 and sample["wall_s"] > 0, "nonzero execution duration")
    costs.update(
        status="ok",
        sample=sample,
        closure=actual["closure"],
        prefix=prefix,
        daily=info["daily"],
        final=info["final"],
        build={
            k: shared_transfer.sum_times([shared_transfer.duration(b[k]) for b in builds]) for k in ("lower", "compile")
        },
        builds=len(builds),
    )
    return fields["obs"], costs


def audit_station(args, index, contexts, ident, parent, weights, short, allocations):
    import jax

    from . import rooted_model

    source = contexts["reference"][0]["roster"]["rows"][index]
    site = source["site"]
    _, tag = run48.design(index)
    receipt, digest = forward_inputs.read_site_from(parent, args.inputs, site)
    verify(receipt["parent_case"] == source["case"] and receipt["site"] == site, "case lineage")
    case = template = None
    if receipt["status"] == "admitted":
        case = run48.case_data(args, receipt, ident)
        template = jax.device_get(rooted_model.begin(weights, case.state))
    tables = {k: {} for k in PATHS}
    log = dict(
        slot=index + 1,
        site=site,
        tag=tag,
        physical_six_year=source["status"],
        receipt=digest,
        input=receipt["status"],
        input_cost=receipt.get("cost"),
        input_reason=receipt.get("reason"),
        arms={},
    )
    for arm in run48.ARMS:
        kind = arm if arm in run48.FITTED else "reference"
        contract, estimate, proof = contexts[kind]
        packet = run48.trial_packet(contract, estimate, index, arm)
        bound = run48.bind(proof, index, site, arm, receipt, digest, packet)
        folder = args.trajectories / arm / site
        row, run_sha = run48.sealed(folder, bound)
        verify((row["command"], row["cpu"], row["git"]) in allocations[kind, site], "batch and trial provenance")
        times = proof_of_execution(row, ident)
        item = log["arms"][arm] = dict(status=row["status"], run=run_sha, cpu=row["cpu"], git=row["git"], **times)
        skip = run48.skip_reason(receipt, packet)
        if not available(row, skip):
            item.update(skip)
            continue
        verify(case is not None and row["origin"] == case.origin, "initial and weather identity")
        np.testing.assert_array_equal(row["baseline"], case.params)
        np.testing.assert_array_equal(row["parameters"], case.params * np.asarray(packet["q"]))
        item.update(q=packet["q"], parameters=row["parameters"], short_sha=packet["archive"])
        if arm in run48.FITTED:
            result = short[arm][site, tag]
            verify(
                result["status"] == "ok"
                and result["q"] == packet["q"]
                and result["archive"] == packet["archive"]
                and result["physical_parameters"] == row["parameters"],
                "unchanged estimate in long forecast",
            )
            item.update(proposal=result["solver"]["optimizer"], calls=result["solver"]["executions"])
        for path in PATHS:
            obs, item[path] = trajectory(args, site, arm, packet, case, template, folder, row, path)
            if obs is not None:
                tables[path][arm] = obs
        check_file(folder / "run.json", run_sha)
    check_file(args.inputs / "receipts" / (site + ".json"), digest)
    scores = metrics.site_metrics(**tables)
    return log, scores


def costs(records):
    """All attempts are charged. Only successful matched executions give a ratio."""
    attempted = [r for s in records.values() for r in s["arms"].values() if r["status"] != "unavailable"]
    result = {}
    for key in PATHS:
        paths = [r[key] for r in attempted]
        ok = [r for r in paths if r["status"] == "ok"]
        result[key] = dict(
            attempted=len(paths),
            ok=len(ok),
            failed=len(paths) - len(ok),
            status_by_arm={
                arm: dict(Counter(s["arms"][arm].get(key, {}).get("status", "unavailable") for s in records.values()))
                for arm in run48.ARMS
            },
            all_paths=shared_transfer.sum_times(paths),
            failed_paths=shared_transfer.sum_times([r for r in paths if r["status"] != "ok"]),
            successful_execution=shared_transfer.sum_times([r["sample"] for r in ok]),
            successful_build={k: shared_transfer.sum_times([r["build"][k] for r in ok]) for k in ("lower", "compile")},
            max_abs_closure={k: max(r["closure"][k] for r in ok) for k in (ok[0]["closure"] if ok else ())},
        )
    pairs = [r for r in attempted if all(r[k]["status"] == "ok" for k in PATHS)]
    matched = {k: shared_transfer.sum_times([r[k]["sample"] for r in pairs]) for k in PATHS}
    result["paired"] = dict(
        count=len(pairs),
        **matched,
        cpu_ratio=matched["physical"]["cpu_s"] / matched["hybrid"]["cpu_s"] if pairs else None,
        entries=[
            dict(site=s, arm=k, cpu=r["cpu"], physical=r["physical"]["sample"], hybrid=r["hybrid"]["sample"])
            for s, site in records.items()
            for k, r in site["arms"].items()
            if r["status"] == "ok"
        ],
    )
    result["inputs"] = {s: r["input_cost"] for s, r in records.items()}
    result["proposal"] = {
        k: shared_transfer.sum_times([s["arms"][k]["proposal"] for s in records.values() if "proposal" in s["arms"][k]])
        for k in run48.FITTED
    }
    return result


def primary_table(path, ledger, scores):
    rows = []
    for site, r in ledger.items():
        window = scores[site]["windows"][PRIMARY]
        fields = {k: r[k] for k in ("slot", "site", "tag", "physical_six_year", "input")}
        for arm, item in r["arms"].items():
            for key in PATHS:
                fields[arm + "_" + key] = item.get(key, {}).get("status", "unavailable")
            if arm != "truth":
                value = window["physical"][arm]
                fields[arm + "_physical_rms"] = None if value is None else value["rms_in_sigma"]
            value = window["hybrid"][arm]
            fields[arm + "_hybrid_vs_physical"] = None if value is None else value["mean_normalized_rmse"]
        for key, val in window["comparisons"].items():
            fields[key] = None if val is None else val["direction"]
        rows.append(fields)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def run(args):
    t, c = perf_counter(), process_time()
    verify(shared_inverse.available_virtual() > 5 * 2**30 and not args.output.exists(), "memory and new output")
    proc, ident = runtime(args)
    meta = identity(args)
    verify(meta["physics"] == forward_inputs.PHYSICS, "physical tree")
    source = scripts(SOURCES)
    contexts, audit, short = scope(args)
    parent = forward_inputs.parent_inputs(args.panel)
    contract = contexts["reference"][0]
    codes = [row["site"] for row in contract["roster"]["rows"]]
    verify(len(set(codes)) == len(codes) == 16, "planned slots")
    allocations, work = batches(args.trajectories, contexts, codes, ident)
    weights = rooted_assess.Rooted(args.fit, contract["candidate"]["fit"]).p
    ledger = {}
    scores = {}
    for index, site in enumerate(codes):
        ledger[site], scores[site] = audit_station(args, index, contexts, ident, parent, weights, short, allocations)
        verify(ledger[site]["site"] == site, "site")
        print(site, scores[site]["status"], flush=True)
    summary = metrics.summarize(scores)
    check_file(args.audit, audit)
    for key, info in contexts.items():
        verify(info[-1] == run48.context(args, key)[-1], "long provenance")
    verify(scripts(SOURCES) == source, "changed analysis")
    args.output.mkdir(exist_ok=False, parents=True)
    table = primary_table(args.output / "primary.csv", ledger, scores)
    meta.update(
        source=source,
        runtime=ident,
        protocol=run48.PLAN_SHA,
        selection=contract["selection"],
        inputs=contract["inputs"],
        labels=contract["labels"],
        candidate=contract["candidate"],
        inverse={k: contexts[k][-1]["inverse"] for k in run48.FITTED},
        audit=audit,
        environment={k: os.getenv(k) for k in compact_run.ENV},
        ledger=ledger,
        sites=scores,
        summary=summary,
        primary_csv=table,
        cost=costs(ledger),
        batches=work,
    )
    report = args.output / "report.json"
    write(report, meta)
    meta.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(report, meta)
    write(args.output / "complete.json", dict(report=sha(report), primary=table))


if __name__ == "__main__":
    parser = run48.inputs(argparse.ArgumentParser(description=__doc__))
    for name in ("cache", "trajectories", "audit"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
