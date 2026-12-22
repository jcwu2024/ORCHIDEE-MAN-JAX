"""B18 read-only selection, teacher, control and equal-budget training accounting."""

import argparse
import os
from collections import Counter
from itertools import product
from math import fsum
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
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_direction_fit as fit
from . import bridge_direction_plan as plan
from . import bridge_direction_reference as teacher
from . import bridge_report, bridge_stage_cost
from .bridge_lag_cost import build_cost, window_builds
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
SOURCES = tuple(
    dict.fromkeys((*fit.SOURCES, "bridge_lag_cost", "bridge_report", "bridge_stage_cost", "bridge_direction_cost"))
)
TIMES = ("cpu_s", "wall_s", "peak_mib", "private_mib")


def bind(proof, file, digest):
    verify(proof.setdefault(str(file.resolve()), digest) == digest, "B18 conflicting saved metadata")


def read(file, proof, digest=None):
    digest = sha(file) if digest is None else digest
    record = read_json(file, digest)
    bind(proof, file, digest)
    return record, digest


def measured(record):
    return {k: record.get(k) for k in TIMES}


def worker_rows(root, reference, proof):
    """One chargeable row per sealed collection invocation, never per station it processed."""
    workers = reference["workers"]
    verify(teacher.worker_costs(workers) == reference["collection_costs"], "B18 collection cost total")
    result = []
    for slot, attempts in workers.items():
        for i, item in enumerate(attempts, 1):
            folder = root / item["folder"]
            for name, stamp in item["files"].items():
                bind(proof, folder / name, stamp["sha"])
            journal = {}
            digest = item["files"].get("run.json", {}).get("sha")
            if digest:
                journal, _ = read(folder / "run.json", proof, digest)
                verify(
                    journal["contract"] == reference["contract"]
                    and journal["runtime"] == reference["runtime"]
                    and journal["source"] == reference["source"]
                    and journal["status"] == item["status"]
                    and all(journal[k] == item[k] for k in TIMES),
                    "B18 sealed worker metadata",
                )
            result.append(
                dict(
                    slot=slot,
                    invocation=i,
                    folder=item["folder"],
                    status=item["status"],
                    cost_complete=item["status"] != "running",
                    chargeable=True,
                    report=digest,
                    cpu=journal.get("cpu"),
                    scheduled=len(journal["scheduled"]) if journal else None,
                    completed_sites=len(journal["sites"]) if journal else None,
                    reason=journal.get("reason"),
                    current=journal.get("current"),
                    bytes=sum(v["bytes"] for v in item["files"].values()),
                    files=len(item["files"]),
                    **measured(item),
                )
            )
    return result


def site_rows(root, reference, proof):
    """Overlapping station receipts are diagnostic only; worker costs already include them."""
    result = []
    for site, item in reference["sites"].items():
        for i, attempt in enumerate(item["attempts"], 1):
            path = root / attempt["folder"] / "attempt.json"
            raw, _ = read(path, proof, attempt["receipt"])
            verify(
                attempt["number"] == i
                and all(raw[k] == attempt[k] for k in ("status", "report", "arms", "reason", *TIMES)),
                "B18 station-attempt metadata",
            )
            result.append(
                dict(
                    site=site,
                    role=item["role"],
                    attempt=i,
                    final_attempt=i == len(item["attempts"]),
                    site_status=item["status"],
                    status=attempt["status"],
                    reason=attempt["reason"],
                    receipt=attempt["receipt"],
                    folder=attempt["folder"],
                    label_report=attempt["report"],
                    chargeable=False,
                    interrupted=raw["interrupted"],
                    label_arms=len(attempt["arms"]),
                    failed_arms=",".join(raw["failures"]),
                    unattempted=",".join(raw["unattempted"]),
                    unverified=",".join(raw["unverified"]),
                    bytes=attempt["bytes"],
                    files=len(raw["files"]) + 1,
                    **measured(attempt),
                    **{f"last_{k}": v for k, v in raw.get("last_measured", {}).items() if k in TIMES},
                )
            )
    verify(
        teacher.summarize_sites(reference["sites"]) == reference["summary"]
        and reference["summary"]["attempts"] == len(result),
        "B18 diagnostic site totals",
    )
    return result


def verify_readback_header(record, reference, digest, *, complete=False):
    verify(
        record["teacher"] == digest
        and record["contract"] == reference["contract"]
        and record["runtime"] == reference["runtime"]
        and record["source"] == reference["source"]
        and list(record["sites"]) == list(reference["sites"])[: len(record["sites"])]
        and (not complete or list(record["sites"]) == list(reference["sites"])),
        "B18 independent verification metadata",
    )
    for site, detail in record["sites"].items():
        target = reference["sites"][site]
        verify(
            detail["role"] == target["role"]
            and detail["status"] == target["status"]
            and [v["receipt"] for v in detail["attempts"]] == [v["receipt"] for v in target["attempts"]],
            "B18 readback does not match the teacher attempts",
        )


def verification_rows(folder, reference, digest, expected, proof):
    """Each invocation earns at most one cost; retain interrupted counters and failure receipts."""
    rows = []
    path = folder / "verification"
    attempts = sorted(path.iterdir())
    verify(
        bool(attempts) and all(p.is_dir() and p.name == f"attempt-{i:04d}" for i, p in enumerate(attempts, 1)),
        "B18 verification attempt roster",
    )
    for i, attempt in enumerate(attempts, 1):
        run, stamp, failure, failure_stamp, seal = None, None, None, None, None
        if (attempt / "complete.json").exists():
            seal, _ = read(attempt / "complete.json", proof)
            run, stamp = read(attempt / "run.json", proof, seal["run"])
            verify_readback_header(run, reference, digest, complete=True)
            verify(seal == dict(run=stamp, sites=len(reference["sites"])), "B18 verification seal")
        elif (attempt / "run.json").exists():
            run, stamp = read(attempt / "run.json", proof)
            verify_readback_header(run, reference, digest)
        if (attempt / "failure.json").exists():
            failure, failure_stamp = read(attempt / "failure.json", proof)
            verify_readback_header(failure, reference, digest)
            verify(
                failure.get("reason")
                and (run is None or list(run["sites"]) == list(failure["sites"])[: len(run["sites"])]),
                "B18 failure receipt and persisted progress",
            )
        # A later failure receipt has the terminal measurement of the same process.
        actual = failure or run or {}
        status = "complete" if seal else "failed" if failure is not None else "interrupted"
        files = [p for p in attempt.iterdir() if p.is_file()]
        for file in files:
            if file.name in ("run.tmp", "failure.tmp", "complete.tmp"):
                bind(proof, file, sha(file))
        rows.append(
            dict(
                phase="verification",
                invocation=i,
                folder=str(attempt.resolve()),
                files=len(files),
                bytes=sum(p.stat().st_size for p in files),
                status=status,
                cost_complete=bool(seal or failure) and all(actual.get(k) is not None for k in ("cpu_s", "wall_s")),
                chargeable=True,
                report=failure_stamp or stamp,
                sealed_run=stamp if seal else None,
                last_run=stamp,
                failure_receipt=failure_stamp,
                teacher=digest,
                cpu=actual.get("cpu"),
                sites=len(actual.get("sites", {})),
                reason=actual.get("reason"),
                current=actual.get("current"),
                **measured(actual),
            )
        )
    verify(any(r["sealed_run"] == expected for r in rows), "B18 training verification receipt absent")
    return rows


def preparation(root, linkage, ident, proof):
    """The final training verifier already checked the native teacher; read its sealed receipts once."""
    folder = root / fit.BASE
    selection, s_sha = read(folder / "selection/run.json", proof, linkage["selection"])
    s_seal, _ = read(folder / "selection/complete.json", proof)
    reference, t_sha = read(folder / "teacher/run.json", proof, linkage["teacher"])
    t_seal, _ = read(folder / "teacher/complete.json", proof)
    verify(
        s_seal == dict(run=s_sha, new=46, diagnostic=8, fit=38)
        and t_seal == dict(run=t_sha, sites=46)
        and selection["runtime"] == reference["runtime"] == ident
        and selection["protocol"] == reference["protocol"] == plan.PLAN_SHA
        and reference["selection"] == s_sha
        and list(reference["sites"]) == selection["new"]
        and len(selection["diagnostic"]) == 8
        and len(selection["fit"]) == 38
        and all(
            item["role"] == ("diagnostic" if site in selection["diagnostic"] else "fit")
            for site, item in reference["sites"].items()
        ),
        "B18 selection and teacher receipts used in training",
    )
    contract, _ = read(folder / "teacher/contract.json", proof, reference["contract"])
    verify(
        contract["selection"] == s_sha
        and contract["runtime"] == ident
        and contract["source"] == reference["source"]
        and contract["new"] == selection["new"],
        "B18 sealed collection contract",
    )
    worker = worker_rows(root, reference, proof)
    sites = site_rows(root, reference, proof)
    preparation_rows = [
        dict(
            phase="selection",
            status="complete",
            cost_complete=all(selection.get(k) is not None for k in ("cpu_s", "wall_s")),
            chargeable=True,
            report=s_sha,
            cpu=selection["cpu"],
            **measured(selection),
        ),
        dict(
            phase="finalization",
            status="complete",
            cost_complete=all(reference["finalization"].get(k) is not None for k in ("cpu_s", "wall_s")),
            chargeable=True,
            report=t_sha,
            cpu=reference["cpu"],
            **measured(reference["finalization"]),
        ),
        *verification_rows(folder / "teacher", reference, t_sha, linkage["verification"], proof),
    ]
    # Collection already covers all per-site simulations, readbacks and overhead.
    collection = reference["collection_costs"]
    totals = dict(
        selection=measured(selection),
        collection=collection,
        finalization=measured(reference["finalization"]),
        verification=dict(
            invocations=sum(r["phase"] == "verification" for r in preparation_rows),
            incomplete=sum(r["phase"] == "verification" and not r["cost_complete"] for r in preparation_rows),
            **{
                k: fsum(r[k] or 0.0 for r in preparation_rows if r["phase"] == "verification")
                for k in ("cpu_s", "wall_s")
            },
            peak_mib=max((r["peak_mib"] or 0.0 for r in preparation_rows if r["phase"] == "verification"), default=0.0),
            private_mib=max(
                (r["private_mib"] or 0.0 for r in preparation_rows if r["phase"] == "verification"), default=0.0
            ),
        ),
        site_diagnostic=reference["summary"],
        known_cpu_s=collection["cpu_s"] + fsum(r["cpu_s"] or 0.0 for r in preparation_rows),
        wall_s_sum=collection["worker_wall_s"] + fsum(r["wall_s"] or 0.0 for r in preparation_rows),
        cost_complete=not collection["incomplete"] and all(r["cost_complete"] for r in preparation_rows),
    )
    return dict(workers=worker, sites=sites, preparation=preparation_rows), totals


def epochs(record, seed):
    """The B10 statistics, with actual directional substitutions counted at each update."""
    history = record["history"]
    contract = record["contract"]
    rotated = set(contract["rotated_sites"])
    result = []
    exposures = {}
    for epoch in range(1, 5):
        row = bridge_stage_cost.pair_epoch(history, epoch, "rotate", seed)
        entries = [r for r in history if r["epoch"] == epoch]
        counts = Counter()
        for item in entries:
            keys = item["examples"]
            site = keys[0]["key"][0]
            names = tuple(v["key"][1] for v in keys)
            axis = next((a for a in fit.PAIRS if fit.arms(a) == names), None)
            verify(axis is not None and all(v["key"][0] == site for v in keys), "B18 epoch direction slots")
            counts[axis] += 1
            exposures.setdefault(site, []).append(axis)
        row.update(
            years=row["days"] // 365,
            examples=sum(len(v["examples"]) for v in entries),
            **{f"{a}_stations": counts[a] for a in fit.PAIRS},
        )
        result.append(row)
    verify(
        set(exposures) == set(contract["years"])
        and sum(r["years"] for r in result) == contract["total_years"] == 9840
        and all(len(a) == 4 and set(a) == (set(fit.PAIRS) if s in rotated else {"slow"}) for s, a in exposures.items()),
        "B18 equal total exposure and rotation",
    )
    return result


def control_rows(control, seed):
    return [
        dict(
            seed=seed,
            comparison=name,
            reference_type=r["reference_type"],
            site=r["keys"][0][0],
            years=r["years"],
            arms=",".join(k[1] for k in r["keys"]),
            **{k: r[k] for k in ("max_abs", "discrete_equal", "norm", "update", "base_repeat", "cotangent_norm")},
            **{f"error_{k}": value for k, value in r["errors"].items()},
            **{f"{phase}_{k}": r[phase][k] for phase, k in product(("reference", "execution"), ("cpu_s", "wall_s"))},
        )
        for name, r in control["checks"].items()
    ]


def processes(folder, final, digest, proof):
    """One receipt per actual process. The last history already contains its resumed prefixes."""
    rows, record, path, stamp = [], final, folder, digest
    while True:
        verify(path.resolve() not in {Path(r["folder"]).resolve() for r in rows}, "B18 cyclic resume")
        bind(proof, path / "run.json", stamp)
        files = [p for p in path.rglob("*") if p.is_file()]
        rows.append(
            dict(
                folder=str(path.resolve()),
                report=stamp,
                completed=record.get("completed", 0),
                cpu=record["cpu"],
                git=record["git"],
                setup_cpu_s=record.get("setup_cpu_s"),
                entries=len(files),
                bytes=sum(p.stat().st_size for p in files),
                **measured(record),
                **build_cost(window_builds(record["builds"])),
            )
        )
        if not record.get("resume"):
            break
        link = record["resume"]
        path, stamp = Path(link["folder"]), link["report"]
        prior, _ = read(path / "run.json", proof, stamp)
        n = prior["completed"]
        verify(
            link["step"] == n < record["completed"]
            and prior["history"] == record["history"][:n]
            and all(prior[k] == record[k] for k in ("contract", "starting", "initial")),
            "B18 interrupted prefix identity",
        )
        record = prior
    rows.reverse()
    return rows


def add_run(rows, proof, history, record, folder, receipt, phase, seed, control_digest):
    if phase == "fit":
        bridge_stage_cost.add_epochs(rows, record, "rotate", seed, receipt, epochs(record, seed))
    else:
        bridge_stage_cost.append_run(rows, record, "rotate", seed, receipt)
    result = rows["runs"][-1]
    runs = processes(folder, record, receipt, proof)
    verify(len(runs) == result["resumed"] + 1, "B18 resumed process accounting")
    final = record["checkpoints"]["232" if phase == "fit" else "0"]
    result.update(
        phase=phase,
        git=record["git"],
        parameters=record["parameters"],
        control_report=control_digest,
        joint=record["contract"]["joint"],
        selection=record["contract"]["selection"],
        teacher=record["contract"]["teacher"],
        verification=record["contract"]["verification"],
        schedule=record["contract"]["schedule"],
        initial_weights=record["checkpoints"]["0"]["sha"],
        initial_optimizer=record["checkpoints"]["0"]["optimizer_sha"],
        final_weights=final["sha"],
        final_optimizer=final["optimizer_sha"],
        years=result["days"] // 365,
        rotated_sites=len(record["contract"]["rotated_sites"]),
        **{k: fsum(r[k] for r in runs) for k in ("build_cpu_s", "build_wall_s")},
        build_temp_bytes=max(r["build_temp_bytes"] for r in runs),
        final_entries=runs[-1]["entries"],
        final_bytes=runs[-1]["bytes"],
        retained_entries=sum(r["entries"] for r in runs),
        retained_bytes=sum(r["bytes"] for r in runs),
        setup_cpu_s=fsum(r["setup_cpu_s"] for r in runs) if all(r["setup_cpu_s"] is not None for r in runs) else None,
        core_hours=result["cpu_s"] / 3600,
    )
    history[f"{phase}/{seed}"] = runs


def collect(root, ident):
    rows, proof, history = dict(runs=[], epochs=[], checks=[]), {}, {}
    linkage = None
    for seed in fit.SEEDS:
        path = fit.location(root, "fit", seed)
        record = fit.verify_fit(root, path)
        receipt = sha(path / "run.json")
        contract = record["contract"]
        current = {k: contract[k] for k in ("selection", "teacher", "verification", "rotated_sites")}
        verify(linkage is None or current == linkage, "B18 both seeds share the sealed directional teacher")
        linkage = current
        control_path = fit.location(root, "control", seed)
        control, control_digest = read(control_path / "run.json", proof, contract["control_report"])
        verify(
            read_json(path / "complete.json") == dict(run=receipt, updates=232)
            and read_json(control_path / "complete.json") == dict(run=control_digest)
            and not (control_path / "failure.json").exists()
            and control["control"] is True
            and record["control"] is False
            and control["runtime"] == record["runtime"] == ident
            and control["starting"] == record["starting"]
            and control["initial"] == record["initial"]
            and control["source"] == record["source"]
            and control["contract"] == dict(contract, control=True, control_report=None)
            and contract["joint"] == fit.JOINT[seed],
            "B18 control and final fit identity",
        )
        bind(proof, root / fit.pair.BASE / "fit/joint" / str(seed) / "run.json", contract["joint"])
        add_run(rows, proof, history, control, control_path, control_digest, "control", seed, control_digest)
        add_run(rows, proof, history, record, path, receipt, "fit", seed, control_digest)
        rows["checks"].extend(control_rows(control, seed))
    verify(tuple(map(len, rows.values())) == (4, 8, 10), "B18 two-seed cost grid")
    prepared, totals = preparation(root, linkage, ident, proof)
    rows.update(prepared)
    return rows, proof, history, totals


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.output.resolve() == (args.root / fit.BASE / "cost").resolve()
        and not args.output.exists()
        and sha(plan.PLAN) == plan.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B18 budget scope",
    )
    source = scripts(SOURCES)
    rows, proof, history, teacher_totals = collect(args.root, ident)
    verify(
        source == scripts(SOURCES) and all(sha(Path(p)) == d for p, d in proof.items()),
        "B18 budget source or metadata changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: bridge_report.save(args.output / f"BRIDGE_DIRECTION_COST_{k.upper()}.tsv", v) for k, v in rows.items()}
    totals = dict(preparation=teacher_totals)
    for phase in ("control", "fit"):
        selected = [r for r in rows["runs"] if r["phase"] == phase]
        totals[phase] = dict(
            runs=len(selected),
            steps=sum(r["steps"] for r in selected),
            days=sum(r["days"] for r in selected),
            cpu_s=fsum(r["cpu_s"] for r in selected),
            wall_s=fsum(r["wall_s"] for r in selected),
            peak_mib=max(r["peak_mib"] for r in selected),
            build_cpu_s=fsum(r["build_cpu_s"] for r in selected),
        )
    totals["known_b18_cpu_s"] = teacher_totals["known_cpu_s"] + totals["control"]["cpu_s"] + totals["fit"]["cpu_s"]
    totals["cost_complete"] = teacher_totals["cost_complete"]
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=plan.PLAN_SHA,
        inputs=proof,
        processes=history,
        totals=totals,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(totals["known_b18_cpu_s"], files, flush=True)
    return record


if __name__ == "__main__":
    run(cli)
