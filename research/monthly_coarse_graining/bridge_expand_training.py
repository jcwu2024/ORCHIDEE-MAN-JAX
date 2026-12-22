"""B15a/b read-only teacher attempts, training controls, exposure and resource accounting."""

import argparse
from collections import Counter
from math import fsum, isclose
from pathlib import Path
from statistics import fmean, median
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
PHASES = ("teacher", "fit")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import os

    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import batch_evidence, bridge_report
from . import bridge_expand as study
from . import bridge_expand_reference as reference
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
ARMS = reference.labels.ARMS
COST = ("cpu_s", "wall_s", "peak_mib", "bytes", "entries")
TIME = ("cpu_s", "wall_s")


def output_path(root, phase):
    verify(phase in PHASES, "B15 budget phase")
    return root / study.STUDY / "budget" / phase


def source_ids(phase):
    verify(phase in PHASES, "B15 budget source phase")
    if phase == "teacher":
        names = (*study.SOURCES, *reference.SOURCES)
    else:
        from . import bridge_expand_fit as fit

        names = (*fit.SOURCES, "batch_evidence", "bridge_trace")
    return scripts(tuple(dict.fromkeys((*names, "bridge_report", "bridge_expand_training"))))


def bind(proof, path, digest):
    key = str(Path(path).resolve())
    verify(proof.setdefault(key, digest) == digest, "B15 budget conflicting input receipt")


def gate_fields(prefix, gate):
    return {
        f"{prefix}_{k}": gate[k] for k in ("pass_all", "field_count", "samples", "mismatch", "max_abs") if k in gate
    }


def stage_costs(trial):
    """Reproduce the supervisor's cost totals before projecting its stage ledger."""
    stages = trial["stages"]
    inventory = trial["files"]
    expected = dict(
        cpu_s=sum(r.get("cpu_s", 0.0) for r in stages),
        wall_s=sum(r.get("wall_s", 0.0) for r in stages),
        peak_mib=max((r.get("peak_mib", 0.0) for r in stages), default=0.0),
        bytes=sum(r["bytes"] for r in inventory.values()),
        entries=len(inventory),
    )
    verify(
        trial["cost"] == expected
        and trial["cost_complete"]
        == (bool(stages) and all(r.get("returncode", 0) == 0 and r["stage"] != "interrupted" for r in stages)),
        "changed B15 teacher accounting",
    )
    result = {}
    for stage in stages:
        name = stage["stage"].replace("-", "_")
        for k in ("status", "reason", "cpu_s", "wall_s", "peak_mib", "returncode"):
            if k in stage:
                result[f"{name}_{k}"] = stage[k]
    return result


def label_journal(attempt, site, evidence, proof):
    """Read only the journal bound by the attempt. Unreadable or absent journals remain explicit."""
    state = evidence.get("result", evidence.get("journal", {}))
    digest = state.get("run", evidence.get("journal_sha256"))
    error = evidence.get("journal_error") or state.get("journal_error")
    if digest is None:
        return {}, None, error
    path = attempt / "labels" / site / "run.json"
    bind(proof, path, digest)
    if error:
        return {}, digest, error
    journal = read_json(path, digest)
    verify(
        {k: v["status"] for k, v in journal["arm_status"].items()} == evidence["arm_status"]
        and {k: v["sha"] for k, v in journal["arms"].items()} == state["arms"],
        "sealed B15 label journal changed",
    )
    return journal, digest, None


def teacher_attempt(slot, trial, digest, attempt, physical_sha, journal, journal_sha, journal_error):
    """One cost row and five arm rows per attempt, including all nominal absences."""
    number = trial["attempt"]
    final = number == slot["attempts"][-1]["attempt"]
    check = trial["checks"]
    evidence = check.get("label_evidence", {})
    physical = (check.get("control") or {}).get("pass_all", False)
    selected = str(slot.get("physical_attempt", "")).endswith("/" + attempt.name)
    if selected:
        verify(physical_sha == slot["physical_receipt"], "B15 retained physical attempt")
    statuses = dict.fromkeys(ARMS, "not_attempted") | evidence.get("arm_status", {})
    verify(
        set(statuses) == set(ARMS)
        and all(s in reference.labels.ARM_STATUSES for s in statuses.values())
        and (not final or statuses == slot["arm_status"]),
        "B15 attempt arm denominator",
    )
    row = dict(
        site=slot["site"],
        rank=slot["rank"],
        attempt=number,
        final_attempt=final,
        status=trial["status"],
        reason=trial["reason"],
        site_status=slot["status"],
        site_reason=slot["reason"],
        site_physical_verified=slot["physical_verified"],
        physical_retained=selected,
        physical_verified=physical_sha is not None,
        physical_controls_passed=physical,
        training_admitted=trial["status"] == "admitted",
        cost_complete=trial["cost_complete"],
        attempt_receipt=digest,
        site_receipt=slot["receipt_sha256"],
        physical_receipt=physical_sha,
        site_physical_receipt=slot.get("physical_receipt"),
        label_receipt=evidence.get("receipt"),
        journal=journal_sha,
        journal_error=journal_error,
        **trial["cost"],
        **stage_costs(trial),
        **{f"arms_{s}": sum(v == s for v in statuses.values()) for s in reference.labels.ARM_STATUSES},
    )
    for stage in ("weather", "case"):
        row.update(gate_fields(stage, check.get(stage, {})))
    control = check.get("control", {})
    row.update(
        control_pass=control.get("pass_all"),
        control_last_clock=control.get("last_clock"),
        control_daily=control.get("daily"),
        control_final=control.get("final"),
        control_zero_mismatch=control.get("zero_gpp_gate", {}).get("mismatch"),
        **gate_fields("control_prefix", control.get("prefix", {})),
        **{f"control_closure_{k}": v for k, v in control.get("closure", {}).items()},
    )
    if final:
        row.update({f"site_{k}": slot["cost"][k] for k in COST}, site_cost_complete=slot["cost_complete"])
    if "build" in journal:
        row.update(
            {
                f"label_{stage}_{k}": journal["build"][stage][k]
                for stage, k in (("lower", "cpu_s"), ("lower", "wall_s"), ("compile", "cpu_s"), ("compile", "wall_s"))
            }
        )
        row["label_build_temp_bytes"] = journal["build"]["temp_bytes"]
    training = journal.get("training_readback", {})
    arms = []
    for arm in ARMS:
        info = journal.get("arm_status", {}).get(arm, {})
        entry = journal.get("arms", {}).get(arm, {})
        prefix = entry.get("prefix", info.get("prefix", {}))
        base = entry.get("base_control", {})
        item = dict(
            site=slot["site"],
            rank=slot["rank"],
            attempt=number,
            final_attempt=final,
            arm=arm,
            status=statuses[arm],
            site_status=slot["status"],
            attempt_status=trial["status"],
            training_admitted=trial["status"] == "admitted" and statuses[arm] == "admitted",
            reason=info.get("reason"),
            stage=info.get("stage"),
            journal=journal_sha,
            journal_error=journal_error,
            attempt_receipt=digest,
            label=entry.get("sha"),
            last_clock=entry.get("last_clock"),
            **{k: info[k] for k in ("cpu_s", "wall_s", "peak_mib") if k in info},
            **gate_fields("prefix", prefix),
            **gate_fields("prefix_discrete", prefix.get("gates", {})),
            prefix_daily=prefix.get("source", {}).get("daily"),
            **gate_fields("base_control", base),
            base_control_zero_mismatch=base.get("zero_gpp", {}).get("mismatch"),
            exact_daily_readback=entry.get("readback", {}).get("all_exact"),
            readback_fields=entry.get("readback", {}).get("fields"),
            exact_training_reader=training.get("exact_original_reader"),
            training_readback_days=",".join(map(str, training.get("days", []))),
            **{f"closure_{k}": v for k, v in entry.get("closure", info.get("closure", {})).items()},
            **{f"simulation_{k}": info["timing"][k] for k in TIME if k in info.get("timing", {})},
        )
        arms.append(item)
    return row, arms


def teacher(root):
    folder = root / study.OUTPUT
    plan, selection, candidates = study.plan_contract(folder)
    summary, digest = reference.load_sealed(folder, "expand-reference")
    verify(
        summary == reference.summary(folder, candidates, selection, rehash=False)
        and summary["denominator"] == len(candidates) == study.COUNT
        and [r["site"] for r in summary["rows"]] == plan["order"],
        "B15 finalized teacher roster",
    )
    # The cost report is valid even when fewer than four sites pass the training gates.
    proof = {}
    bind(proof, folder / "selection.json", selection)
    bind(proof, folder / "expand-reference.json", digest)
    rows, arms = [], []
    for candidate, slot in zip(candidates, summary["rows"], strict=True):
        bind(proof, folder / "sites" / slot["site"] / "site.json", slot["receipt_sha256"])
        for entry in slot["attempts"]:
            attempt = reference.attempt_path(folder, candidate, entry["attempt"])
            trial, receipt = reference.load_sealed(attempt, "attempt")
            verify(reference.base.attempt_entry(trial, receipt) == entry, "B15 site attempt receipt")
            bind(proof, attempt / "attempt.json", receipt)
            _, start_sha = reference.load_sealed(attempt, "start")
            bind(proof, attempt / "start.json", start_sha)
            physical_sha = None
            if (attempt / "physical-complete.json").exists():
                _, physical_sha = reference.load_sealed(attempt, "physical")
                bind(proof, attempt / "physical.json", physical_sha)
            evidence = trial["checks"].get("label_evidence", {})
            if evidence.get("receipt"):
                bind(proof, attempt / "labels-result.json", evidence["receipt"])
            journal, journal_sha, journal_error = label_journal(attempt, slot["site"], evidence, proof)
            row, values = teacher_attempt(
                slot, trial, receipt, attempt, physical_sha, journal, journal_sha, journal_error
            )
            rows.append(row)
            arms.extend(values)
    costs = {
        k: max(r[k] for r in rows)
        if k == "peak_mib"
        else sum(r[k] for r in rows)
        if k in ("bytes", "entries")
        else fsum(r[k] for r in rows)
        for k in COST
    }
    verify(
        all(isclose(costs[k], summary["costs"][k], rel_tol=1e-12, abs_tol=1e-12) for k in COST)
        and len(arms) == len(rows) * len(ARMS)
        and sum(r["final_attempt"] for r in rows) == study.COUNT
        and Counter(r["status"] for r in arms if r["final_attempt"]) == Counter(summary["arm_counts"]),
        "B15 teacher attempt totals",
    )
    overview = {
        k: summary[k]
        for k in (
            "denominator",
            "counts",
            "admitted_arms",
            "planned_arms",
            "physical_verified",
            "arm_counts",
            "cost_complete",
            "costs",
        )
    }
    overview.update(selection=selection, reference=digest, attempts=len(rows))
    return dict(teacher=rows, arms=arms), proof, overview


def epoch_rows(record, mode, seed):
    """Summarize the final saved history once; its resumed prefixes are already included."""
    history, years = record["history"], record["contract"]["years"]
    verify(len(history) == record["completed"] - record.get("offset", 0), "B15 history coverage")
    expected = Counter((site, arm) for site in years for arm in record["arms"])
    full = mode in ("historical", "fit")
    rows = []
    for epoch in sorted({r["epoch"] for r in history}):
        updates = [r for r in history if r["epoch"] == epoch]
        samples = [e for r in updates for e in r["examples"]]
        counts = Counter(e["years"] for e in samples)
        verify(
            all(e["years"] == years[e["key"][0]] for e in samples)
            and set(counts) <= {6, 24}
            and (not full or Counter(tuple(e["key"]) for e in samples) == expected),
            "B15 exact epoch exposure",
        )
        row = dict(
            mode=mode,
            seed=seed,
            epoch=epoch,
            full_epoch=full,
            updates=len(updates),
            examples=len(samples),
            stations=len({e["key"][0] for e in samples}),
            six_year_examples=counts[6],
            long_examples=counts[24],
            years=sum(e["years"] for e in samples),
            days=365 * sum(e["years"] for e in samples),
            loss=fmean(r["loss"] for r in updates),
            carbon_loss=fmean(fmean(e["parts"][:5]) for e in samples),
            auxiliary_loss=fmean(fmean(e["parts"][5:]) for e in samples),
            grad_median=median(r["norm"] for r in updates),
            grad_max=max(r["norm"] for r in updates),
            clipped=sum(r["norm"] > 1 for r in updates),
            update_median=median(r["update"] for r in updates),
            update_max=max(r["update"] for r in updates),
            max_carbon_closure=max(e["stats"][7] for e in samples),
            **{k: fsum(r[k] for r in updates) for k in TIME},
        )
        for part in ("loading", "execution", "transfer"):
            for k in TIME:
                row[f"{part}_{k}"] = fsum(e[part][k] for e in samples)
        rows.append(row)
    verify(
        sum(r["updates"] for r in rows) == len(history)
        and sum(r["years"] for r in rows) == record["contract"]["total_years"]
        and (not full or len(rows) == record["epochs"] == 10),
        "B15 total exposure",
    )
    return rows


def inventory(folder):
    files = [p for p in folder.rglob("*") if p.is_file()]
    return dict(entries=len(files), bytes=sum(p.stat().st_size for p in files))


def process_account(record, folder, digest):
    """Reuse the original authenticated prefix accounting; record each retained process separately."""
    proof = {str(folder.resolve()): digest}
    totals = batch_evidence.process_costs(record, proof)
    segments = []
    for name, receipt in proof.items():
        path = Path(name)
        row = record if path.resolve() == folder.resolve() else read_json(path / "run.json", receipt)
        builds = row["builds"]
        segments.append(
            dict(
                folder=name,
                report=receipt,
                completed=row["completed"],
                cpu=row["cpu"],
                git=row["git"],
                setup_cpu_s=row.get("setup_cpu_s"),
                **{k: row[k] for k in ("cpu_s", "wall_s", "peak_mib")},
                temporary_bytes=max((v["build"]["temp_bytes"] for v in builds.values()), default=0),
                **inventory(path),
            )
        )
    segments.reverse()
    totals.update(
        setup_cpu_s=fsum(r["setup_cpu_s"] for r in segments)
        if all(r["setup_cpu_s"] is not None for r in segments)
        else None,
        final_entries=segments[-1]["entries"],
        final_bytes=segments[-1]["bytes"],
        retained_entries=sum(r["entries"] for r in segments),
        retained_bytes=sum(r["bytes"] for r in segments),
        max_build_temporary_bytes=max(r["temporary_bytes"] for r in segments),
    )
    return totals, segments


def add_run(data, proof, processes, mode, seed, record, folder, receipt):
    epochs = epoch_rows(record, mode, seed)
    totals, segments = process_account(record, folder, receipt)
    for segment in segments:
        bind(proof, Path(segment["folder"]) / "run.json", segment["report"])
    completed = record["checkpoints"][str(record["completed"])]
    row = dict(
        mode=mode,
        seed=seed,
        report=receipt,
        git=record["git"],
        cpu=record["cpu"],
        parameters=record["parameters"],
        pretraining=record["starting"]["report"],
        initial_weights=record["initial"]["sha"],
        initial_optimizer=record["initial"]["optimizer_sha"],
        final_weights=completed["sha"],
        final_optimizer=completed["optimizer_sha"],
        schedule=record["contract"]["schedule"],
        reference=record["contract"].get("expansion"),
        zero_control=record["contract"].get("zero_control"),
        pilot=record["contract"].get("pilot"),
        **{k: sum(r[k] for r in epochs) for k in ("updates", "examples", "years", "days", "clipped")},
        update_cpu_s=fsum(r["cpu_s"] for r in epochs),
        update_wall_s=fsum(r["wall_s"] for r in epochs),
        **totals,
        core_hours=totals["training_cpu_s"] / 3600,
    )
    data["runs"].append(row)
    data["epochs"].extend(epochs)
    processes[f"{mode}/{seed}"] = segments


def check_rows(control, pilot, seed):
    """Use the already validated saved control and genuine-label pilot comparisons."""
    result = []
    comparison = control["comparison"]
    for step, row in enumerate(comparison["rows"], 1):
        result.append(dict(mode="control", seed=seed, check="historical_update", step=step, **row))
    for step, row in comparison["checkpoints"].items():
        result.append(dict(mode="control", seed=seed, check="historical_checkpoint", step=int(step), **row))
    site = pilot["history"][0]["examples"][1]["key"][0]
    for arm, row in pilot["prefix"].items():
        result.append(dict(mode="pilot", seed=seed, check="new_label_prefix", site=site, arm=arm, **row))
    for name, row in pilot["repeat"].items():
        step = pilot["history"][0]
        result.append(
            dict(
                mode="pilot",
                seed=seed,
                check=f"repeated_{name}",
                site=site,
                step=1,
                gradient_norm=step["norm"],
                update_norm=step["update"],
                **row,
            )
        )
    return result


def saved(path, receipt, steps):
    record = read_json(path / "run.json", receipt)
    verify(
        record["completed"] == steps
        and read_json(path / "complete.json") == dict(run=receipt, updates=steps)
        and not (path / "failure.json").exists(),
        "B15 saved fit receipt",
    )
    return record


def fits(root, ident):
    from . import bridge_expand_fit as fit
    from .bridge_trace import REPORTS

    data = dict(runs=[], epochs=[], checks=[])
    proof, processes = {}, {}
    expansions = set()
    for seed in study.SEEDS:
        path = fit.folder(root, "fit", seed)
        final = fit.verify_fit(root, path)
        receipt = sha(path / "run.json")
        verify(read_json(path / "complete.json") == dict(run=receipt, updates=1450), "B15 final fit seal")
        contract = final["contract"]
        expanded = contract["expansion"]
        expansions.add(expanded)
        historical_path = fit.paired.historical(root, seed)
        control_path = fit.folder(root, "control", seed)
        pilot_path = fit.folder(root, "pilot", seed)
        old = saved(historical_path, REPORTS["extended", seed], 1450)
        control = saved(control_path, contract["zero_control"], 5)
        pilot = saved(pilot_path, contract["pilot"], 1)
        verify(
            contract["original_fit"] == REPORTS["extended", seed]
            and final["phase"] == "fit"
            and control["phase"] == "control"
            and pilot["phase"] == "pilot"
            and final["runtime"] == old["runtime"] == control["runtime"] == pilot["runtime"] == ident
            and all(
                r["starting"] == old["starting"] and r["initial"] == old["initial"] for r in (final, control, pilot)
            )
            and control["contract"]["original_fit"] == pilot["contract"]["original_fit"] == contract["original_fit"]
            and pilot["contract"]["zero_control"] == contract["zero_control"]
            and pilot["contract"]["expansion"] == expanded
            and final["contract"]["schedule"] == old["contract"]["schedule"],
            "B15 historical, control, pilot or final linkage",
        )
        for mode, r, folder, stamp in (
            ("historical", old, historical_path, REPORTS["extended", seed]),
            ("control", control, control_path, contract["zero_control"]),
            ("pilot", pilot, pilot_path, contract["pilot"]),
            ("fit", final, path, receipt),
        ):
            add_run(data, proof, processes, mode, seed, r, folder, stamp)
        data["checks"].extend(check_rows(control, pilot, seed))
        verify(
            sum(r["years"] for r in data["epochs"] if r["mode"] == "historical" and r["seed"] == seed) == 24600
            and final["contract"]["total_years"]
            == 24600 + 900 * (sum(v == 24 for v in contract["years"].values()) - 8),
            "B15 matched training years",
        )
    verify(len(expansions) == 1 and len(data["runs"]) == 8, "B15 two-seed budget coverage")
    expansion = expansions.pop()
    bind(proof, root / study.OUTPUT / "expand-reference.json", expansion)
    totals = {}
    for mode in ("historical", "control", "pilot", "fit"):
        records = [r for r in data["runs"] if r["mode"] == mode]
        totals[mode] = dict(
            runs=len(records),
            **{
                k: sum(r[k] for r in records)
                for k in ("updates", "examples", "years", "days", "clipped", "retained_entries", "retained_bytes")
            },
            **{
                k: fsum(r[k] for r in records)
                for k in ("training_cpu_s", "training_wall_s", "build_cpu_s", "build_wall_s")
            },
            peak_mib=max(r["training_peak_mib"] for r in records),
        )
    overview = dict(reference=expansion, processes=processes, totals=totals)
    return data, proof, overview


def run(args):
    import os

    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.output.resolve() == output_path(args.root, args.phase).resolve()
        and not args.output.exists()
        and sha(study.PLAN) == study.PROTOCOL
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B15 budget scope and numeric environment",
    )
    source = source_ids(args.phase)
    rows, proof, overview = teacher(args.root) if args.phase == "teacher" else fits(args.root, ident)
    verify(
        source == source_ids(args.phase) and all(sha(Path(path)) == digest for path, digest in proof.items()),
        "B15 budget source or input receipt changed",
    )
    args.output.mkdir(exist_ok=False, parents=True)
    files = {
        key: bridge_report.save(args.output / f"BRIDGE_EXPAND_COST_{key.upper()}.tsv", values)
        for key, values in rows.items()
    }
    record = dict(
        **identity(args),
        phase=args.phase,
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=study.PROTOCOL,
        inputs=proof,
        overview=overview,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(args.phase, files, record["cpu_s"], record["wall_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
