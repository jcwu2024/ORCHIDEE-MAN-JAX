"""B5 封存训练账本。逐样本在线目标和训练成本独立于末步预测评分。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--objectives", nargs="+", choices=("water", "humidity", "both"), default=())
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import fmean, median
from types import SimpleNamespace

import numpy as np

from . import (
    batch_evidence,
    batch_features,
    batch_parents,
    bridge_objective,
    bridge_train,
    seed_summary,
    window_analysis,
    window_fit,
)
from . import (
    training_replay as replay,
)
from .bridge_trace import REPORTS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

TERMS = batch_features.TERMS
EXTRA = bridge_objective.TERMS
SEEDS = bridge_train.SEEDS
BASE = bridge_train.BASE
ROOT = Path("E:/ORCHIDEE-MAN-JAX")
SOURCES = tuple(
    dict.fromkeys(bridge_train.SOURCES + ("batch_evidence", "batch_features", "window_analysis", "bridge_cost"))
)


def record_times(record):
    for field in ("cpu_s", "wall_s", "peak_mib", "setup_cpu_s"):
        verify(isfinite(record[field]) and record[field] >= 0, f"invalid training process {field}")
    for build in record["builds"].values():
        for stage in ("lower", "compile"):
            for field in ("cpu_s", "wall_s"):
                x = build["build"][stage][field]
                verify(isfinite(x) and x >= 0, "invalid compilation timing")


def reduce_entries(entries, objective):
    """Example-weighted online losses; gradient and update norms are batch-weighted."""
    clean, extras, actual, extra_loss = [], [], [], []
    coefficients = (0.0, 0.0, 0.0) if objective == "historical" else bridge_objective.COEFFICIENTS[objective]
    for row in entries:
        old = []
        for sample in row["examples"]:
            if objective == "historical":
                window_fit.valid_example(sample, sample["key"], sample["years"])
                original = sample
                increment = 0.0
            else:
                original = bridge_train.checked_example(sample, sample["key"], sample["years"], objective)
                extra = sample["parts"][15:]
                extras.append(extra)
                increment = float(np.asarray(extra) @ coefficients)
            old.append(original)
            actual.append(sample["loss"])
            extra_loss.append(increment)
            for part in ("loading", "execution", "transfer"):
                for field in ("cpu_s", "wall_s"):
                    x = sample[part][field]
                    verify(isfinite(x) and x >= 0, "invalid per-example timing")
        verify(
            len(old) == 2
            and row["loss"] == float(np.mean([x["loss"] for x in row["examples"]]))
            and all(isfinite(row[k]) and row[k] >= 0 for k in ("norm", "update", "cpu_s", "wall_s")),
            "B5 batch loss, gradient or timing",
        )
        clean.append(dict(row, examples=old))
    stats = batch_features.epoch_values(clean)
    samples = [x for row in clean for x in row["examples"]]
    original_loss = stats.pop("loss")
    actual_loss, weighted_extra = fmean(actual), fmean(extra_loss)
    verify(
        np.isclose(actual_loss, original_loss + weighted_extra, rtol=1e-12, atol=1e-12),
        "B5 online objective decomposition",
    )
    values = [None] * len(EXTRA) if objective == "historical" else np.asarray(extras).mean(axis=0).tolist()
    updates = [r["update"] for r in entries]
    return dict(
        **stats,
        original_loss=original_loss,
        actual_loss=actual_loss,
        weighted_extra=weighted_extra,
        **dict(zip(EXTRA, values, strict=True)),
        water_loss=None if objective == "historical" else fmean(values[:2]),
        **{f"{k}_weighted": None if v is None else v * w for k, v, w in zip(EXTRA, values, coefficients, strict=True)},
        checked_examples=len(samples),
        invalid_examples=0,
        live_limit=window_fit.core.ATOL,
        **{f"{k}_weight": w for k, w in zip(EXTRA, coefficients, strict=True)},
        max_norm=max(r["norm"] for r in entries),
        median_norm=median(r["norm"] for r in entries),
        mean_update=fmean(updates),
        median_update=median(updates),
        max_update=max(updates),
        days=365 * stats["years"],
        zero_days=sum(int(x["stats"][4]) for x in samples),
        false_zero=sum(int(x["stats"][5]) for x in samples),
        missed_zero=sum(int(x["stats"][6]) for x in samples),
        **{
            f"{part}_{field}": fsum(x[part][field] for x in samples)
            for part in ("loading", "execution", "transfer")
            for field in ("cpu_s", "wall_s")
        },
    )


def schedule_contract(record, objective, seed):
    """Reconstruct the full source ordering and bind the complete fit or five-step control prefix."""
    contract = record["contract"]
    years = contract["years"]
    complete = objective != "control"
    steps = 1450 if complete else 5
    verify(
        record["task"] == "expanded"
        and record["variant"] == "m48"
        and record["mode"] == "extended"
        and record["network"] == dict(seed=seed, width=24, memory=48)
        and record["parameters"] == 34512
        and record["offset"] == 0
        and record["batch"] == 2
        and record["epochs"] == 10
        and record["rate"] == 0.00025
        and record["completed"] == len(record["history"]) == contract["updates"] == steps
        and len(years) == 58
        and Counter(years.values()) == {6: 50, 24: 8}
        and set(record["components"]) == set(TERMS + (EXTRA if objective != "historical" else ()))
        and tuple(record["components"]) == TERMS + (EXTRA if objective != "historical" else ())
        and contract["seed"] == seed,
        "registered B5 training size",
    )
    tasks = batch_parents.schedule(list(years), seed, 10)[:steps]
    verify(batch_parents.digest(tasks) == contract["schedule"], "B5 schedule digest")
    for i, (row, (epoch, keys)) in enumerate(zip(record["history"], tasks, strict=True), 1):
        verify(
            row["step"] == i
            and row["epoch"] == epoch
            and [v["key"] for v in row["examples"]] == [list(k) for k in keys]
            and all(v["years"] == years[v["key"][0]] for v in row["examples"]),
            "B5 example order or duration",
        )
    return tasks


def summarize(record, objective, seed):
    schedule_contract(record, objective, seed)
    grouped = defaultdict(list)
    for row in record["history"]:
        grouped[row["epoch"]].append(row)
    full = objective != "control"
    verify(tuple(grouped) == (tuple(range(1, 11)) if full else (1,)), "B5 epoch count")
    epochs = []
    for epoch, entries in grouped.items():
        values = reduce_entries(entries, objective)
        expected = (145, 290, 2460) if full else (5, 10, record["contract"]["total_years"])
        verify((values["updates"], values["examples"], values["years"]) == expected, "B5 per-epoch denominator")
        epochs.append(dict(epoch=epoch, complete_epoch=full, **values))
    total = reduce_entries(record["history"], objective)
    bill = window_analysis.costs(record)
    verify(
        total["years"] == bill["years"] == record["contract"]["total_years"]
        and total["updates"] == bill["steps"]
        and total["examples"] == bill["examples"]
        and total["clipped"] == sum(r["clipped"] for r in bill["by_batch"].values())
        and all(
            np.isclose(r["actual_loss"], bill["epoch_loss"][str(r["epoch"])], rtol=1e-12, atol=1e-12) for r in epochs
        ),
        "B5 training accounting mismatch",
    )
    return total, epochs


def bind_pair(old, record, objective):
    """The baseline, replay prefix and new fits all use the same initialization and inputs."""
    for field in (
        "variant",
        "network",
        "roster",
        "starting",
        "initial",
        "pretrained",
        "parent_path",
        "physics",
        "runtime",
        "arms",
    ):
        verify(old[field] == record[field], f"B5 changed training {field}")
    for field in ("inputs", "catalog", "years", "seed", "batch", "rate", "epochs", "normalization_years"):
        verify(old["contract"][field] == record["contract"][field], f"B5 changed contract {field}")
    if objective != "control":
        for field in ("schedule", "updates", "total_years"):
            verify(old["contract"][field] == record["contract"][field], f"B5 changed exposure {field}")
    verify(
        record["objective"] == objective
        and tuple(record["contract"]["coefficients"]) == bridge_objective.COEFFICIENTS[objective],
        "B5 objective coefficients",
    )


def add_proof(proof, folder, digest):
    key = str(Path(folder).resolve())
    verify(proof.setdefault(key, digest) == digest, "different sealed training report")
    return digest


def pretraining_proof(record, proof):
    folder = Path(record["pretrained"])
    meta = replay.read(folder / "run.json")
    start = record["starting"]
    digest = replay.file_sha(folder / "run.json")
    verify(
        digest == start["report"]
        and meta["completed"] == start["step"] == 2900
        and replay.read(folder / "complete.json") == dict(run=digest, updates=2900)
        and meta["roster"] == record["roster"]
        and meta["network"] == record["network"]
        and record["initial"]["sha"] == start["weights"],
        "B5 conditional pretrained proof",
    )
    ck = meta["checkpoints"]["2900"]
    verify(replay.file_sha(folder / ck["file"]) == ck["sha"] == start["weights"], "changed conditional weights")
    add_proof(proof, folder, digest)


def process_rows(record, folder, allowed, proof):
    """Retain each process and prefix proof; optimizer history counts updates only once."""
    runs = []
    current, path = record, folder
    while True:
        record_times(current)
        digest = replay.file_sha(path / "run.json")
        runs.append((current, path, digest))
        if "resume" not in current:
            break
        link = current["resume"]
        path = Path(link["folder"]).resolve()
        verify(
            path.is_relative_to(allowed.resolve()) and path not in [p.resolve() for _, p, _ in runs], "B5 resume folder"
        )
        previous = replay.read(path / "run.json")
        verify(
            replay.file_sha(path / "run.json") == link["report"]
            and previous["objective"] == current["objective"]
            and previous["source"] == current["source"]
            and previous["completed"] == link["step"]
            and previous["cpu_s"] == link["cpu_s"]
            and previous["wall_s"] == link["wall_s"],
            "B5 resumed process receipt",
        )
        current = previous
    cost = batch_evidence.process_costs(record, proof)
    rows = []
    for i, (r, path, digest) in enumerate(reversed(runs), 1):
        prefix = i != len(runs)
        rows.append(
            dict(
                process=i,
                prefix=prefix,
                report=digest,
                completed=r["completed"],
                cpu=r["cpu"],
                git=r["git"],
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                peak_mib=r["peak_mib"],
                setup_cpu_s=r["setup_cpu_s"],
            )
        )
    verify(cost["prefix_processes"] == len(rows) - 1, "B5 resume accounting")
    cost["setup_cpu_s"] = fsum(r["setup_cpu_s"] for r in rows)
    return cost, rows


def control_fields(meta):
    if "comparison" not in meta:
        return dict(control_values=None, control_max_abs=None, control_state_values=None, control_state_max_abs=None)
    steps = meta["comparison"]["rows"]
    states = meta["comparison"]["checkpoints"]
    return dict(
        control_values=sum(r["count"] for r in steps),
        control_max_abs=max(r["max_abs"] for r in steps),
        control_state_values=sum(r["count"] for r in states.values()),
        control_state_max_abs=max(r["max_abs"] for r in states.values()),
    )


def add_fit(root, rows, meta, folder, objective, seed, proof):
    digest = add_proof(proof, folder, replay.file_sha(folder / "run.json"))
    pretraining_proof(meta, proof)
    # Verify optimizer count and terminal weights using the original archive reader.
    batch_parents.restore(folder, meta, meta["completed"])
    total, epochs = summarize(meta, objective, seed)
    allowed = root / (bridge_train.batch.BASE if objective == "historical" else BASE)
    cost, processes = process_rows(meta, folder, allowed, proof)
    category = "historical" if objective == "historical" else "control" if objective == "control" else "new"
    header = dict(category=category, objective=objective, seed=seed)
    ck = meta["checkpoints"][str(meta["completed"])]
    rows["runs"].append(
        dict(
            **header,
            report=digest,
            pretraining_report=meta["starting"]["report"],
            pretraining_weights=meta["starting"]["weights"],
            initial_optimizer=meta["initial"]["optimizer_sha"],
            final_weights=ck["sha"],
            final_optimizer=ck["optimizer_sha"],
            schedule=meta["contract"]["schedule"],
            controls=meta["contract"].get("zero_weight_control"),
            parameters=meta["parameters"],
            git=meta["git"],
            cpu=meta["cpu"],
            **control_fields(meta),
            **total,
            **cost,
            core_hours=cost["training_cpu_s"] / 3600,
        )
    )
    rows["epochs"].extend(dict(**header, **r) for r in epochs)
    rows["processes"].extend(dict(**header, **r) for r in processes)


def totals(runs):
    """Do not combine already spent historical work, controls and new fit budgets."""
    groups = defaultdict(list)
    for r in runs:
        groups[r["category"], r["objective"]].append(r)
    new = [r for r in runs if r["category"] == "new"]
    if len({r["objective"] for r in new}) > 1:
        groups["new", "all_selected"] = new
    out = []
    for (category, objective), data in groups.items():
        out.append(
            dict(
                category=category,
                objective=objective,
                fits=len(data),
                **{k: sum(r[k] for r in data) for k in ("updates", "examples", "years", "clipped", "prefix_processes")},
                **{
                    k: fsum(r[k] for r in data)
                    for k in (
                        "training_cpu_s",
                        "training_wall_s",
                        "core_hours",
                        "build_cpu_s",
                        "build_wall_s",
                        "setup_cpu_s",
                    )
                },
                max_peak_mib=max(r["training_peak_mib"] for r in data),
            )
        )
    return out


def run(args):
    start, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve() and not args.output.exists(), "B5 root or new output directory")
    verify(len(set(args.objectives)) == len(args.objectives), "duplicate objective")
    runtime_args = SimpleNamespace(root=args.root, cpu=args.cpu, cache=Path("tmp/bridge_cost/cache"))
    proc, ident = runtime(runtime_args)
    ids, worktree = identity(args), worktree_identity()
    batch_parents.check_runtime(args, ids)
    source = scripts(SOURCES)
    rows, proof = defaultdict(list), {}
    for seed in SEEDS:
        spec, tasks, _, _, historical = bridge_train.definition(args.root, seed, "control")
        old_path = bridge_train.historical(args.root, seed)
        verify(replay.file_sha(old_path / "run.json") == REPORTS["extended", seed], "B5 baseline report")
        add_fit(args.root, rows, historical, old_path, "historical", seed, proof)
        control_path = bridge_train.control_folder(args.root, seed)
        control, report = bridge_train.sealed(control_path, spec, tasks)
        bind_pair(historical, control, "control")
        verify(
            control["comparison"] == bridge_train.compare_control(control, historical, tasks, control_path, old_path),
            "B5 zero-weight control proof",
        )
        add_fit(args.root, rows, control, control_path, "control", seed, proof)
        verify(replay.file_sha(control_path / "run.json") == report, "changed B5 zero-weight control")
        for objective in args.objectives:
            folder = args.root / BASE / "fit" / objective / str(seed)
            record = bridge_train.verify_fit(args.root, folder)
            bind_pair(historical, record, objective)
            verify(record["contract"]["zero_weight_control"] == report, "wrong B5 control parent")
            add_fit(args.root, rows, record, folder, objective, seed, proof)
            verify(proc.memory_info().peak_wset / 2**20 <= 1536, "B5 ledger memory limit")
        verify(proc.memory_info().peak_wset / 2**20 <= 1536, "B5 ledger memory limit")
    rows["totals"] = totals(rows["runs"])
    verify(
        len(rows["runs"]) == 4 + 2 * len(args.objectives)
        and len(rows["epochs"]) == 22 + 20 * len(args.objectives)
        and len(rows["processes"]) >= len(rows["runs"]),
        "B5 ledger denominator",
    )
    verify(
        source == scripts(SOURCES)
        and all(replay.file_sha(Path(path) / "run.json") == digest for path, digest in proof.items()),
        "changed B5 training ledger source or receipt",
    )
    tables = seed_summary.scale.export(
        args.output, {f"BRIDGE_COST_{name.upper()}": data for name, data in rows.items()}
    )
    record = dict(
        **ids,
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=bridge_train.PLAN_SHA,
        objectives=list(args.objectives),
        proof=proof,
        counts={k: len(v) for k, v in rows.items()},
        loss_definition="逐样本在线损失等权，包含更新期间的不同权重；末步自主预测另行评分。历史新增损失缺失。控制仅一轮前五批。",
        cost_definition="各训练进程已记录的 CPU 秒相加，包括有收据的恢复前缀。样本与编译耗时为总耗时内的部分。未入任何收据的中断尾部计算无法核算。未计预训练、评估和过程诊断。",
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] <= 1536, "B5 ledger memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=replay.file_sha(args.output / "run.json"), **tables))
    print(record["counts"], record["cpu_s"], record["peak_mib"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
