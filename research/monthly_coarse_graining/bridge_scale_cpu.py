"""Independent comparison of a returned Linux training run with the native Windows B15 history."""

import argparse
import os
import re
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_report as report
from . import bridge_scale_remote as remote
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

bundle, expand, replay = remote.bundle, remote.expand, remote.replay
BASE = expand.study.STUDY.parent / "scale/compute"
COMMIT = "a9421809d163963875181d9705ad7864b2052c10"
SEAL = "0aca7274375558003c8b8a9339202f24ba9c5c214e99dc56abc3025578188ab3"


def tags(a, b):
    return {k: b[k] - a[k] for k in ("loss", "norm", "update")}


def compare_histories(left, right, tasks):
    records = []
    for i, (a, b, task) in enumerate(zip(left["history"][: len(tasks)], right["history"], tasks, strict=True), 1):
        expand.window_fit.check_row(b, i, task, right["contract"], None)
        check = remote.compare_row(a, b)
        if i in bundle.REFERENCE_STEPS:
            verify(b["reference_comparison"] == check, "changed online comparison")
        distinct = sum(v["fields"]["counts"]["mismatch"] for v in check["examples"])
        records.append(
            dict(
                step=i,
                epoch=task[0],
                count=check["count"],
                mismatch=check["mismatch"],
                discrete=distinct,
                max_abs=check["max_abs"],
                loss=a["loss"],
                remote_loss=b["loss"],
                **{"delta_" + k: v for k, v in tags(a, b).items()},
                native_cpu_s=a["cpu_s"],
                cluster_cpu_s=b["cpu_s"],
                native_wall_s=a["wall_s"],
                cluster_wall_s=b["wall_s"],
                native_loading_s=sum(v["loading"]["wall_s"] for v in a["examples"]),
                cluster_loading_s=sum(v["loading"]["wall_s"] for v in b["examples"]),
                native_execution_s=sum(v["execution"]["wall_s"] for v in a["examples"]),
                cluster_execution_s=sum(v["execution"]["wall_s"] for v in b["examples"]),
            )
        )
    return records


def checkpoint_rows(native, other, left, right):
    rows = []
    for s in sorted(map(int, right["checkpoints"])):
        a, b = (expand.parents.restore(path, record, s) for path, record in ((native, left), (other, right)))
        for key, x, y in zip(("weights", "normalization", "Adam"), a, b, strict=True):
            check = replay.compare_tree(x, y)
            verify(key != "normalization" or check["max_abs"] == 0, "normalization must be unchanged")
            verify(s != 0 or check["max_abs"] == 0, "initial state changed")
            rows.append(dict(step=s, part=key, **check))
    return rows


def diagnostics(history, checkpoints):
    def summarize(rows):
        return dict(
            count=sum(v["count"] for v in rows),
            mismatch=sum(v["mismatch"] for v in rows),
            max_abs=max(v["max_abs"] for v in rows),
            first_over=next((v["step"] for v in rows if v["mismatch"]), None),
        )

    steps, states = map(summarize, (history, checkpoints))
    prefix = summarize([r for r in history + checkpoints if r["step"] <= 5])
    last = history[-1]["step"]
    final = {r["part"]: r["max_abs"] for r in checkpoints if r["step"] == last}
    verify(len(history) >= 5 and set(final) == {"weights", "Adam", "normalization"}, "complete diagnostic scope")
    return dict(
        steps=steps,
        states=states,
        prefix=prefix,
        final=final,
        prefix_ok=prefix["mismatch"] == 0,
        all_ok=steps["mismatch"] == states["mismatch"] == 0,
        discrete=sum(t["discrete"] for t in history),
        first_discrete=next((t["step"] for t in history if t["discrete"]), None),
        native_step_wall_s=sum(t["native_wall_s"] for t in history),
        cluster_step_wall_s=sum(t["cluster_wall_s"] for t in history),
    )


def inspect(root, run_id):
    folder = root / BASE
    verify(re.fullmatch(r"probe-[1-9][0-9]?|paid-[0-9]+", run_id) is not None, "declared cluster run")
    phase = "probe" if run_id.startswith("probe-") else "full"
    n = 5 if phase == "probe" else bundle.UPDATES
    launch = folder / "inputs"
    packet = read_json(launch / "run.json", SEAL)
    source = expand.folder(root, "fit", bundle.SEED)
    native = read_json(source / "run.json", bundle.B15_RELEASE)
    verify(
        read_json(source / "complete.json") == dict(run=bundle.B15_RELEASE, updates=bundle.UPDATES)
        and read_json(launch / "complete.json") == dict(run=SEAL)
        and packet["producer_git"] == COMMIT
        and packet["binding"] == bundle.binding(native, bundle.B15_RELEASE),
        "C1 native B15 and transfer manifest",
    )
    dest = folder / run_id
    receipt = read_json(dest / "complete.json")
    r = read_json(dest / "run.json", receipt["run"])
    tasks = bundle.expected_schedule(packet["years"])[:n]
    verify(
        receipt == dict(run=receipt["run"], updates=n, phase=phase)
        and r["status"] == "complete"
        and r["phase"] == phase
        and r["job"] == (None if n == 5 else run_id[5:])
        and r["completed"] == len(r["history"]) == n
        and r["source"] == packet["source"] == scripts(bundle.SOURCES)
        and r["producer_git"] == COMMIT
        and r["package"] == SEAL
        and r["binding"] == packet["binding"]
        and r["physics"] == replay.PHYSICS
        and r["source_runtime"] == native["runtime"]
        and r["runtime"]["source_sha256"] == native["runtime"]["source_sha256"]
        and r["runtime"]["x64"]
        and not r["runtime"]["disable_jit"]
        and r["runtime"]["backend"] == "cpu"
        and r["environment"] == remote.ENV
        and r["producer_versions"] == packet["producer_versions"]
        and r["jax"] == r["jaxlib"] == native["jax"]
        and r["optax"] == native["optax"]
        and r["network"] == native["network"]
        and r["initial"] == native["initial"]
        and r["rate"] == native["rate"]
        and r["contract"]["years"] == native["contract"]["years"] == packet["years"]
        and r["contract"]["schedule"] == native["contract"]["schedule"]
        and r["reference"] == bundle.reference_history(native)
        and set(r["checkpoints"]) == {str(i) for i in range(n + 1) if expand.batch.keep(i, 0, tasks)}
        and r["history_file"] == bundle.file_receipt(dest, "history.jsonl")
        and all(e["cpu"] == r["cpu"] for row in r["history"] for e in row["examples"]),
        "C1 returned replay identity, provenance or schedule",
    )
    remote.check_history(dest / "history.jsonl", r["history"])
    expand.batch.check_files(dest, r)
    records = compare_histories(native, r, tasks)
    checks = checkpoint_rows(source, dest, native, r)
    summary = diagnostics(records, checks)
    verify(
        summary["steps"]["max_abs"] >= r["comparison"]["prefix"]["max_abs"]
        and r["comparison"]["prefix"]["pass_all"] == all(v["mismatch"] == 0 for v in records[:5])
        and sha(dest / "run.json") == receipt["run"]
        and sha(source / "run.json") == bundle.B15_RELEASE,
        "unchanged cluster and B15 sources",
    )
    epochs = []
    for epoch in sorted({v["epoch"] for v in records}):
        group = [v for v in records if v["epoch"] == epoch]
        stats = {k: float(np.mean([r[k] for r in group])) for k in ("loss", "remote_loss")}
        for k in records[0]:
            if k.endswith("_s"):
                stats[k] = float(sum(t[k] for t in group))
        epochs.append(dict(epoch=epoch, updates=len(group), **stats))
    summary.update(
        native_cpu_s=native["cpu_s"] if n == bundle.UPDATES else None,
        native_wall_s=native["wall_s"] if n == bundle.UPDATES else None,
        cluster_cpu_s=r["cpu_s"],
        cluster_wall_s=r["wall_s"],
        cluster_peak_mib=r["peak_mib"],
    )
    return summary, dict(steps=records, checkpoints=checks, epochs=epochs), receipt["run"]


def run(args):
    started = process_time(), perf_counter()
    proc, _ = runtime(args)
    ids = identity(args)
    verify(
        args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve()
        and not args.output.exists()
        and args.output.resolve() == (args.root / BASE / ("review-" + args.run_id)).resolve(),
        "fresh cluster review",
    )
    summary, tables, digest = inspect(args.root, args.run_id)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: report.save(args.output / (k + ".tsv"), v) for k, v in tables.items()}
    record = dict(
        **ids,
        training=bundle.B15_RELEASE,
        packet=SEAL,
        cluster=digest,
        run_id=args.run_id,
        source=scripts((*bundle.SOURCES, "bridge_scale_cpu")),
        summary=summary,
        files=files,
        cpu_s=process_time() - started[0],
        wall_s=perf_counter() - started[1],
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(summary, flush=True)


if __name__ == "__main__":
    os.environ.update(remote.ENV)
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "cache", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
