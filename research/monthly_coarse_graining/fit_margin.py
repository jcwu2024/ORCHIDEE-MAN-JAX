"""Paired full-gradient water trials with identical forward dynamics and inputs."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import direction_check, identity, restore, save, scripts
from .horizon_probe import SOURCES
from .paired_cost import pin

CONTRASTS = {"C": (0.0, 0.0), "P": (1.0, 0.0), "R": (0.0, 1.0)}
COLUMNS = [
    "loss",
    "gradient_norm",
    "original",
    "flux",
    "cumulative",
    "state",
    "balance_mm",
    "infeasible",
    "post",
    "raw",
    "wall_s",
    "cpu_s",
]


def valid(row):
    import numpy as np

    return bool(np.isfinite(row).all() and row[6] < 1e-8 and row[7] == 0)


def fit(args, key, p0, common, coefficient, opt, update, primal):
    import jax
    import numpy as np

    initial = opt.init(p0)
    inputs = (*common, jax.device_put(np.asarray(coefficient)))
    start = perf_counter()
    jax.block_until_ready((p0, initial, inputs))
    _, _, warm, g = jax.block_until_ready(update(p0, initial, *inputs))
    verify(valid(warm) and warm[1] > 0, "first update")
    check = direction_check(p0, g, lambda p: primal(p, *inputs))
    entry = dict(warm_s=perf_counter() - start, direction=check, failed_at=None)
    if min(item["gap"] for item in check["tests"]) >= 1e-3:
        entry.update(failed_at="derivative", updates=0)
        return entry
    trace = []
    p, moments = p0, initial
    start, cpu = perf_counter(), process_time()
    for i in range(args.updates):
        p, moments, stats, _ = jax.block_until_ready(update(p, moments, *inputs))
        row = np.asarray(stats).tolist() + [perf_counter() - start, process_time() - cpu]
        trace.append(row)
        if i == 0:
            np.testing.assert_array_equal(warm, stats)
        if not valid(row):
            entry["failed_at"] = i + 1
            break
        if (i + 1) % 90 == 0:
            print(key, i + 1, "loss/base", row[0], row[2], "wall", round(row[-2], 2), flush=True)
    path = args.output / (key + "_trace.npy")
    np.save(path, np.asarray(trace))
    entry.update(updates=len(trace), trace=sha(path.read_bytes()), wall_s=trace[-1][-2], cpu_s=trace[-1][-1])
    if not entry["failed_at"]:
        verify(all(np.isfinite(x).all() for x in jax.tree.leaves(p)), "weights")
        entry.update(
            first=trace[0][:-2],
            last=trace[-1][:-2],
            peak_grad=max(t[1] for t in trace),
            final=save(args.output / (key + ".npz"), p, common[0].network),
        )
    return entry


def run(args):
    proc = pin(args.cpu)
    os.environ["PJRT_NPROC"] = "1"
    start = perf_counter()
    import jax
    import numpy as np

    from .decoder_learning import load_site
    from .horizon_water import prepare
    from .margin_loss import objective, optimizer, targets

    verify(
        args.updates > 0
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and proc.cpu_affinity() == [args.cpu],
        "CPU x64",
    )
    records = [load_site(args.source, k) for k in ("109", "359")]
    _, norm, dz, blocks = prepare(records)
    ref, scale, stats = targets(records, dz)
    raw = (args.fit / "run.json").read_bytes()
    receipt = json.loads(raw)
    verify(receipt["arm"] == "feedback" and receipt["fit_days"] == [84, 7] and receipt["block_days"] == 7, "fit cases")
    verify(receipt["daily"] == 400 and receipt["seeds"] == [17, 41, 83] and receipt["rate"] == 5e-4, "fixed training")
    verify(
        receipt["inputs"] == [r[3] for r in records] and receipt["scripts"] == scripts(tuple(receipt["scripts"])),
        "sources",
    )
    manifest = identity(args)
    verify(manifest["physics"] == receipt["physics"], "physical package")
    args.output.mkdir(exist_ok=False, parents=True)
    report = dict(
        **manifest,
        scripts=scripts((*SOURCES, "margin_loss", "fit_margin", "fit_horizon")),
        environment={
            k: os.getenv(k)
            for k in ("PJRT_NPROC", "XLA_FLAGS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        },
        schedule_snapshot=sha(raw),
        fit=str(args.fit.resolve()),
        arm="feedback",
        seeds=receipt["seeds"],
        columns=COLUMNS,
        inputs=receipt["inputs"],
        normalization=stats,
        rate=receipt["rate"],
        updates=args.updates,
        fit_days=[84, 7],
        block_days=7,
        contrasts=CONTRASTS,
        starts={},
        trials={},
    )
    dest = args.output / "run.json"
    (args.output / "schedule.json").write_bytes(raw)
    common = jax.block_until_ready(jax.device_put((norm, dz, blocks.samples, blocks.first, ref, scale)))
    opt, update = optimizer(report["rate"])
    primal = jax.jit(lambda *xs: objective(*xs)[0])
    for i, seed in enumerate(report["seeds"]):
        prefix = f"feedback_{seed}"
        digest = receipt["starts"][prefix]["checkpoint"]
        p0, s = restore(args.fit / (prefix + "_start.npz"), digest, seed, True, norm.network)
        jax.tree.map(np.testing.assert_array_equal, s, norm.network)
        p0 = jax.device_put(p0)
        order = "CPR"[i:] + "CPR"[:i]
        report["starts"][prefix] = dict(checkpoint=digest, order=order)
        write(dest, report)
        for code in order:
            key = f"{prefix}_{code}"
            print("start", key, stats, flush=True)
            entry = fit(args, key, p0, common, CONTRASTS[code], opt, update, primal)
            report["trials"][key] = dict(seed=seed, group=code, **entry)
            report.update(
                wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
            )
            write(dest, report)
            print("trial", key, entry, flush=True)
    verify(not any(r["failed_at"] for r in report["trials"].values()), "failed trials retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "fit", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--updates", type=int, default=360)
    run(parser.parse_args())
