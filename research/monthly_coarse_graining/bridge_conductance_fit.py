"""Train matched B11 first-pass and conductance corrections on local CPU."""

import argparse
import os
import shutil
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seed", type=int, choices=(43, 71), required=True)
    cli.add_argument("--mode", choices=("pilot", "plain", "signal", "response", "joint"), required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    args = options()
    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="1",
        PJRT_NPROC="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_conductance as b
from . import bridge_conductance_cache as cache
from . import bridge_conductance_control as control
from . import bridge_soil_fit as soil
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = cache.BASE
SOURCES = tuple(
    dict.fromkeys(
        (
            *cache.SOURCES,
            *soil.SOURCES,
            "bridge_objective",
            "bridge_conductance",
            "bridge_conductance_control",
            "bridge_conductance_fit",
        )
    )
)
LENGTHS = (365, 1460)


def history(values, mode):
    v = np.asarray(values)
    verify(
        v.ndim == 2
        and v.shape[1] == len(b.FIELDS)
        and len(v) > 0
        and v.dtype == np.float64
        and np.isfinite(v).all()
        and np.min(v) >= 0
        and not np.any(v[:, -1]),
        "invalid B11 history or annual support",
    )
    stop = 1 + len(b.TERMS) + (len(b.CHANGES) if b.MODES[mode][1] else 0)
    np.testing.assert_allclose(v[:, 0], v[:, 1:stop].sum(1) / len(b.TERMS), atol=1e-12, rtol=1e-12)
    grads = v[:, -3]
    return dict(
        zip(b.FIELDS, v.mean(0).tolist(), strict=True),
        clipped=int((grads > 1).sum()),
        grad_median=float(np.median(grads)),
        grad_p95=float(np.quantile(grads, 0.95)),
        max_gradient=float(grads.max()),
    )


def read_state(folder, e, seed, steps):
    cp = e["checkpoint"]
    verify(cp["file"] == f"state{e['epoch']:02d}.npz", "B11 checkpoint name")
    state = soil.load_tree(folder / cp["file"], cp["sha"], b.state0(seed))
    verify(
        soil.fingerprint(state) == cp["state"]
        and soil.fingerprint(state[0]) == cp["weights"]
        and int(state[1][1][0].count) == int(state[1][1][1].count) == steps,
        "B11 optimizer checkpoint",
    )
    return state


def restore(folder, r):
    return read_state(Path(folder), r["epochs"][-1], r["seed"], b.STEPS)[0]


def digest_order(order):
    return soil.fingerprint(np.asarray(order, dtype=np.int64))


def receipt(result):
    state, stats = result
    return dict(state=soil.fingerprint(state), stats=soil.fingerprint(stats))


def check_history(folder, r):
    steps = 0
    for e, (i, n, order) in zip(r["epochs"], b.schedule(r["seed"])):
        steps += len(order)
        verify(
            (e["epoch"], e["length"], e["steps"], e["order"]) == (i, n, len(order), digest_order(order))
            and e["days"] == len(order) * n * 5 == 423400
            and e["rate"] == (0.001 if i <= 8 else 0.00025),
            "B11 history schedule",
        )
        read_state(folder, e, r["seed"], steps)
        v = soil.compact_package.read_npz(folder / f"updates{i:02d}.npz", e["history"])["values"]
        verify(len(v) == len(order) and e["stats"] == history(v, r["mode"]), "B11 update history")
        if i == 1:
            verify(soil.fingerprint(v[0]) == r["first"]["stats"], "wrong first batch")
    verify(steps == r["completed"] and len(r["epochs"]) <= 16, "B11 incomplete coverage")


def pilot_first(pilot, mode):
    rows = [row for row in pilot["trials"] if row["length"] == 365 and row["mode"] == mode]
    verify(len(rows) == 1, "B11 pilot coverage")
    return rows[0]["receipt"]


def sealed(folder, mode, seed):
    folder = Path(folder)
    mark = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", mark["run"])
    pilot = mode == "pilot"
    verify(
        (pilot or mode in b.MODES)
        and seed in b.SEEDS
        and (r["mode"], r["seed"]) == (mode, seed)
        and r["protocol"] == sha(b.PLAN) == b.PROTOCOL
        and r["source"] == scripts(SOURCES)
        and r["physics"] == cache.trace.replay.PHYSICS
        and r["runtime"]["backend"] == "cpu"
        and r["runtime"]["x64"]
        and not (folder / "failure.json").exists()
        and r["fields"] == list(b.FIELDS)
        and r["parameters"] == b.PARAMETERS
        and r["arms"] == list(b.ARMS)
        and len(r["sites"]) == b.N_SITES
        and r["sites"] == sorted(set(r["sites"]))
        and r["initial"] == soil.fingerprint(b.state0(seed))
        and r["completed"] == (0 if pilot else b.STEPS)
        and [v["length"] for v in r["builds"]] == list(LENGTHS)
        and mark == dict(run=mark["run"], steps=r["completed"]),
        "changed B11 run, schedule or environment",
    )
    if pilot:
        verify(
            not r["epochs"]
            and [(v["length"], v["mode"]) for v in r["trials"]] == [(365, m) for m in b.MODES] + [(1460, "joint")]
            and r["controls"]["discrete"] == 0
            and r["controls"]["masked_invariant"]
            and r["controls"]["no_cross_arm"]
            and r["controls"]["reset"],
            "B11 pilot",
        )
    else:
        verify(len(r["epochs"]) == 16 and not r["trials"] and r["pilot"], "B11 complete fit")
        check_history(folder, r)
    return r, mark["run"]


def inputs(root):
    ar, a = soil.archive.sealed(root / soil.archive.BASE / "archive")
    cr, c = cache.sealed(root / BASE / "cache")
    verify(
        cr["archive"] == a and all(cr[k] == ar[k] for k in ("runtime", "arms", "sites")) and ar["arms"] == list(b.ARMS),
        "B11 proposal or source archive",
    )
    return ar, a, cr, c


def verified(root, mode, seed):
    root = Path(root)
    ar, a, _, c = inputs(root)
    pilot, digest = sealed(root / BASE / "pilot" / str(seed), "pilot", seed)
    r, proof = sealed(root / BASE / "fit" / mode / str(seed), mode, seed)
    verify(
        all(
            v["archive"] == a and v["proposal"] == c and all(ar[k] == v[k] for k in ("runtime", "arms", "sites"))
            for v in (pilot, r)
        )
        and r["pilot"] == digest
        and r["first"] == pilot_first(pilot, mode),
        "B11 ancestry",
    )
    return r, proof


def execute(exe, state, norm, data, mode):
    return jax.block_until_ready(exe(state, norm, data, *map(np.bool_, b.MODES[mode])))


def build(state, norm, data, n):
    lowered, trace = measured(jax.jit(b.update).lower, state, norm, data, np.bool_(True), np.bool_(True))
    exe, cost = measured(lowered.compile)
    row = dict(length=n, lower=trace, compile=cost, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
    print("compiled", n, cost["cpu_s"], row["temp_bytes"], flush=True)
    return exe, row


def pilot_stage(exe, state, norm, data, n, r):
    for mode in tuple(b.MODES) if n == 365 else ("joint",):
        one, cold = measured(execute, exe, state, norm, data, mode)
        two, warm = measured(execute, exe, state, norm, data, mode)
        mark = receipt(one)
        verify(mark == receipt(two) and int(one[0][1][1][0].count) == 1, "B11 pilot reproducibility")
        stats = history(np.asarray(one[1])[None, :], mode)
        r["trials"].append(dict(length=n, mode=mode, cold=cold, warm=warm, receipt=mark, stats=stats))
        print("trial", mode, n, warm, stats["grad_norm"], flush=True)


def fit_epoch(exe, state, norm, inputs, order, n, i, r, out):
    wall, cpu = perf_counter(), process_time()
    load, compute = 0.0, 0.0
    records = []
    for k, (site, start) in enumerate(order, 1):
        tick = perf_counter()
        batch = b.extract(*inputs, site, start, n)
        load += perf_counter() - tick
        tick = perf_counter()
        state, stats = execute(exe, state, norm, batch, r["mode"])
        compute += perf_counter() - tick
        if i == 1 and k == 1:
            verify(receipt((state, stats)) == r["first"], "B11 trial mismatch")
        values = np.asarray(stats)
        verify(np.isfinite(values).all() and values[-1] == 0, ("B11 step", i, k, site, start))
        records.append(values)
        if k % max(1, len(order) // 2) == 0:
            print("batch", i, k, round(float(values[0]), 5), round(process_time() - cpu, 3), flush=True)
        del batch
    values = np.stack(records)
    summary = history(values, r["mode"])
    digest = soil.compact_package.save_npz(out / f"updates{i:02d}.npz", dict(values=values))
    checkpoint = soil.save_state(out / f"state{i:02d}.npz", state)
    e = dict(
        epoch=i,
        steps=len(order),
        length=n,
        days=len(order) * n * 5,
        rate=0.001 if i <= 8 else 0.00025,
        order=digest_order(order),
        history=digest,
        checkpoint=checkpoint,
        stats=summary,
        load_wall_s=load,
        compute_wall_s=compute,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
    )
    return state, e


def resume(args, r):
    prior = args.resume
    before = read_json(prior / "run.json")
    verify(
        not (prior / "complete.json").exists()
        and not (prior / "failure.json").exists()
        and 0 < len(before["epochs"]) < 16
        and all(
            before[k] == r[k]
            for k in (
                "initial",
                "source",
                "physics",
                "proposal",
                "protocol",
                "archive",
                "runtime",
                "seed",
                "mode",
                "pilot",
                "first",
            )
        ),
        "only an interrupted run with identical inputs may resume",
    )
    check_history(prior, before)
    for e in before["epochs"]:
        for name in (f"updates{e['epoch']:02d}.npz", e["checkpoint"]["file"]):
            shutil.copyfile(prior / name, args.output / name)
    r.update(
        completed=before["completed"],
        epochs=before["epochs"],
        resume=dict(
            path=str(prior.resolve()), run=sha(prior / "run.json"), cpu_s=before["cpu_s"], wall_s=before["wall_s"]
        ),
    )
    return read_state(args.output, r["epochs"][-1], args.seed, r["completed"])


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    cache.trace.batch_parents.check_runtime(args, ids)
    ar, a, cr, c = inputs(args.root)
    verify(ar["runtime"] == ident and b.PROTOCOL == sha(b.PLAN), "B11 source")
    pilot = args.mode == "pilot"
    state = b.state0(args.seed)
    norm = soil.day.normalization(ar)
    path = args.root / BASE
    r = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=b.PROTOCOL,
        mode=args.mode,
        seed=args.seed,
        sites=ar["sites"],
        arms=ar["arms"],
        parameters=b.PARAMETERS,
        initial=soil.fingerprint(state),
        archive=a,
        proposal=c,
        fields=list(b.FIELDS),
        completed=0,
        epochs=[],
        builds=[],
        trials=[],
    )
    if not pilot:
        warm, digest = sealed(path / "pilot" / str(args.seed), "pilot", args.seed)
        verify(
            all(warm[k] == r[k] for k in ("initial", "runtime", "archive", "proposal", "source")), "different B11 pilot"
        )
        r.update(pilot=digest, first=pilot_first(warm, args.mode))
    else:
        verify(args.resume is None, "pilot cannot resume")
    args.output.mkdir(parents=True, exist_ok=False)
    maps = {}
    data = {}

    def persist():
        verify(proc.cpu_affinity() == [args.cpu], "B11 CPU affinity")
        mem = proc.memory_info()
        r.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=getattr(mem, "private", mem.rss) / 2**20,
        )
        write(args.output / "run.json", r)

    try:
        if args.resume:
            state = resume(args, r)
        maps = soil.archive.arrays(args.root / soil.archive.BASE / "archive", ar)
        data = cache.arrays(path / "cache", cr, args.seed)
        stamps = {v.filename: Path(v.filename).stat().st_mtime_ns for v in (*maps.values(), *data.values())}
        r["setup_cpu_s"] = process_time() - cpu
        kernels = {}
        for i, n, order in b.schedule(args.seed):
            if n not in kernels:
                example = b.extract(maps, data, *order[0], n)
                if pilot and i == 1:
                    r["controls"], r["control_time"] = measured(control.controls, state[0], norm, *example)
                exe, record = build(state, norm, example, n)
                kernels[n] = exe
                r["builds"].append(record)
                if pilot:
                    pilot_stage(exe, state, norm, example, n, r)
                    persist()
                del example
            if i <= len(r["epochs"]) or pilot:
                continue
            state, e = fit_epoch(kernels[n], state, norm, (maps, data), order, n, i, r, args.output)
            r["epochs"].append(e)
            r["completed"] += e["steps"]
            persist()
            print(
                "epoch",
                args.mode,
                args.seed,
                i,
                n,
                round(e["stats"]["total"], 6),
                round(e["cpu_s"], 2),
                round(r["peak_mib"]),
                round(r["private_mib"]),
                flush=True,
            )
        verify(
            r["source"] == scripts(SOURCES)
            and sha(b.PLAN) == b.PROTOCOL
            and all(Path(k).stat().st_mtime_ns == t for k, t in stamps.items())
            and sha(path / "cache" / "run.json") == c
            and sha(args.root / soil.archive.BASE / "archive" / "run.json") == a,
            "changed B11 inputs",
        )
        if not pilot:
            check_history(args.output, r)
        persist()
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), steps=r["completed"]))
        _, digest = sealed(args.output, args.mode, args.seed)
        print("complete", digest, round(r["cpu_s"], 2), round(r["wall_s"], 2), flush=True)
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), record=r, cpu_s=process_time() - cpu))
        raise
    finally:
        for value in (*maps.values(), *data.values()):
            soil.archive.close_mapping(value)


if __name__ == "__main__":
    run(args)
