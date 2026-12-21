"""B12 paired daily-budget experiment, local single-core training and sealed verification."""

import argparse
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--mode", choices=("pilot", "open", "penalty", "closed"), required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seed", type=int, choices=(43, 71), required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    opts = options()
    psutil.Process().cpu_affinity([opts.cpu])

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_budget as b
from . import bridge_budget_control as control
from . import bridge_soil_roll_fit as origin
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

fit = origin.fit
arc = fit.archive
SOURCES = tuple(
    dict.fromkeys(
        origin.SOURCES
        + b.balance.SOURCES
        + (
            "bridge_soil_eval",
            "bridge_budget_projection",
            "bridge_budget",
            "bridge_budget_control",
            "bridge_budget_fit",
        )
    )
)
PARAMETERS = 16733
STAGES = tuple(k for k, _ in b.roll.STAGES)
TIED = ("archive", "water", "parent", "initial", "protocol", "source", "runtime", "scale", "sites", "arms")


def switches(mode):
    verify(mode in b.MODES, "B12 mode")
    return tuple(map(np.bool_, b.MODES[mode]))


def stats(values, mode):
    closed, penalty = switches(mode)
    verify(
        values.ndim == 2 and values.shape[1] == len(b.FIELDS) and len(values) > 0 and values.dtype == np.float64,
        "B12 shape",
    )
    verify(np.isfinite(values).all() and (values >= 0).all(), "B12 nonfinite loss or norm")
    ix = b.FIELDS.index
    verify(ix("penalty") == 24, "changed loss normalization")
    np.testing.assert_allclose(
        values[:, 0], values[:, 1 : 24 + int(penalty)].sum(axis=1) / 23.0, atol=1.0e-12, rtol=1.0e-12
    )
    if closed:
        verify(values[:, ix("final_max")].max() <= control.ATOL, "nonzero closed daily budget")
    else:
        verify(np.all(values[:, ix("adjustment_mae")] == 0), "unexpected budget projection")
        for suffix in ("mae", "max"):
            np.testing.assert_allclose(
                values[:, ix("raw_" + suffix)], values[:, ix("final_" + suffix)], rtol=0, atol=control.ATOL
            )
    verify(values[:, ix("bound_max")].max() <= control.ATOL, "water outside domain")
    return dict(
        zip(b.FIELDS, values.mean(axis=0).tolist(), strict=True),
        max_gradient=float(values[:, -2].max()),
        clipped=int((values[:, -2] > 1).sum()),
        worst={k: float(values[:, ix(k)].max()) for k in ("raw_max", "final_max", "bound_max")},
    )


def encoded(scale):
    return {k: np.asarray(value).tolist() for k, value in scale._asdict().items()}


def scale_of(meta):
    data = meta["scale"]
    verify(set(data) == set(b.Scale._fields), "B12 scale fields")
    scale = b.Scale(*(np.asarray(data[k], dtype=np.float64) for k in b.Scale._fields))
    for k, x, shape in zip(b.Scale._fields, scale, ((11,), (6,), (6,), (11,), ()), strict=True):
        verify(x.shape == shape and np.isfinite(x).all() and (k == "means" or (x > 0).all()), "invalid B12 scale " + k)
    return scale


def initial(parent, scale, seed):
    p = b.initialize(parent, scale, seed)
    verify(sum(v.size for v in jax.tree.leaves(p)) == PARAMETERS, "B12 parameter count")
    return p, b.roll.OPT.init(p)


def template(meta):
    seed = meta["seed"]
    return initial(b.day.initialize(seed), scale_of(meta), seed)


def restore(folder, meta):
    return origin.read_state(Path(folder), meta["epochs"][-1], template(meta), b.STEPS)[0]


def sealed(folder, mode, seed):
    folder = Path(folder)
    marker = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", marker["run"])
    verify(
        mode in ("pilot", *b.MODES)
        and seed in b.SEEDS
        and (r["mode"], r["seed"]) == (mode, seed)
        and marker == dict(run=marker["run"], steps=r["completed"])
        and r["source"] == scripts(SOURCES)
        and r["protocol"] == sha(b.PLAN) == b.PROTOCOL
        and r["physics"] == arc.trace.replay.PHYSICS
        and r["water"] == b.WATER
        and r["runtime"]["x64"]
        and r["backend"] == "cpu"
        and r["parameters"] == PARAMETERS
        and r["fields"] == list(b.FIELDS)
        and r["learning_rate"] == b.roll.RATE
        and tuple(r["arms"]) == b.ARMS
        and len(set(r["sites"])) == 58
        and tuple(t["length"] for t in r["builds"]) == STAGES
        and not (folder / "failure.json").exists(),
        "invalid B12 receipt",
    )
    scale_of(r)
    if mode == "pilot":
        check = r["control"]
        verify(
            not r["epochs"]
            and not r["completed"]
            and max(check["previous"].values()) <= control.ATOL
            and check["mc_difference"] > 1.0e-10
            and max(check["first"].values()) <= control.ATOL
            and len(r["gradient"]["differences"]) == 2
            and [(t["length"], t["mode"]) for t in r["trials"]] == [(n, k) for n in STAGES for k in b.MODES]
            and all(t["repeat"] for t in r["trials"])
            and all(
                t["clock"]["balance"]["budget"] <= control.ATOL and max(t["clock"]["roots"].values()) <= control.ATOL
                for t in r["builds"]
            ),
            "B12 pilot controls",
        )
    else:
        verify(
            r["completed"] == b.STEPS and len(r["epochs"]) == b.EPOCHS and r["pilot"] and not r["trials"], "B12 length"
        )
        model = template(r)
        steps = 0
        for i, (row, (length, order)) in enumerate(zip(r["epochs"], b.schedule(seed), strict=True), 1):
            steps += len(order)
            verify(
                row["epoch"] == i
                and row["length"] == length
                and row["order"] == fit.fingerprint(order)
                and row["daily_exposures"] == order.size * length * len(b.ARMS) == b.roll.N
                and row["steps"] == len(order)
                and row["checkpoint"]["file"] == f"epoch{i:02d}.npz",
                "B12 epoch order or exposure",
            )
            values = fit.compact_package.read_npz(folder / f"updates{i:02d}.npz", row["history"])["values"]
            verify(len(values) == len(order) and row["stats"] == stats(values, mode), "B12 online history")
            if i == 1:
                verify(fit.fingerprint(values[0]) == r["first_check"]["history"], "B12 warm start")
            origin.read_state(folder, row, model, steps)
        verify(steps == b.STEPS, "B12 step count")
    return r, marker["run"]


def verified(root, mode, seed):
    root = Path(root)
    base = root / b.BASE
    pilot, pilot_sha = sealed(base / "pilot" / str(seed), "pilot", seed)
    meta, digest = sealed(base / "fit" / mode / str(seed), mode, seed)
    (p, _), parent, parent_sha = origin.init(root, seed)
    soil, soil_sha = arc.sealed(root / arc.BASE / "archive")
    water, water_sha = b.balance.sealed(root / b.balance.BASE)
    verify(
        all(pilot[k] == meta[k] for k in TIED)
        and meta["pilot"] == pilot_sha
        and meta["first_check"] == origin.warm_start(pilot, mode)
        and meta["parent"] == parent_sha
        and meta["water"] == water_sha == b.WATER
        and meta["archive"] == soil_sha == water["b8"]["run"] == parent["archive"]
        and meta["initial"] == fit.fingerprint(initial(p, scale_of(meta), seed))
        and all(meta[k] == water[k] == soil[k] == parent[k] for k in ("runtime", "sites", "arms")),
        "B12 ancestry",
    )
    return meta, digest


def build(args, length):
    lowered, setup = measured(jax.jit(b.update).lower, *args)
    exe, cost = measured(lowered.compile)
    row = dict(length=length, lower=setup, compile=cost, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
    print("compiled", length, cost["cpu_s"], row["temp_bytes"], flush=True)
    return exe, row


def pilot_stage(exe, state, norm, scale, data, length, order, r):
    x, _ = data
    row = r["builds"][-1]
    row["clock"], row["clock_cost"] = measured(control.clock, state[0], norm, scale, x, length)
    for mode in b.MODES:
        args = (state, norm, scale, data, *switches(mode))
        first, cold = measured(origin.execute, exe, *args)
        second, warm = measured(origin.execute, exe, *args)
        sig = origin.receipt(first)
        verify(sig == origin.receipt(second) and int(first[0][1][1][0].count) == 1, "B12 pilot reproducibility")
        info = stats(np.asarray(second[1])[None], mode)
        r["trials"].append(
            dict(mode=mode, length=length, steps=len(order), cold=cold, warm=warm, receipt=sig, repeat=True, stats=info)
        )
        print("pilot", mode, length, warm, info["grad_norm"], flush=True)


def epoch(exe, state, norm, scale, soil, water, order, length, report, folder):
    start, t = process_time(), perf_counter()
    k = len(report["epochs"]) + 1
    mode = report["mode"]
    flags = switches(mode)
    history = []
    fetch = updates = 0.0
    for index, windows in enumerate(order, 1):
        before = perf_counter()
        data = b.extract(soil, water, windows, length)
        middle = perf_counter()
        state, result = origin.execute(exe, state, norm, scale, data, *flags)
        after = perf_counter()
        fetch += middle - before
        updates += after - middle
        if k == 1 and index == 1:
            verify(origin.receipt((state, result)) == report["first_check"], "B12 pilot first update changed")
        v = np.asarray(result)
        verify(
            np.isfinite(v).all()
            and v[b.FIELDS.index("bound_max")] <= control.ATOL
            and (not flags[0] or v[b.FIELDS.index("final_max")] <= control.ATOL),
            ("B12 invalid step", k, index),
        )
        history.append(v)
        if index % max(1, len(order) // 4) == 0:
            print("batch", mode, k, index, len(order), float(v[0]), round(process_time() - start, 2), flush=True)
    verify(int(state[1][1][0].count) == report["completed"] + len(order), "Adam count")
    values = np.asarray(history)
    info = stats(values, mode)
    log = fit.compact_package.save_npz(folder / f"updates{k:02d}.npz", {"values": values})
    checkpoint = fit.save_state(folder / f"epoch{k:02d}.npz", state)
    return state, dict(
        epoch=k,
        length=length,
        daily_exposures=b.roll.N,
        order=fit.fingerprint(order),
        steps=len(order),
        history=log,
        checkpoint=checkpoint,
        stats=info,
        extraction_wall_s=fetch,
        update_wall_s=updates,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - t,
    )


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    arc.trace.batch_parents.check_runtime(args, ids)
    root, seed, mode = args.root, args.seed, args.mode
    path = root / arc.BASE / "archive"
    ledger = root / b.balance.BASE
    ar, digest = arc.sealed(path)
    (parent, _), previous, ancestor = origin.init(root, seed)
    pilot = mode == "pilot"
    verify(
        sha(b.PLAN) == b.PROTOCOL and args.output.resolve().is_relative_to((root / b.BASE).resolve()), "B12 path/plan"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    soil, water = {}, {}
    report = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=b.PROTOCOL,
        mode=mode,
        seed=seed,
        archive=digest,
        parent=ancestor,
        parameters=PARAMETERS,
        sites=ar["sites"],
        arms=ar["arms"],
        fields=list(b.FIELDS),
        learning_rate=b.roll.RATE,
        completed=0,
        epochs=[],
        builds=[],
        trials=[],
    )

    def persist():
        verify(proc.cpu_affinity() == [args.cpu], "different CPU")
        mem = proc.memory_info()
        report.update(
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=getattr(mem, "private", mem.rss) / 2**20,
            peak_commit_mib=getattr(mem, "peak_pagefile", mem.rss) / 2**20,
        )
        write(args.output / "run.json", report)

    try:
        (wr, wsha, water), report["verify_water"] = measured(b.balance.readback, ledger)
        verify(
            wsha == b.WATER
            and previous["archive"] == wr["b8"]["run"] == digest
            and tuple(ar["arms"]) == b.ARMS
            and ar["runtime"] == ident
            and all(previous[k] == wr[k] == ar[k] for k in ("sites", "arms", "runtime")),
            "B12 inconsistent training sources",
        )
        soil, report["verify_archive"] = measured(arc.arrays, path, ar)
        timings = {
            x / xr["file"]: (x / xr["file"]).stat().st_mtime_ns
            for x, r in ((ledger, wr), (path, ar))
            for xr in r["files"].values()
        }
        scale, report["calibration_cost"] = measured(b.calibrate, soil, water, wr)
        report.update(scale=encoded(scale), water=wsha)
        scale = scale_of(report)
        norm = b.day.normalization(ar)
        state = initial(parent, scale, seed)
        report.update(initial=fit.fingerprint(state))
        if pilot:
            _, first = next(b.schedule(seed))
            report["control"], report["control_cost"] = measured(
                control.validate, state[0], parent, norm, scale, soil, water, first[0]
            )
            x, _ = b.extract(soil, water, first[0], 20)
            report["gradient"], report["gradient_cost"] = measured(control.gradient, state[0], norm, scale, x)
            print("control", report["control"], report["gradient"], flush=True)
        else:
            warm, proof = sealed(root / b.BASE / "pilot" / str(seed), "pilot", seed)
            verify(all(warm[k] == report[k] for k in TIED), "B12 pilot mismatch")
            report.update(pilot=proof, first_check=origin.warm_start(warm, mode))
        persist()
        prior = 0
        for length, order in b.schedule(seed):
            if length != prior:
                data = b.extract(soil, water, order[0], length)
                exe, row = build((state, norm, scale, data, *switches("closed")), length)
                report["builds"].append(row)
                if pilot:
                    pilot_stage(exe, state, norm, scale, data, length, order, report)
                del data
                prior = length
                persist()
            if not pilot:
                state, row = epoch(exe, state, norm, scale, soil, water, order, length, report, args.output)
                report["epochs"].append(row)
                report["completed"] += len(order)
                persist()
                print(
                    "epoch", row["epoch"], length, row["stats"]["total"], row["cpu_s"], report["peak_mib"], flush=True
                )
        verify(
            report["source"] == scripts(SOURCES)
            and sha(b.PLAN) == b.PROTOCOL
            and arc.sealed(path)[1] == digest
            and b.balance.sealed(ledger)[1] == wsha
            and all(x.stat().st_mtime_ns == v for x, v in timings.items()),
            "B12 training code or input changed",
        )
        persist()
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), steps=report["completed"]))
        r, receipt = sealed(args.output, mode, seed)
        print("complete", receipt, r["cpu_s"], r["wall_s"], r["peak_mib"], r["peak_commit_mib"], flush=True)
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), history=report, cpu_s=process_time() - c))
        raise
    finally:
        for x in (*soil.values(), *water.values()):
            arc.close_mapping(x)


if __name__ == "__main__":
    run(opts)
