"""B9 controlled CPU continuation from the B8a carry endpoint."""

import argparse
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--mode", choices=("pilot", "daily", "roll", "paired"), required=True)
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

from . import bridge_soil_fit as fit
from . import bridge_soil_roll as roll
from . import bridge_soil_roll_control as control
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = fit.SOURCES + ("bridge_soil_roll", "bridge_soil_roll_control", "bridge_soil_roll_fit")
BASE = fit.archive.BASE / "roll"
STEPS = 5974


def switches(mode):
    verify(mode in roll.MODES, "unknown B9 mode")
    return np.array(mode == "daily"), np.array(mode == "paired")


def stats(values, mode):
    verify(
        values.ndim == 2 and values.shape[1] == len(roll.FIELDS) and len(values) > 0 and values.dtype == np.float64,
        "history shape",
    )
    verify(np.isfinite(values).all() and (values >= 0).all(), "nonfinite update")
    stop = 12 if switches(mode)[1] else 9
    np.testing.assert_allclose(values[:, 0], values[:, 1:stop].sum(1) / 8.0, atol=1e-12, rtol=1e-12)
    return dict(
        zip(roll.FIELDS, values.mean(axis=0).tolist(), strict=True),
        max_gradient=float(values[:, -2].max()),
        clipped=int((values[:, -2] > 1.0).sum()),
    )


def init(root, seed):
    parent = root / fit.archive.BASE / "fit" / "carry" / str(seed)
    r, digest = fit.sealed(parent, "carry", seed)
    p = fit.restore(parent, r)
    return (p, roll.OPT.init(p)), r, digest


def read_state(folder, row, template, steps):
    cp = row["checkpoint"]
    state = fit.load_tree(folder / cp["file"], cp["sha"], template)
    verify(
        int(state[1][1][0].count) == steps
        and fit.fingerprint(state) == cp["state"]
        and fit.fingerprint(state[0]) == cp["weights"],
        "wrong Adam or weight receipt",
    )
    return state


def restore(folder, r):
    template = fit.state0(r["seed"])
    return read_state(Path(folder), r["epochs"][-1], template, STEPS)[0]


def sealed(folder, mode, seed):
    folder = Path(folder)
    rec = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", rec["run"])
    verify(
        mode in ("pilot", *roll.MODES)
        and seed in fit.day.SEEDS
        and (r["mode"], r["seed"]) == (mode, seed)
        and not (folder / "failure.json").exists()
        and r["protocol"] == sha(roll.PLAN) == roll.PROTOCOL
        and r["source"] == scripts(SOURCES)
        and r["physics"] == fit.archive.trace.replay.PHYSICS
        and r["runtime"]["x64"]
        and r["backend"] == "cpu"
        and r["parameters"] == fit.PARAMETERS
        and r["fields"] == list(roll.FIELDS)
        and r["learning_rate"] == roll.RATE
        and tuple(r["arms"]) == roll.ARMS
        and len(r["sites"]) == 58
        and r["completed"] == rec["steps"]
        and [c["length"] for c in r["builds"]] == [a for a, _ in roll.STAGES],
        "unverified B9 training",
    )
    if mode == "pilot":
        verify(
            not r["epochs"]
            and not r["completed"]
            and r["control"]["shielded"]
            and r["control"]["derivative"]["daily_zero"]
            and len(r["trials"]) == 6
            and all(v["repeat"] for v in r["trials"]),
            "B9 pilot",
        )
    else:
        verify(
            r["completed"] == STEPS and len(r["epochs"]) == len(roll.EPOCHS) and r["pilot"] and r["first_check"],
            "training length",
        )
        steps = 0
        template = fit.state0(seed)
        for i, (row, (length, order)) in enumerate(zip(r["epochs"], roll.schedule(seed), strict=True), 1):
            steps += len(order)
            verify(
                row["length"] == length
                and row["order"] == fit.fingerprint(order)
                and row["epoch"] == i
                and row["daily_exposures"] == roll.N
                and row["steps"] == len(order)
                and row["checkpoint"]["file"] == f"epoch{i:02d}.npz",
                "B9 order",
            )
            values = fit.compact_package.read_npz(folder / f"updates{i:02d}.npz", row["history"])["values"]
            verify(len(values) == len(order) and row["stats"] == stats(values, mode), "B9 online history")
            if i == 1:
                verify(fit.fingerprint(values[0]) == r["first_check"]["history"], "B9 initial update")
            read_state(folder, row, template, steps)
        verify(steps == STEPS, "B9 step count")
    return r, rec["run"]


def verified(root, mode, seed):
    """Bind every evaluation to the original B8a endpoint and to a replayed first update."""
    initial, parent, reference = init(root, seed)
    path = root / BASE
    archive, digest = fit.archive.sealed(root / fit.archive.BASE / "archive")
    pilot, proof = sealed(path / "pilot" / str(seed), "pilot", seed)
    fit_record, report = sealed(path / "fit" / mode / str(seed), mode, seed)
    for r in (pilot, fit_record):
        verify(
            r["initial"] == fit.fingerprint(initial)
            and r["parent"] == reference
            and r["archive"] == parent["archive"] == digest
            and all(archive[k] == parent[k] == r[k] for k in ("sites", "arms", "runtime")),
            "B9 ancestry",
        )
    verify(fit_record["pilot"] == proof and fit_record["first_check"] == warm_start(pilot, mode), "pilot link")
    return fit_record, report


def build(x, length):
    lowered, setup = measured(jax.jit(roll.update).lower, *x)
    exe, cost = measured(lowered.compile)
    record = dict(length=length, lower=setup, compile=cost, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
    print("compiled", length, cost["cpu_s"], record["temp_bytes"], flush=True)
    return exe, record


def execute(exe, *args):
    return jax.block_until_ready(exe(*args))


def receipt(result):
    state, values = result
    return dict(state=fit.fingerprint(state), history=fit.fingerprint(values))


def warm_start(pilot, mode):
    rows = [q for q in pilot["trials"] if q["mode"] == mode and q["length"] == 20]
    verify(len(rows) == 1, "pilot coverage")
    return rows[0]["receipt"]


def try_stage(exe, state, norm, data, length, order, report):
    for mode in roll.MODES if length == 20 else ("paired",):
        args = (state, norm, data, *switches(mode))
        first, cold = measured(execute, exe, *args)
        second, warm = measured(execute, exe, *args)
        verify(receipt(first) == receipt(second) and int(first[0][1][1][0].count) == 1, "B9 pilot update")
        info = stats(np.asarray(second[1])[None], mode)
        report["trials"].append(
            dict(
                length=length,
                mode=mode,
                cold=cold,
                warm=warm,
                receipt=receipt(first),
                repeat=True,
                stats=info,
                steps=len(order),
            )
        )
        print("pilot", mode, length, warm, info["grad_norm"], flush=True)


def epoch(exe, state, norm, arrays, order, length, mode, report, folder):
    start, t = process_time(), perf_counter()
    k = len(report["epochs"]) + 1
    history = []
    fetch = steps = 0.0
    for index, windows in enumerate(order, 1):
        before = perf_counter()
        data = roll.extract(arrays, windows, length)
        middle = perf_counter()
        state, result = execute(exe, state, norm, data, *switches(mode))
        after = perf_counter()
        fetch += middle - before
        steps += after - middle
        if k == 1 and index == 1:
            verify(receipt((state, result)) == report["first_check"], "pilot update did not reproduce")
        values = np.asarray(result)
        verify(np.isfinite(values).all(), ("B9 nonfinite", k, index))
        history.append(values)
        if index % max(1, len(order) // 4) == 0:
            print("batch", mode, k, index, len(order), float(values[0]), round(process_time() - start, 2), flush=True)
    verify(int(state[1][1][0].count) == report["completed"] + len(order), "B9 Adam count")
    values = np.asarray(history)
    update_stats = stats(values, mode)
    digest = fit.compact_package.save_npz(folder / f"updates{k:02d}.npz", {"values": values})
    cp = fit.save_state(folder / f"epoch{k:02d}.npz", state)
    row = dict(
        epoch=k,
        length=length,
        daily_exposures=roll.N,
        order=fit.fingerprint(order),
        steps=len(order),
        history=digest,
        checkpoint=cp,
        stats=update_stats,
        extraction_wall_s=fetch,
        update_wall_s=steps,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - t,
    )
    return state, row


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    fit.archive.trace.batch_parents.check_runtime(args, ids)
    path = args.root / fit.archive.BASE
    ar, digest = fit.archive.sealed(path / "archive")
    state, previous, proof = init(args.root, args.seed)
    verify(
        sha(roll.PLAN) == roll.PROTOCOL
        and ar["runtime"] == previous["runtime"] == ident
        and previous["archive"] == digest
        and tuple(ar["arms"]) == roll.ARMS
        and previous["arms"] == ar["arms"]
        and previous["sites"] == ar["sites"],
        "B9 domain changed",
    )
    norm = fit.day.normalization(ar)
    pilot = args.mode == "pilot"
    report = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=roll.PROTOCOL,
        mode=args.mode,
        seed=args.seed,
        archive=digest,
        parent=proof,
        initial=fit.fingerprint(state),
        parameters=fit.PARAMETERS,
        sites=ar["sites"],
        arms=ar["arms"],
        fields=list(roll.FIELDS),
        learning_rate=roll.RATE,
        completed=0,
        epochs=[],
        builds=[],
        trials=[],
    )
    if not pilot:
        warm, proof = sealed(path / "roll" / "pilot" / str(args.seed), "pilot", args.seed)
        verify(
            all(report[k] == warm[k] for k in ("parent", "archive", "initial", "source", "runtime", "protocol")),
            "different pilot",
        )
        report.update(pilot=proof, first_check=warm_start(warm, args.mode))
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = {}

    def persist():
        verify(proc.cpu_affinity() == [args.cpu], "different CPU")
        mem = proc.memory_info()
        report.update(
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=getattr(mem, "private", mem.rss) / 2**20,
        )
        write(args.output / "run.json", report)

    try:
        arrays, report["verify_archive"] = measured(fit.archive.arrays, path / "archive", ar)
        if pilot:
            report["control"], report["control_cost"] = measured(control.verify_inputs, state[0], norm, arrays)
            print("control", report["control"], flush=True)
            persist()
        prior = 0
        for length, order in roll.schedule(args.seed):
            if length != prior:
                data = roll.extract(arrays, order[0], length)
                exe, v = build((state, norm, data, *switches("paired")), length)
                report["builds"].append(v)
                if pilot:
                    try_stage(exe, state, norm, data, length, order, report)
                del data
                prior = length
                persist()
            if not pilot:
                state, row = epoch(exe, state, norm, arrays, order, length, args.mode, report, args.output)
                report["epochs"].append(row)
                report["completed"] += len(order)
                persist()
                print(
                    "epoch", row["epoch"], length, row["stats"]["total"], row["cpu_s"], report["peak_mib"], flush=True
                )
        verify(
            report["source"] == scripts(SOURCES)
            and sha(roll.PLAN) == roll.PROTOCOL
            and fit.archive.sealed(path / "archive")[1] == digest,
            "changed training code or archive",
        )
        persist()
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), steps=report["completed"]))
        r, receipt_sha = sealed(args.output, args.mode, args.seed)
        print("complete", receipt_sha, r["cpu_s"], r["wall_s"], r["peak_mib"], flush=True)
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), history=report, cpu_s=process_time() - c))
        raise
    finally:
        for x in arrays.values():
            fit.archive.close_mapping(x)


if __name__ == "__main__":
    run(opts)
