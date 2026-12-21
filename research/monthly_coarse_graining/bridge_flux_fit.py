"""B14b water flux feedback experiment, local single-core training and sealed verification."""

import argparse
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--mode", choices=("pilot", "aux", "coupled"), required=True)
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

from . import bridge_flux as b
from . import bridge_flux_cache as cache
from . import bridge_flux_control as control
from . import bridge_nodes_archive as archive
from . import bridge_nodes_fit as parentfit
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
        (*parentfit.SOURCES, *cache.SOURCES, "flux_replay", "bridge_flux", "bridge_flux_control", "bridge_flux_fit")
    )
)
PARAMETERS = b.PARAMETERS
STAGES = tuple(k for k, _ in b.roll.STAGES)
TIED = ("archive", "nodes", "labels", "parent", "initial", "protocol", "source", "runtime", "dz", "sites", "arms")


def switches(mode):
    verify(mode in b.MODES, "B14b mode")
    return (np.bool_(mode == "coupled"),)


def stats(values, mode):
    switches(mode)
    verify(
        values.ndim == 2 and values.shape[1] == len(b.FIELDS) and len(values) > 0 and values.dtype == np.float64,
        "B14b history",
    )
    verify(np.isfinite(values).all() and (values >= 0).all(), "B14b nonfinite loss or norm")
    ix = b.FIELDS.index
    end = 1 + len(b.TERMS)
    verify(end == 29 and ix("gate_miss") == end, "B14b terms")
    np.testing.assert_allclose(values[:, 0], values[:, 1:end].mean(axis=1), atol=1e-12, rtol=1e-12)
    verify(
        all(
            values[:, ix(k)].max() <= 1.0
            for k in ("gate_miss", "mean_gain", "clipped_node_rate", "negative_demand_rate")
        )
        and (values[:, ix("nonpositive") : ix("root_sum")] == 0).all()
        and values[:, ix("root_sum")].max() <= 1e-10,
        "B14b state or bounds",
    )
    return dict(
        zip(b.FIELDS, values.mean(axis=0).tolist(), strict=True),
        max_gradient=float(values[:, -2].max()),
        clipped=int((values[:, -2] > 1).sum()),
        maxima={k: float(values[:, ix(k)].max()) for k in b.STATS},
    )


def initial(parent, seed):
    p = b.initialize(parent, seed)
    return p, b.OPT.init(p)


def template(meta):
    seed = meta["seed"]
    return initial(b.parent.initialize(b.day.initialize(seed), seed), seed)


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
        and r["archive"] == archive.cap.ARCHIVE
        and all(len(r[k]) == 64 for k in ("nodes", "labels", "parent"))
        and len(r["dz"]) == 11
        and r["runtime"]["x64"]
        and r["backend"] == "cpu"
        and r["parameters"] == PARAMETERS
        and r["fields"] == list(b.FIELDS)
        and r["learning_rate"] == b.RATE
        and tuple(r["arms"]) == b.ARMS
        and len(set(r["sites"])) == 58
        and tuple(t["length"] for t in r["builds"]) == STAGES
        and not (folder / "failure.json").exists(),
        "invalid B14b receipt",
    )
    if mode == "pilot":
        check = r["control"]
        verify(
            not r["epochs"]
            and not r["completed"]
            and max(check["previous"].values()) <= control.ATOL
            and all(max(d.values()) <= control.ATOL for d in check["carried"].values())
            and max(check["first"].values()) <= control.ATOL
            and len(r["gradient"]["differences"]) == 3
            and any(x["changed"] == 0 for x in r["gradient"]["differences"])
            and np.isclose(r["gradient"]["ad"], r["gradient"]["jvp"], atol=1e-10, rtol=1e-8)
            and all(
                np.isclose(x["fd"], r["gradient"]["ad"], rtol=1e-5, atol=2e-7)
                for x in r["gradient"]["differences"]
                if not x["changed"]
            )
            and [(t["length"], t["mode"]) for t in r["trials"]] == [(n, k) for n in STAGES for k in b.MODES]
            and all(t["repeat"] for t in r["trials"])
            and all(all(max(v.values()) <= control.ATOL for v in t["clock"]["roots"].values()) for t in r["builds"]),
            "B14b pilot controls",
        )
    else:
        verify(
            r["completed"] == b.STEPS and len(r["epochs"]) == b.EPOCHS and r["pilot"] and not r["trials"], "B14b length"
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
                "B14b epoch order or exposure",
            )
            values = fit.compact_package.read_npz(folder / f"updates{i:02d}.npz", row["history"])["values"]
            verify(len(values) == len(order) and row["stats"] == stats(values, mode), "B14b online history")
            if i == 1:
                verify(fit.fingerprint(values[0]) == r["first_check"]["history"], "B14b warm start")
            origin.read_state(folder, row, model, steps)
        verify(steps == b.STEPS, "B14b step count")
    return r, marker["run"]


def verified(root, mode, seed):
    root = Path(root)
    base = root / b.BASE
    pilot, pilot_sha = sealed(base / "pilot" / str(seed), "pilot", seed)
    meta, digest = sealed(base / "fit" / mode / str(seed), mode, seed)
    parent, parent_sha, p = parentfit.verified(root, "linked", seed)
    lab, label_sha = cache.sealed(root)
    soil, soil_sha = arc.sealed(root / arc.BASE / "archive")
    nodes, node_sha, _ = archive.sealed(root)
    balance, _ = archive.wb.sealed(root / archive.wb.BASE)
    verify(
        all(pilot[k] == meta[k] for k in TIED)
        and meta["pilot"] == pilot_sha
        and meta["first_check"] == origin.warm_start(pilot, mode)
        and meta["parent"] == parent_sha
        and meta["nodes"] == node_sha == parent["nodes"] == lab["sources"]["nodes"]
        and meta["labels"] == label_sha
        and lab["sources"]["soil"] == soil_sha
        and meta["dz"] == b.grid(balance).tolist()
        and meta["archive"] == soil_sha == nodes["archive"] == parent["archive"]
        and meta["initial"] == fit.fingerprint(initial(p, seed))
        and all(meta[k] == nodes[k] == soil[k] == parent[k] == lab[k] for k in ("runtime", "sites", "arms")),
        "B14b ancestry",
    )
    return meta, digest, restore(base / "fit" / mode / str(seed), meta)


def build(args, length):
    lowered, setup = measured(jax.jit(b.update).lower, *args)
    exe, cost = measured(lowered.compile)
    row = dict(length=length, lower=setup, compile=cost, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
    print("compiled", length, cost["cpu_s"], row["temp_bytes"], flush=True)
    return exe, row


def pilot_stage(exe, state, norm, dz, data, length, order, r):
    x, _ = data
    row = r["builds"][-1]
    row["clock"], row["clock_cost"] = measured(control.clock, state[0], norm, dz, x, length)
    for mode in b.MODES:
        args = (state, norm, dz, data, *switches(mode))
        first, cold = measured(origin.execute, exe, *args)
        second, warm = measured(origin.execute, exe, *args)
        sig = origin.receipt(first)
        verify(sig == origin.receipt(second) and int(first[0][1][1][0].count) == 1, "B14b pilot reproducibility")
        info = stats(np.asarray(second[1])[None], mode)
        r["trials"].append(
            dict(mode=mode, length=length, steps=len(order), cold=cold, warm=warm, receipt=sig, repeat=True, stats=info)
        )
        print("pilot", mode, length, warm, info["grad_norm"], flush=True)


def epoch(exe, state, norm, dz, soil, nodes, labels, order, length, report, folder):
    start, t = process_time(), perf_counter()
    k = len(report["epochs"]) + 1
    mode = report["mode"]
    flags = switches(mode)
    history = []
    fetch = updates = 0.0
    for index, windows in enumerate(order, 1):
        before = perf_counter()
        data = b.extract(soil, nodes, labels, windows, length)
        middle = perf_counter()
        state, result = origin.execute(exe, state, norm, dz, data, *flags)
        after = perf_counter()
        fetch += middle - before
        updates += after - middle
        if k == 1 and index == 1:
            verify(origin.receipt((state, result)) == report["first_check"], "B14b pilot first update changed")
        v = np.asarray(result)
        verify(
            np.isfinite(v).all()
            and v[b.FIELDS.index("root_sum")] <= 1e-10
            and not v[b.FIELDS.index("nonpositive") : b.FIELDS.index("root_sum")].any(),
            ("B14b invalid step", k, index),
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
    ledger = root / archive.wb.BASE
    ar, digest = arc.sealed(path)
    previous, ancestor, parent = parentfit.verified(root, "linked", seed)
    pilot = mode == "pilot"
    verify(
        sha(b.PLAN) == b.PROTOCOL
        and args.output.resolve() == (root / b.BASE / ("pilot" if pilot else "fit/" + mode) / str(seed)).resolve(),
        "B14b path/plan",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    soil, nodes, labels = {}, {}, {}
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
        learning_rate=b.RATE,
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
        (nr, nsha, records), report["verify_capture"] = measured(archive.sealed, root)
        wr, wsha = archive.wb.sealed(ledger)
        (lr, lsha), report["verify_cache"] = measured(cache.sealed, root)
        verify(
            nr["summary"]["incompatible"] == 0
            and nr["summary"]["saturated_above"] == 0
            and previous["archive"] == wr["b8"]["run"] == nr["archive"] == digest == lr["sources"]["soil"]
            and nsha == previous["nodes"] == lr["sources"]["nodes"]
            and wsha == nr["water"] == lr["sources"]["water"]
            and tuple(ar["arms"]) == b.ARMS
            and ar["runtime"] == ident
            and all(previous[k] == wr[k] == ar[k] == nr[k] == lr[k] for k in ("sites", "arms", "runtime")),
            "B14b inconsistent training sources or incompatible nodes",
        )
        soil, report["verify_archive"] = measured(arc.arrays, path, ar)
        nodes, report["verify_nodes"] = measured(archive.arrays, root, nr, records)
        labels, report["verify_labels"] = measured(cache.arrays, root, lr)
        timings = {
            Path(m.filename): Path(m.filename).stat().st_mtime_ns
            for m in (*soil.values(), *nodes.values(), *labels.values())
        }
        dz = b.grid(wr)
        report.update(dz=dz.tolist(), nodes=nsha, labels=lsha)
        verify(report["dz"] == previous["dz"], "B14b source grid changed")
        norm = b.day.normalization(ar)
        state = initial(parent, seed)
        report.update(initial=fit.fingerprint(state))
        if pilot:
            _, first = next(b.schedule(seed))
            report["control"], report["control_cost"] = measured(
                control.validate, state[0], parent, norm, dz, soil, nodes, labels, first[0]
            )
            x, _ = b.extract(soil, nodes, labels, first[0], 20)
            report["gradient"], report["gradient_cost"] = measured(control.gradient, state[0], norm, dz, x)
            print("control", report["control"], report["gradient"], flush=True)
        else:
            warm, proof = sealed(root / b.BASE / "pilot" / str(seed), "pilot", seed)
            verify(all(warm[k] == report[k] for k in TIED), "B14b pilot mismatch")
            report.update(pilot=proof, first_check=origin.warm_start(warm, mode))
        persist()
        prior = 0
        for length, order in b.schedule(seed):
            if length != prior:
                data = b.extract(soil, nodes, labels, order[0], length)
                exe, row = build((state, norm, dz, data, *switches("coupled")), length)
                report["builds"].append(row)
                if pilot:
                    pilot_stage(exe, state, norm, dz, data, length, order, report)
                del data
                prior = length
                persist()
            if not pilot:
                state, row = epoch(exe, state, norm, dz, soil, nodes, labels, order, length, report, args.output)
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
            and archive.sealed(root)[1] == nsha
            and cache.sealed(root)[1] == lsha
            and parentfit.sealed(root / b.parent.BASE / "fit" / "linked" / str(seed), "linked", seed)[1] == ancestor
            and all(x.stat().st_mtime_ns == v for x, v in timings.items()),
            "B14b training code or input changed",
        )
        persist()
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), steps=report["completed"]))
        r, receipt = sealed(args.output, mode, seed)
        print("complete", receipt, r["cpu_s"], r["wall_s"], r["peak_mib"], r["peak_commit_mib"], flush=True)
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), history=report, cpu_s=process_time() - c))
        raise
    finally:
        for x in (*soil.values(), *nodes.values(), *labels.values()):
            arc.close_mapping(x)


if __name__ == "__main__":
    run(opts)
