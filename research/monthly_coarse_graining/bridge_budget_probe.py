"""B12. Localize a first-update receipt mismatch without changing an optimizer or forecast."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import psutil


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", required=True, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    cli = options()
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_budget_fit as f
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = f.runtime(args)
    ids = f.identity(args)
    f.arc.trace.batch_parents.check_runtime(args, ids)
    seed = 71
    root, folder = args.root, args.output
    verify(folder.resolve().is_relative_to((root / f.b.BASE / "controls").resolve()), "controls path")
    pilot, digest = f.sealed(root / f.b.BASE / "pilot" / str(seed), "pilot", seed)
    path = root / f.arc.BASE / "archive"
    archive, a = f.arc.sealed(path)
    (parent, _), previous, q = f.origin.init(root, seed)
    wr, w, water = f.b.balance.readback(root / f.b.balance.BASE)
    soil = f.arc.arrays(path, archive)
    scale = f.b.calibrate(soil, water, wr)
    norm = f.b.day.normalization(archive)
    state = f.initial(parent, scale, seed)
    key = f.fit.fingerprint
    sources = f.scripts((*f.SOURCES, "bridge_budget_probe"))
    verify(
        f.encoded(scale) == pilot["scale"]
        and key(state) == pilot["initial"]
        and previous["archive"] == a
        and a == pilot["archive"]
        and w == pilot["water"]
        and q == pilot["parent"]
        and ident == pilot["runtime"],
        "pilot identity",
    )
    length, order = next(f.b.schedule(seed))
    data = f.b.extract(soil, water, order[0], length)
    args0 = (state, norm, scale, data)
    lower = jax.jit(f.b.update).lower(*args0, *f.switches("closed"))
    exe = lower.compile()
    folder.mkdir(parents=True, exist_ok=False)
    results = {}
    for mode in ("closed", "open", "penalty"):
        call = (*args0, *f.switches(mode))
        x = f.origin.execute(exe, *call)
        y = f.origin.execute(exe, *call)
        expected = f.origin.warm_start(pilot, mode)
        got = f.origin.receipt(x)
        verify(got == f.origin.receipt(y), "repeat")
        target = folder / (mode + ".npz")
        np.savez(target, **{f"v{i}": v for i, v in enumerate(jax.tree.leaves(x))})
        ref = next(t["stats"] for t in pilot["trials"] if t["mode"] == mode and t["length"] == length)
        stats = f.stats(np.asarray(x[1])[None], mode)
        diff = {k: float(stats[k] - ref[k]) for k in f.b.FIELDS if stats[k] != ref[k]}
        results[mode] = dict(
            receipt=got, expected=expected, same=got == expected, repeat=True, stats=stats, delta=diff, sha=sha(target)
        )
        print(mode, got == expected, got, diff, flush=True)
    mem = proc.memory_info()
    report = dict(
        **ids,
        runtime=ident,
        source=sources,
        pilot=digest,
        initial=key(state),
        data=key(data),
        order=key(order),
        args=key(args0),
        stablehlo=sha256(lower.as_text().encode()).hexdigest(),
        hlo=sha256(exe.as_text().encode()).hexdigest(),
        results=results,
        peak_commit_mib=mem.peak_pagefile / 2**20,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
    )
    write(folder / "run.json", report)
    write(folder / "complete.json", dict(run=sha(folder / "run.json")))
    print(report["hlo"], report["cpu_s"], report["peak_commit_mib"])


if __name__ == "__main__":
    run(cli)
