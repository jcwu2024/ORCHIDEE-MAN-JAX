"""B26. Verify and export the elementwise mean of four epoch ends within a single M48 run."""

import argparse
import math
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_trials as registry
from . import shared_fit, training_replay
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_MEAN_PROTOCOL.md")
PLAN_SHA = "1efd9fba12d08d4f1a36f5664edd986f2f36305e9c3c5f24387f4b14f70dd42f"
PARENTS = {"mean8": "joint", "mean20": "joint20"}
STEPS = (58, 116, 174, 232)
BASE = registry.BASE.parent / "mean"
LAYOUT = (
    "task",
    "mode",
    "variant",
    "roster",
    "arms",
    "starting",
    "days",
    "epochs",
    "rate",
    "batch",
    "network",
    "parameters",
    "control",
)


def options():
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--name", choices=PARENTS, required=True)
    parser.add_argument("--seed", type=int, choices=registry.SEEDS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(training_replay.ENV)
    return args


def location(root, name, seed):
    verify(name in PARENTS and seed in registry.SEEDS, "B26 registered path")
    return Path(root) / BASE / name / str(seed)


def arithmetic(arrays):
    """Chronological double-precision addition with an independent full-precision sum."""
    leaves = [np.asarray(a) for a in arrays]
    verify(
        len(leaves) == 4
        and all(a.dtype == np.float64 and a.shape == leaves[0].shape and np.isfinite(a).all() for a in leaves),
        "four same-shape finite float64 leaves",
    )
    a, b, c, d = leaves
    mean = (((a + b) + c) + d) / 4.0
    np.testing.assert_array_equal((((d + d) + d) + d) / 4.0, d)
    check = np.fromiter(
        (math.fsum(values) / 4.0 for values in zip(*(x.flat for x in leaves), strict=True)),
        dtype=np.float64,
        count=a.size,
    ).reshape(a.shape)
    gap = float(np.max(abs(check - mean), initial=0))
    verify(np.isfinite(mean).all() and gap <= 1e-12, "B26 independent arithmetic check")
    return mean, gap


def reduce_models(models):
    import jax

    verify(tuple(models) == STEPS, "fixed epoch-end order")
    columns = {}
    layout, reference = None, None
    for step, (p, norm) in models.items():
        values, kind = jax.tree.flatten(p)
        if reference is None:
            layout, reference = kind, norm
        else:
            verify(kind == layout and jax.tree.structure(reference) == jax.tree.structure(norm), "B26 parameter layout")
            jax.tree.map(np.testing.assert_array_equal, reference, norm)
        columns[step] = values
    means, gaps = zip(*(arithmetic(v) for v in zip(*columns.values(), strict=True)), strict=True)
    distances = {
        str(k): float(np.sqrt(sum(np.square(x - np.asarray(y)).sum() for x, y in zip(means, values, strict=True))))
        for k, values in columns.items()
    }
    verify(all(math.isfinite(x) for x in distances.values()), "B26 finite weight dispersion")
    return (
        jax.tree.unflatten(layout, means),
        reference,
        dict(max_abs_fsum=max(gaps), entries=sum(int(a.size) for a in means), leaves=len(means), distances=distances),
    )


def check_parent(meta, proof, name, seed):
    verify(
        name in PARENTS
        and seed in registry.SEEDS
        and proof["name"] == PARENTS[name]
        and proof["seed"] == seed
        and proof["nlong"] == (8 if name == "mean8" else 20)
        and proof["step"] == meta["completed"] == 232
        and meta["epochs"] == 4
        and meta["objective"] == "joint"
        and meta["contract"]["coefficients"] == [1, 1]
        and len(meta["history"]) == 232
        and all(str(step) in meta["checkpoints"] for step in STEPS)
        and all(row["step"] == i and row["epoch"] == (i - 1) // 58 + 1 for i, row in enumerate(meta["history"], 1)),
        "B26 certified joint parent and four completed epochs",
    )


def derive(root, name, seed, ident):
    from . import rooted_boundary

    verify(sha(PLAN) == PLAN_SHA and name in PARENTS, "B26 fixed design")
    path, meta, _, ck, proof = registry.accepted(root, PARENTS[name], seed, ident)
    check_parent(meta, proof, name, seed)
    loaded, parts = {}, {}
    for step in STEPS:
        item = meta["checkpoints"][str(step)]
        verify(
            item["file"] == f"weights-{step:05d}.npz" and sha(path / item["file"]) == item["sha"], "B26 parent weights"
        )
        loaded[step] = rooted_boundary.restore(path / item["file"], item["sha"], meta["network"])
        parts[str(step)] = item["sha"]
    p, norm, accuracy = reduce_models(loaded)
    verify(accuracy["entries"] == 34512 and parts["232"] == ck["weights"], "B26 M48 dimensions")
    source = {**meta["source"], **scripts(("bridge_mean_fit",))}
    contract = dict(
        meta["contract"],
        protocol=PLAN_SHA,
        parent_protocol=proof["protocol"],
        source=source,
        objective=name,
        derived_from=proof["report"],
        epoch_ends=list(STEPS),
    )
    spec = dict(
        **{k: meta[k] for k in LAYOUT},
        contract=contract,
        objective=name,
        format=1,
        source=source,
        completed=232,
        derived=True,
        additional_updates=0,
        resumable=False,
        parent=proof,
        parent_path=str(path),
        components=parts,
        accuracy=accuracy,
        runtime=ident,
    )
    return spec, p, norm


def reload_export(folder, record, digest, expected):
    import jax

    from . import rooted_boundary

    ck = record["checkpoints"]
    verify(
        set(ck) == {"232"}
        and set(ck["232"]) == {"file", "sha"}
        and ck["232"]["file"] == "weights-00232.npz"
        and not record["resumable"],
        "B26 derived prediction-only export",
    )
    p, norm, read = rooted_boundary.load_fit(folder)
    verify(
        read == dict(report=digest, step=232, weights=ck["232"]["sha"], network=record["network"]), "B26 weight loader"
    )
    jax.tree.map(np.testing.assert_array_equal, expected, (p, norm))


def verify_fit(root, folder):
    folder = Path(folder)
    name, seed = folder.parent.name, int(folder.name)
    verify(folder.resolve() == location(root, name, seed).resolve(), "B26 registered export")
    digest = sha(folder / "run.json")
    r = read_json(folder / "run.json", digest)
    verify(
        not (folder / "failure.json").exists()
        and read_json(folder / "complete.json") == dict(run=digest, updates=232)
        and r["physics"] == training_replay.PHYSICS,
        "B26 sealed derived export",
    )
    spec, p, norm = derive(root, name, seed, r["runtime"])
    verify(all(r[k] == v for k, v in spec.items()), "B26 parent or recipe changed")
    reload_export(folder, r, digest, (p, norm))
    return r


def run(args):
    from . import batch_parents

    start, tick = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    batch_parents.check_runtime(args, ids)
    path = args.output
    verify(
        path.resolve() == location(args.root, args.name, args.seed).resolve() and not path.exists(), "fresh B26 folder"
    )
    spec, p, norm = derive(args.root, args.name, args.seed, ident)
    path.mkdir(parents=True, exist_ok=False)
    try:
        entry = "weights-00232.npz"
        checkpoint = dict(file=entry, sha=shared_fit.fit.save(path / entry, p, norm))
        record = dict(**ids, **spec, checkpoints={"232": checkpoint})
        write(path / "run.json", record)
        reload_export(path, record, sha(path / "run.json"), (p, norm))
        record.update(
            cpu_s=process_time() - tick,
            wall_s=perf_counter() - start,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
        )
        verify(proc.cpu_affinity() == [args.cpu] and sha(PLAN) == PLAN_SHA, "B26 unchanged CPU and design")
        write(path / "run.json", record)
        digest = sha(path / "run.json")
        reload_export(path, record, digest, (p, norm))
        write(path / "complete.json", dict(run=digest, updates=232))
        print(args.name, args.seed, digest, record["accuracy"], record["cpu_s"], flush=True)
    except Exception as exc:
        write(path / "failure.json", dict(reason=repr(exc), cpu_s=process_time() - tick))
        raise


if __name__ == "__main__":
    run(options())
