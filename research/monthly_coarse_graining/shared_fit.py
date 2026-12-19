"""Fit one daily boundary across independent sites with continuous multiyear gradients.

The primary training schedule is balanced by site and parameter arm.
Conditional training sees prescribed canopy states. Joint training accepts
targets only in the loss, and integrates the canopy from the restart once.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_joint as joint
from . import shared_data as data
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = package.SOURCES + (
    "compact_run",
    "compact_sites",
    "archive_panel",
    "panel_labels",
    "daily_canopy",
    "daily_labels",
    "daily_reduced",
    "daily_boundary",
    "daily_fit",
    "daily_joint",
    "shared_data",
    "shared_fit",
)


def conditional_objective(p, norm, s):
    import jax.numpy as jnp

    pred = fit.predict(p, norm, s)
    parts = fit.loss_terms(pred, s.target, norm, s.moisture, s.roots)
    miss = jnp.sum((pred.logit > 0.0) != (s.target.humrel > 1e-8))
    return parts.mean(), (parts, miss[None])


def save_tree(path, tree):
    import jax

    return package.save_npz(path, {f"leaf{i}": x for i, x in enumerate(jax.device_get(jax.tree.leaves(tree)))})


def load_tree(path, digest, template):
    import jax

    saved = package.read_npz(path, digest)
    shapes, spec = jax.tree.flatten(template)
    verify(len(saved) == len(shapes), "optimizer structure")
    values = [saved[f"leaf{i}"] for i in range(len(saved))]
    for x, y in zip(shapes, values, strict=True):
        verify(x.shape == y.shape and x.dtype == y.dtype and np.isfinite(y).all(), "optimizer value")
    return jax.device_put(jax.tree.unflatten(spec, values))


def start_weights(args, dataset, config):
    import jax

    from .daily_boundary import initialize

    if args.fit is None:
        verify(args.step is None, "training step without a fit")
        return initialize(**config), jax.device_put(dataset.normalizer()), None
    r = json.loads((args.fit / "run.json").read_bytes())
    verify(r["roster"] == dataset.roster and r["kind"] == "conditional", "unmatched pretraining cohort")
    verify(r["source"] == scripts(SOURCES) and r["network"] == config, "pretraining code or architecture")
    verify(r["days"] <= dataset.count, "pretraining beyond requested horizon")
    p, norm, start = fit.load_fit(args.fit, args.step)
    verify(start["step"] > 0, "missing pretraining")
    return p, norm, start


def resume_training(folder, contract, moments, load_fit=fit.load_fit):
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(r["contract"] == contract and r["completed"] == len(r["history"]), "incompatible training continuation")
    p, norm, ck = load_fit(folder)
    meta = r["checkpoints"][str(ck["step"])]
    mom = load_tree(folder / meta["optimizer"], meta["optimizer_sha"], moments)
    return p, norm, mom, r["history"], dict(run=sha(raw), step=ck["step"], optimizer=meta["optimizer_sha"])


def optimizer(rate):
    import jax
    import optax

    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))

    @jax.jit
    def update(p, moments, g):
        v, new = opt.update(g, moments, p)
        return optax.apply_updates(p, v), new, optax.tree.norm(g), optax.tree.norm(v)

    return opt.init, update


def steps(dataset, epochs, seed, batch):
    """An incomplete final minibatch stays in its own epoch."""
    epoch_size = len(dataset.rows) * len(fit.FIT_ARMS)
    seq = data.schedule(list(dataset.rows), epochs, seed)
    verify(0 < batch <= epoch_size, "batch")
    for epoch in range(1, epochs + 1):
        for start in range(0, epoch_size, batch):
            yield epoch, [next(seq) for _ in range(min(batch, epoch_size - start))]


def train(
    args,
    proc,
    record,
    dataset,
    initial,
    get,
    objective,
    tasks,
    start_clock,
    *,
    sources=SOURCES,
    recheck=None,
    restore=fit.restore,
    load_fit=fit.load_fit,
):
    import jax

    t, c = start_clock
    dest = args.output
    p, norm = initial
    init, update = optimizer(args.rate)
    moments = init(p)
    contract = {k: record[k] for k in ("source", "network", "roster", "kind", "days", "starting", "physics")}
    contract.update(
        experiment=record.get("experiment"),
        seed=args.seed,
        rate=args.rate,
        batch=args.batch,
        emphasis=args.emphasis,
        schedule=sha(json.dumps(tasks).encode()),
    )
    record.update(contract=contract, checkpoints={}, history=[], parameters=sum(x.size for x in jax.tree.leaves(p)))
    if args.resume:
        p, norm, moments, record["history"], record["resume"] = resume_training(
            args.resume, contract, moments, load_fit
        )
    offset = len(record["history"])
    verify(0 <= offset < len(tasks), "no pending updates")
    dest.mkdir(exist_ok=False, parents=True)
    grad = jax.value_and_grad(objective, has_aux=True)
    first = jax.device_put(get(*tasks[offset][1][0]))
    record.update(load_cpu_s=process_time() - c)
    exe, record["build"] = compile_checked(grad, p, norm, *first)
    del first
    print("built", record["parameters"], record["build"], flush=True)

    def checkpoint(i):
        name, opt = f"weights-{i:05d}.npz", f"optimizer-{i:05d}.npz"
        digest = fit.save(dest / name, p, norm)
        od = save_tree(dest / opt, moments)
        jax.tree.map(np.testing.assert_array_equal, (p, norm), restore(dest / name, digest, record["network"]))
        jax.tree.map(np.testing.assert_array_equal, moments, load_tree(dest / opt, od, moments))
        record["checkpoints"][str(i)] = dict(file=name, sha=digest, optimizer=opt, optimizer_sha=od)
        record.update(
            completed=i,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
        )
        write(dest / "run.json", record)

    checkpoint(offset)
    for i, (epoch, keys) in enumerate(tasks[offset:], offset + 1):
        tick, work = perf_counter(), process_time()
        gradients, rows = [], []
        for key in keys:
            try:
                item = jax.device_put(get(*key))
                ((loss, (parts, summary)), g), timing = execute(exe, p, norm, *item)
                verify(
                    np.isfinite(loss) and np.isfinite(parts).all() and np.isfinite(summary).all(),
                    "nonfinite trajectory",
                )
                gradients.append(g)
                rows.append(dict(key=key, loss=float(loss), parts=parts.tolist(), stats=summary.tolist(), **timing))
                del item
            except Exception as exc:
                write(
                    dest / "failure.json",
                    dict(
                        step=i,
                        epoch=epoch,
                        key=key,
                        last_saved=record["completed"],
                        error=f"{type(exc).__name__}: {exc}",
                    ),
                )
                raise
        avg = jax.tree.map(lambda *gs: sum(gs) / len(gs), *gradients)
        p, moments, gn, dn = jax.block_until_ready(update(p, moments, avg))
        verify(np.isfinite(gn) and np.isfinite(dn), "nonfinite gradient or update")
        row = dict(
            step=i,
            epoch=epoch,
            examples=rows,
            loss=float(np.mean([r["loss"] for r in rows])),
            norm=float(gn),
            update=float(dn),
            cpu_s=process_time() - work,
            wall_s=perf_counter() - tick,
        )
        record["history"].append(row)
        if i in (1, 5, 10, len(tasks)) or i % args.save_every == 0 or tasks[i][0] != epoch:
            checkpoint(i)
            print(i, epoch, key, row["loss"], row["norm"], row["cpu_s"], record["peak_mib"], flush=True)
    verify(scripts(sources) == record["source"], "source changed while training")
    current = data.roster(args.panel, "train", args.prefix) if recheck is None else recheck()
    verify(current == dataset.roster, "training data changed")
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes()), updates=len(tasks)))


def setup(args):
    begin = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(args.epochs > 0 and 0 < args.rate < 0.05 and args.emphasis > 0 and args.save_every > 0, "settings")
    config = dict(seed=args.seed, width=args.width, memory=args.memory)
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(SOURCES),
        network=config,
        days=args.years * 365,
        epochs=args.epochs,
        batch=args.batch,
        rate=args.rate,
        emphasis=args.emphasis,
    )
    dataset = data.Training(
        args.panel, ident, record["physics"], args.years, args.prefix, args.case_cache, args.example_cache
    )
    record["roster"] = dataset.roster
    print("training sites", len(dataset.rows), "of", len(dataset.roster["rows"]), flush=True)
    return proc, record, dataset, begin


def run(args):
    proc, record, dataset, begin = setup(args)
    p, norm, start = start_weights(args, dataset, record["network"])
    record.update(starting=start, arms=list(fit.FIT_ARMS))
    if start is None:
        record.update(kind="conditional", components=fit.COMPONENTS, summary=["supply_gate_misses"])
        get, objective = dataset.conditional, conditional_objective
    else:
        record.update(kind="joint", components=joint.TERMS, summary=joint.SUMMARY)
        get = dataset.coupled

        def objective(p, norm, *a):
            return joint.objective(p, norm, *a, args.emphasis)

    tasks = list(steps(dataset, args.epochs, args.seed, args.batch))
    train(args, proc, record, dataset, (p, norm), get, objective, tasks, begin)


def inputs(parser):
    for key in ("root", "cache", "output", "panel"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--fit", type=Path, help="conditional weights for joint training")
    parser.add_argument("--step", type=int)
    parser.add_argument("--resume", type=Path, help="resume into a new directory under the identical training contract")
    parser.add_argument("--prefix", type=int, help="first N scheduled training sites for development only")
    parser.add_argument("--years", type=int, default=6)
    parser.add_argument("--case-cache", type=int, default=8)
    parser.add_argument("--example-cache", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--memory", type=int, default=48)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--emphasis", type=float, default=1.0)
    parser.add_argument("--cpu", type=int, default=10)
    return parser


if __name__ == "__main__":
    run(inputs(argparse.ArgumentParser(description=__doc__)).parse_args())
