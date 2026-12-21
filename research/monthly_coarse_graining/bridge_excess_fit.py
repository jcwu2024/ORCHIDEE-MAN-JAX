"""Train only the registered B7 heads. Never pass post-1966 examples to the optimizer."""

import argparse
import os
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bridge_excess as head
from . import bridge_excess_cache as cache
from . import bridge_excess_score as score
from . import bridge_report as audit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(cache.SOURCES + ("bridge_excess_score", "bridge_report", "bridge_excess_fit")))
BATCH = 1160
EPOCHS = 20
LEARNING_RATE = 0.002
CLIP = 1.0
OPT = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LEARNING_RATE))
N = 58 * 5 * head.FIT_DAYS * 2
ORDER = ("w0", "b0", "w1", "b1")
FIELDS = ("total", "level", "occurrence", "positive_amount", "positive_fraction", "gradient_norm", "update_norm")


def data_arrays(sites, days, *, training):
    shape = (sites, len(cache.ARMS), days, 2)
    data = {k: np.empty((*shape, head.DIM), np.float64) for k in ("x", "physical")}
    data["target"] = np.empty(shape, np.float64)
    if not training:
        data.update(lit=np.empty(shape, bool), old=np.empty(shape, np.float64))
    return data


def split_site(train, test, i, packet):
    """Split the day axis before flattening the predictors. Preserve paired times."""
    for dst, take in ((train, slice(None, head.FIT_DAYS)), (test, slice(head.FIT_DAYS, None))):
        for k in dst:
            dst[k][i] = packet[k][:, take]


def load(folder, r):
    sites = r["sites"]
    selected = head.slots(sites)
    train = data_arrays(len(sites), head.FIT_DAYS, training=True)
    test = data_arrays(len(sites), head.N_DAYS - head.FIT_DAYS, training=False)
    for i, site in enumerate(sites):
        receipt = r["receipts"][site]
        packet = cache.trace.package.read_npz(folder / receipt["file"], receipt["sha"])
        cache.validate_arrays(packet, selected[site])
        split_site(train, test, i, packet)
    verify(train["target"].size == N and test["target"].size == 423400, "training or scoring count")
    verify(tuple(cache.ARMS) == score.ARMS and head.VARIANTS == score.PREDICTORS, "score contract")
    return train, test


def schedule(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(EPOCHS):
        yield rng.permutation(N).astype(np.int32).reshape(-1, BATCH)


def weights(p):
    return dict(zip(ORDER, jax.tree.leaves(p), strict=True))


def restore(folder, receipt):
    z = cache.trace.package.read_npz(folder / receipt["file"], receipt["sha"])
    expected = weights(head.initialize(43))
    verify(
        set(z) == set(expected)
        and all(v.shape == expected[k].shape and v.dtype == np.float64 and np.isfinite(v).all() for k, v in z.items()),
        "head structure",
    )
    return (z["w0"], z["b0"]), (z["w1"], z["b1"])


def save_npz(path, arrays):
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(file=path.name, sha=sha(path))


def step(state, inputs, target, mode):
    p, moments = state
    (loss, parts), grad = jax.value_and_grad(head.objective, has_aux=True)(p, inputs, target, mode)
    update, moments = OPT.update(grad, moments, p)
    new = optax.apply_updates(p, update)
    diagnostics = jnp.concatenate((loss[None], parts, jnp.stack((optax.tree.norm(grad), optax.tree.norm(update)))))
    return (new, moments), diagnostics


@partial(jax.jit, static_argnames=("mode",))
def epoch(state, x, target, permutation, mode):
    return jax.lax.scan(lambda s, i: step(s, x[i], target[i], mode), state, permutation)


@partial(jax.jit, static_argnames=("mode",))
def infer(p, x, mode):
    # This routine has no state update and never receives the target.
    return jax.lax.map(lambda batch: head.evaluate(p, batch, mode)[0], x.reshape(-1, BATCH, head.DIM))


def predict(p, examples, mode):
    verify(mode in head.VARIANTS, "unknown mode")
    features = examples["physical" if mode == "physical" else "x"]
    return np.asarray(infer(p, features, mode)).reshape(features.shape[:-1])


def audit_history(rows, mode):
    verify(
        rows.shape == (N // BATCH, len(FIELDS))
        and np.isfinite(rows).all()
        and np.all(rows >= 0)
        and (rows[:, 4] <= 1.0).all(),
        "invalid optimization record",
    )
    expected = rows[:, 1] if mode == "direct" else rows[:, 1:4].sum(axis=1)
    np.testing.assert_allclose(rows[:, 0], expected, atol=1e-12, rtol=1e-12)
    return dict(
        zip(FIELDS, rows.mean(axis=0).tolist(), strict=True),
        clipped=int(np.sum(rows[:, 5] > CLIP)),
        max_norm=float(rows[:, 5].max()),
    )


def key_arrays(data):
    return {k: sha256(memoryview(x).cast("B")).hexdigest() for k, x in data.items()}


def train_mode(args, mode, train, initial, process, folder):
    cpu, wall = process_time(), perf_counter()
    x = jax.device_put(train["physical" if mode == "physical" else "x"].reshape(-1, head.DIM))
    target = jax.device_put(train["target"].ravel())
    state = initial, OPT.init(initial)
    rows, batches, order = [], [], sha256()
    for index, perm in enumerate(schedule(args.seed), 1):
        before, t = process_time(), perf_counter()
        order.update(perm.tobytes())
        state, values = jax.block_until_ready(epoch(state, x, target, perm, mode))
        values = np.asarray(values)
        stats = audit_history(values, mode)
        verify(all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(state)), "nonfinite state")
        verify(int(state[1][1][0].count) == index * N // BATCH, "Adam count")
        rows.append(
            dict(
                seed=args.seed,
                mode=mode,
                epoch=index,
                updates=len(values),
                samples=N,
                order=sha256(perm.tobytes()).hexdigest(),
                **stats,
                cpu_s=process_time() - before,
                wall_s=perf_counter() - t,
            )
        )
        batches.append(values)
        verify(
            process.cpu_affinity() == [args.cpu] and process.memory_info().peak_wset / 2**20 < 3072, "resource bound"
        )
        if index in (1, 5, 10, EPOCHS):
            print(args.seed, mode, index, round(stats["total"], 5), round(process_time() - cpu, 2), flush=True)
    trained = save_npz(folder / f"{mode}.npz", weights(state[0]))
    history = save_npz(folder / f"{mode}_history.npz", {"batches": np.asarray(batches)})
    result = dict(
        final=trained,
        history=history,
        order=order.hexdigest(),
        epochs=rows,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
    )
    return result


def tables(report, test, predictions):
    out = score.score(
        report["seed"], report["sites"], report["arms"], test["target"], test["old"], test["lit"], predictions
    )
    out["epochs"] = [v for k in head.VARIANTS for v in report["fits"][k]["epochs"]]
    return out


def sealed(folder, seed):
    seal = read_json(folder / "complete.json")
    report = read_json(folder / "run.json", seal["run"])
    verify(
        report["seed"] == seed
        and report["protocol"] == head.PROTOCOL == sha(head.PLAN)
        and report["physics"] == cache.trace.replay.PHYSICS
        and report["source"] == scripts(SOURCES)
        and list(report["fits"]) == list(head.VARIANTS)
        and report["parameters"] == head.PARAMETERS
        and report["batch"] == BATCH
        and report["rate"] == LEARNING_RATE
        and report["clip"] == CLIP
        and len(report["sites"]) == 58
        and not (folder / "failure.json").exists(),
        "unsealed head",
    )
    for k, v in report["files"].items():
        audit.checked(folder / (k + ".tsv"), v["sha"])
    for v in report["fits"].values():
        restore(folder, v["final"])
        audit.checked(folder / v["history"]["file"], v["history"]["sha"])
        verify(len(v["epochs"]) == EPOCHS and v["order"] == report["fits"]["coupled"]["order"], "schedule mismatch")
    return report, seal["run"]


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    cache.trace.batch_parents.check_runtime(args, ids)
    verify(all(os.getenv(k) == v for k, v in cache.trace.replay.ENV.items()), "runtime flags")
    folder = args.root / cache.BASE / "cache" / str(args.seed)
    receipt, digest = cache.sealed(folder, args.seed)
    verify(receipt["runtime"] == ident, "different runtime")
    train, test = load(folder, receipt)
    initial = head.initialize(args.seed)
    verify(sum(v.size for v in jax.tree.leaves(initial)) == 1178 == head.PARAMETERS, "parameter count")
    args.output.mkdir(parents=True, exist_ok=False)
    r = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=head.PROTOCOL,
        seed=args.seed,
        cache=digest,
        checkpoint=receipt["checkpoint"],
        sites=receipt["sites"],
        arms=receipt["arms"],
        starting=save_npz(args.output / "initial.npz", weights(initial)),
        fields=FIELDS,
        parameters=head.PARAMETERS,
        batch=BATCH,
        rate=LEARNING_RATE,
        clip=CLIP,
        train=key_arrays(train),
        test=key_arrays(test),
        fits={},
    )
    try:
        for mode in head.VARIANTS:
            r["fits"][mode] = train_mode(args, mode, train, initial, proc, args.output)
            write(args.output / "run.json", r)
        del train
        predictions = {k: predict(restore(args.output, v["final"]), test, k) for k, v in r["fits"].items()}
        r["predictions"] = save_npz(args.output / "predictions.npz", predictions)
        scores = tables(r, test, predictions)
        r["gate"] = scores.pop("gate")
        r["files"] = {k: audit.save(args.output / (k + ".tsv"), rows) for k, rows in scores.items()}
        verify(scripts(SOURCES) == r["source"] and sha(folder / "run.json") == digest, "changed sources")
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), **r))
        raise
    r.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", sealed(args.output, args.seed)[1], r["gate"], r["cpu_s"], r["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
