"""B8a CPU training and sealed readback for matched daily soil predictors."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output", "archive"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--mode", choices=("carry", "masked"), required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seed", type=int, choices=(43, 71), required=True)
    cli.add_argument("--pilot", action="store_true", help="Timing and reproducibility control only")
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    opts = options()
    psutil.Process().cpu_affinity([opts.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bridge_soil_archive as archive
from . import bridge_soil_day as day
from . import compact_package, root_replay
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(
    dict.fromkeys(
        archive.SOURCES + ("bridge_soil_day", "bridge_soil_fit", "compact_package", "root_replay", "rooted_boundary")
    )
)
N = 58 * 5 * day.FIT_DAYS
BATCH, CHUNK, EPOCHS = 232, 5, 12
STEPS = N // BATCH
RATE = 0.002
FIELDS = ("total", *day.TERMS, "grad_norm", "update_norm")
OPT = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(RATE))
PARAMETERS = 16391


def schedule(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(EPOCHS):
        yield rng.permutation(N).astype(np.int32).reshape(-1, CHUNK, BATCH)


def fingerprint(tree):
    digest = sha256()
    for x in jax.tree.leaves(tree):
        a = np.asarray(x)
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def load_tree(path, digest, template):
    packet = compact_package.read_npz(path, digest)
    leaves, tree = jax.tree.flatten(template)
    verify(list(packet) == [str(i) for i in range(len(leaves))], "tree indexing")
    for value, ref in zip(packet.values(), leaves, strict=True):
        verify(value.shape == ref.shape and value.dtype == ref.dtype and np.isfinite(value).all(), "tree value")
    return jax.tree.unflatten(tree, list(packet.values()))


def state0(seed):
    p = day.initialize(seed)
    verify(sum(x.size for x in jax.tree.leaves(p)) == PARAMETERS, "parameter count")
    return p, OPT.init(p)


def save_state(path, state):
    leaves = jax.tree.leaves(state)
    verify(all(np.isfinite(v).all() for v in leaves), "nonfinite optimizer state")
    digest = compact_package.save_npz(path, {str(i): np.asarray(v) for i, v in enumerate(leaves)})
    other = load_tree(path, digest, state)
    verify(fingerprint(state) == fingerprint(other), "checkpoint roundtrip")
    return dict(file=path.name, sha=digest, weights=fingerprint(state[0]), state=fingerprint(state))


def restore(folder, r):
    last = r["epochs"][-1]["checkpoint"]
    state = load_tree(Path(folder) / last["file"], last["sha"], state0(r["seed"]))
    verify(
        int(state[1][1][0].count) == len(r["epochs"]) * STEPS
        and fingerprint(state) == last["state"]
        and fingerprint(state[0]) == last["weights"],
        "Adam or weight receipt",
    )
    return state[0]


def loss(p, norm, x, y, carry):
    pred = day.predict(p, norm, x, carry)
    terms = day.losses(pred, y)
    return terms.mean(), terms


def update(state, norm, examples, carry):
    def step(old, batch):
        p, moments = old
        (cost, terms), g = jax.value_and_grad(loss, has_aux=True)(p, norm, *batch, carry)
        u, moments = OPT.update(g, moments, p)
        p = optax.apply_updates(p, u)
        return (p, moments), jnp.concatenate((cost[None], terms, jnp.stack((optax.tree.norm(g), optax.tree.norm(u)))))

    return jax.lax.scan(step, state, examples)


def control(p, norm, x, y, carry):
    """Input shielding, actual physical replay, and AD on two continuously varying biases."""
    altered = x._replace(mc=0.41 - x.mc)
    predict = jax.jit(day.predict)
    q0 = predict(p, norm, x, False)
    q1 = predict(p, norm, altered, False)
    jax.tree.map(np.testing.assert_array_equal, q0, q1)
    pred = predict(p, norm, x, carry)
    for v in (pred, y):
        roots, h, g = jax.vmap(root_replay.day)(x.roots, v.profile)
        for got, expected in ((roots, v.roots), (h, v.h), (g, v.growth)):
            np.testing.assert_allclose(got, expected, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(got > 0, expected > 0)
    verify(np.isfinite(pred.mc).all() and pred.mc.min() >= -1e-12 and pred.mc.max() <= 0.41 + 1e-12, "storage range")

    def test_fn(offset):
        changed = dict(p)
        for i, (key, a) in enumerate((("storage", 15), ("out", 17))):
            w, b = p[key]
            changed[key] = w, b.at[a].add(offset[i])
        return loss(changed, norm, x, y, carry)[0]

    f = jax.jit(test_fn)
    g = jax.grad(test_fn)(jnp.zeros(2))
    h = 1e-5
    fd = np.array([(f(d * h) - f(-d * h)) / (2 * h) for d in np.eye(2)])
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-7)
    verify(np.isfinite(fd).all() and (np.abs(fd) > 1e-10).all(), "two active biases")
    return dict(
        gradient=np.asarray(g).tolist(),
        finite_difference=fd.tolist(),
        max_error=float(np.max(np.abs(g - fd))),
        masked_invariant=True,
        root_support=True,
    )


def history(v):
    verify(v.shape == (STEPS, len(FIELDS)) and np.isfinite(v).all() and (v >= 0).all(), "invalid update record")
    np.testing.assert_allclose(v[:, 0], v[:, 1:9].mean(1), atol=1e-12, rtol=1e-12)
    return dict(
        zip(FIELDS, v.mean(axis=0).tolist(), strict=True),
        clipped=int((v[:, -2] > 1).sum()),
        max_gradient=float(v[:, -2].max()),
    )


def sealed(folder, mode, seed):
    folder = Path(folder)
    receipt = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", receipt["run"])
    verify(
        mode in day.MODES
        and seed in day.SEEDS
        and r["mode"] == mode
        and r["seed"] == seed
        and r["protocol"] == sha(day.PLAN) == day.PROTOCOL
        and r["source"] == scripts(SOURCES)
        and r["physics"] == archive.trace.replay.PHYSICS
        and r["runtime"]["x64"]
        and r["backend"] == "cpu"
        and r["parameters"] == PARAMETERS
        and r["initial"] == fingerprint(state0(seed)[0])
        and not r["pilot"]
        and not (folder / "failure.json").exists()
        and r["batch"] == BATCH
        and r["learning_rate"] == RATE
        and r["fields"] == list(FIELDS)
        and r["completed"] == receipt["steps"] == EPOCHS * STEPS
        and len(r["epochs"]) == EPOCHS
        and r["control"]["masked_invariant"]
        and r["control"]["root_support"],
        "unverified B8a fit",
    )
    for i, (row, perm) in enumerate(zip(r["epochs"], schedule(seed), strict=True), 1):
        cp = row["checkpoint"]
        verify(
            row["order"] == fingerprint(perm)
            and row["epoch"] == i
            and row["steps"] == STEPS
            and row["exposures"] == N
            and cp["file"] == f"epoch{i:02d}.npz"
            and sha(folder / cp["file"]) == cp["sha"],
            "training order or state",
        )
        values = compact_package.read_npz(folder / f"updates{i:02d}.npz", row["history"])["values"]
        verify(history(values) == row["stats"], "training history")
        if i == 1:
            verify(fingerprint(values[:CHUNK]) == r["warm"]["history"], "warm steps")
    restore(folder, r)
    return r, receipt["run"]


def execute(exe, state, norm, batch, carry):
    return jax.block_until_ready(exe(state, norm, batch, carry))


def prepare(state, norm, arrays, seed, carry):
    batch = day.extract(arrays, next(schedule(seed))[0])
    x, y = jax.tree.map(lambda z: z[0], batch)
    checks, test = measured(control, state[0], norm, x, y, carry)
    inputs = (state, norm, batch, carry)
    lowered, build = measured(jax.jit(update).lower, *inputs)
    exe, compiler = measured(lowered.compile)
    first, warm = measured(execute, exe, *inputs)
    timings = []
    for _ in range(3):
        other, cost = measured(execute, exe, *inputs)
        verify(fingerprint(first) == fingerprint(other), "same-input trial")
        timings.append(cost)
    verify(int(first[0][1][1][0].count) == CHUNK and np.isfinite(first[1]).all(), "warmup finite")
    receipt = dict(
        control=checks,
        test=test,
        build=build,
        compile=compiler,
        temp_bytes=exe.memory_analysis().temp_size_in_bytes,
        warm=dict(cost=warm, history=fingerprint(first[1]), state=fingerprint(first[0]), repeats=timings),
    )
    print("control", checks, timings, flush=True)
    return exe, receipt


def epoch(index, perm, state, exe, norm, x, carry, r, path):
    c, t = process_time(), perf_counter()
    results = []
    before = after = 0.0
    for i, ids in enumerate(perm):
        read_start = perf_counter()
        data = day.extract(x, ids)
        step_start = perf_counter()
        state, out = execute(exe, state, norm, data, carry)
        end = perf_counter()
        out = np.asarray(out)
        verify(np.isfinite(out).all(), ("nonfinite update", index, i))
        if index == 1 and i == 0:
            verify(
                r["warm"]["history"] == fingerprint(out) and r["warm"]["state"] == fingerprint(state),
                "different pilot and update",
            )
        before += step_start - read_start
        after += end - step_start
        results.append(out)
    verify(int(state[1][1][0].count) == index * STEPS, "Adam count")
    values = np.concatenate(results)
    stats = history(values)
    history_sha = compact_package.save_npz(path / f"updates{index:02d}.npz", dict(values=values))
    saved = save_state(path / f"epoch{index:02d}.npz", state)
    row = dict(
        epoch=index,
        steps=STEPS,
        exposures=N,
        order=fingerprint(perm),
        history=history_sha,
        checkpoint=saved,
        stats=stats,
        extract_wall_s=before,
        step_wall_s=after,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
    )
    return state, row


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    archive.trace.batch_parents.check_runtime(args, ids)
    ar, digest = archive.sealed(args.archive)
    verify(sha(day.PLAN) == day.PROTOCOL == ar["protocol"] and ar["runtime"] == ident, "different archive")
    arrays, cost = measured(archive.arrays, args.archive, ar)
    norm = day.normalization(ar)
    state = state0(args.seed)
    carry = np.asarray(args.mode == "carry")
    source = scripts(SOURCES)
    r = dict(
        **ids,
        runtime=ident,
        source=source,
        protocol=day.PROTOCOL,
        mode=args.mode,
        seed=args.seed,
        archive=digest,
        pilot=args.pilot,
        initial=fingerprint(state[0]),
        parameters=PARAMETERS,
        fields=FIELDS,
        completed=0,
        epochs=[],
        sites=ar["sites"],
        arms=ar["arms"],
        batch=BATCH,
        learning_rate=RATE,
        archive_check=cost,
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    def persist():
        verify(proc.cpu_affinity() == [args.cpu], "CPU affinity")
        mem = proc.memory_info()
        r.update(
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=getattr(mem, "private", mem.rss) / 2**20,
        )
        write(out / "run.json", r)

    try:
        exe, receipt = prepare(state, norm, arrays, args.seed, carry)
        r.update(receipt)
        persist()
        if not args.pilot:
            for i, perm in enumerate(schedule(args.seed), 1):
                state, row = epoch(i, perm, state, exe, norm, arrays, carry, r, out)
                r["epochs"].append(row)
                r["completed"] = i * STEPS
                persist()
                print(
                    args.mode,
                    args.seed,
                    i,
                    round(row["stats"]["total"], 6),
                    round(row["cpu_s"], 2),
                    round(r["peak_mib"], 1),
                    round(r["private_mib"], 1),
                    flush=True,
                )
        verify(source == scripts(SOURCES) and archive.sealed(args.archive)[1] == digest, "changed code or input")
        persist()
        write(out / "complete.json", dict(run=sha(out / "run.json"), steps=r["completed"]))
        if not args.pilot:
            sealed(out, args.mode, args.seed)
        print("complete", sha(out / "run.json"), r["cpu_s"], r["peak_mib"], flush=True)
    except Exception as err:
        write(out / "failure.json", dict(reason=repr(err), history=r, cpu_s=process_time() - c))
        raise
    finally:
        for m in arrays.values():
            archive.close_mapping(m)


if __name__ == "__main__":
    run(opts)
