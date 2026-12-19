"""Small CPU-only development runs of the daily direct and within-day feedback heads."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .paired_cost import pin


def scripts(names):
    return {name: sha(Path(__file__).with_name(name + ".py").read_bytes()) for name in names}


def identity(args):
    import jax
    import numpy as np
    import optax

    import jax_orchidee

    return dict(
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip(),
        platform=platform.platform(),
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        optax=optax.__version__,
        precision="float64",
        backend=jax.default_backend(),
    )


def draw(seed, lengths, length, size, count):
    """Three parts 109 to one part 359 when both are included; uniform within site."""
    import numpy as np

    from .decoder_learning import start_table

    rng = np.random.default_rng([seed, length])
    parts = []
    for i, n in enumerate(lengths):
        batch = size if len(lengths) == 1 else (3, 1)[i] * (size // 4)
        table = sum(lengths[:i]) + start_table([n], length)
        parts.append(rng.choice(table, (count, batch)))
    return np.concatenate(parts, axis=1)


def save(path, p, scaling):
    import jax
    import numpy as np

    arrays = jax.tree.leaves((p, scaling))
    np.savez_compressed(path, *jax.device_get(arrays))
    return sha(path.read_bytes())


def restore(path, digest, seed, feedback, example):
    import jax
    import numpy as np

    from .water_decoder import init

    verify(sha(path.read_bytes()) == digest, "checkpoint hash")
    tree = jax.tree.structure((init(seed, feedback), example))
    with np.load(path, allow_pickle=False) as raw:
        verify(len(raw.files) == tree.num_leaves, "checkpoint length")
        return jax.tree.unflatten(tree, [raw[f"arr_{i}"] for i in range(tree.num_leaves)])


def make_update(rate, *, paper_ledger=False):
    import jax
    import jax.numpy as jnp
    import optax

    from .decoder_learning import loss

    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))

    @jax.jit
    def update(p, state, norm, dz, sample):
        (objective, checks), grad = jax.value_and_grad(loss, has_aux=True)(
            p, norm, dz, sample, paper_ledger=paper_ledger
        )
        steps, state = opt.update(grad, state, p)
        result = optax.apply_updates(p, steps)
        stats = jnp.concatenate((jnp.stack((objective, optax.global_norm(grad))), checks))
        return result, state, stats, grad

    return opt, update


def direction_check(p, gradient, evaluate):
    """Compare the actual training objective before clipping with two central differences."""
    import jax
    import numpy as np

    rng = np.random.default_rng(13579)
    direction = jax.tree.map(lambda x: rng.normal(size=x.shape) / np.sqrt(x.size), p)
    derivative = sum(
        float(np.vdot(a, b)) for a, b in zip(jax.tree.leaves(gradient), jax.tree.leaves(direction), strict=True)
    )

    def probe(step):
        return float(evaluate(jax.tree.map(lambda a, b: a + step * b, p, direction)))

    tests = []
    for eps in (1e-6, 1e-7, 1e-8):
        fd = (probe(eps) - probe(-eps)) / (2 * eps)
        tests.append(dict(eps=eps, fd=fd, gap=abs(fd - derivative) / max(abs(fd), abs(derivative), 1e-8)))
    return dict(ad=derivative, tests=tests)


def run(args):
    start = perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .decoder_learning import join, load_site, scales, windows
    from .decoder_weather import COLUMNS
    from .water_decoder import init

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    verify(args.daily > 0 and args.weekly > 0 and len(set(args.seeds)) == len(args.seeds), "budget")
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    ids = ["109"] if args.dry_only else ["109", "359"]
    data = [load_site(args.source, key) for key in ids]
    norm = scales(data)
    dz = data[0][1]["dz"][0, 0]
    for d in data:
        np.testing.assert_array_equal(d[1]["dz"][0, 0], dz)
    lengths = [len(s.days.net) for s, *_ in data]
    combined = join([s for s, *_ in data])
    phases = [(1, 16, args.daily, 0.002), (7, 4, args.weekly, 0.0005)]
    report = dict(
        **identity(args),
        scripts=scripts(
            [
                "fit_water",
                "water_decoder",
                "decoder_learning",
                "decoder_weather",
                "water_ledger",
                "network_cost",
                "causal_water",
                "flux_replay",
            ]
        ),
        inputs={site: d[3] for site, d in zip(ids, data, strict=True)},
        columns=COLUMNS,
        phases=phases,
        seeds=args.seeds,
        train=ids,
        trials={},
        schedule={},
        trace_columns=[
            "loss",
            "gradient_norm",
            "flow",
            "accumulation",
            "state",
            "balance_mm",
            "infeasible",
            "elapsed_s",
            "cpu_s",
        ],
    )
    norm, dz = jax.device_put((norm, dz))
    updates = [make_update(rate) for _, _, _, rate in phases]
    for number, seed in enumerate(args.seeds):
        starts = [draw(seed, lengths, length, size, steps) for length, size, steps, _ in phases]
        report["schedule"][seed] = [sha(x.tobytes()) for x in starts]
        arms = ("direct", "feedback") if number % 2 == 0 else ("feedback", "direct")
        for arm in arms:
            key = f"{arm}_{seed}"
            p = jax.device_put(init(seed, arm == "feedback"))
            trial = dict(arm=arm, seed=seed, parameters=sum(x.size for x in jax.tree.leaves(p)), phases=[])
            report["trials"][key] = trial
            for (length, _, steps, _), (opt, update), table in zip(phases, updates, starts, strict=True):
                # Reset Adam moments only when changing the training horizon.
                state = opt.init(p)
                first = windows(combined, table[0], length)
                t0 = perf_counter()
                p_test, _, checks, gradient = jax.device_get(update(p, state, norm, dz, first))
                compile_warm = perf_counter() - t0
                verify(np.isfinite(checks).all() and checks[1] > 0 and checks[5] < 1e-8 and checks[6] == 0, checks)
                verify(all(np.isfinite(x).all() for x in jax.tree.leaves(p_test)), "first update")
                verify(
                    any(np.any(x != y) for x, y in zip(jax.tree.leaves(p), jax.tree.leaves(p_test), strict=True)),
                    "update",
                )
                print(key, "window", length, "warmup", round(compile_warm, 2), "initial", checks, flush=True)
                direction = direction_check(p, gradient, lambda trial: update(trial, state, norm, dz, first)[2][0])
                print("AD and finite difference", direction, flush=True)
                budget = None
                trace = np.empty((steps, 9))
                t0, c0 = perf_counter(), process_time()
                for i, row in enumerate(table):
                    sample = windows(combined, row, length)
                    p, state, stats, _ = update(p, state, norm, dz, sample)
                    trace[i, :7] = jax.device_get(stats)
                    if not np.isfinite(trace[i, :7]).all() or trace[i, 5] >= 1e-8 or trace[i, 6] != 0:
                        np.save(dest / f"{key}_{length}_failed.npy", trace[: i + 1])
                        raise ValueError((key, length, i, trace[i, :7]))
                    trace[i, 7:] = perf_counter() - t0, process_time() - c0
                    if length == 1 and budget is None and trace[i, 8] >= 2.0:
                        budget = (p, i + 1)
                verify(all(np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(p))), "weights")
                entry = dict(
                    direction=direction,
                    length=length,
                    updates=steps,
                    compile_warm_s=compile_warm,
                    first=trace[0].tolist(),
                    last=trace[-1].tolist(),
                    wall_s=trace[-1, 7],
                    cpu_s=trace[-1, 8],
                    max_gradient=float(trace[:, 1].max()),
                    max_balance_mm=float(trace[:, 5].max()),
                    median_ms=1000 * float(np.median(np.diff(np.r_[0, trace[:, 7]]))),
                )
                name = f"{key}_{length}"
                np.save(dest / (name + "_trace.npy"), trace)
                entry["trace"] = sha((dest / (name + "_trace.npy")).read_bytes())
                entry["checkpoint"] = save(dest / (name + ".npz"), p, norm.network)
                if budget is not None:
                    entry["budget_checkpoint"] = save(dest / (key + "_budget.npz"), budget[0], norm.network)
                    entry["budget_updates"] = budget[1]
                    entry["budget_cpu_s"] = trace[budget[1] - 1, 8]
                trial["phases"].append(entry)
                report.update(
                    wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
                )
                (dest / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
                print(name, "seconds", round(entry["wall_s"], 2), "last", trace[-1, :7], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 41, 83])
    parser.add_argument("--daily", type=int, default=400)
    parser.add_argument("--weekly", type=int, default=100)
    parser.add_argument("--dry-only", action="store_true")
    run(parser.parse_args())
