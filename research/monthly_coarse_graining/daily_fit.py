"""Fit the daily atmospheric/soil boundary with prescribed physical plant histories.

Only uses the requested training arms. No future day is supplied to the
temporal encoder. Coupled forecasts must use their own plant state instead.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from .compact_run import interval, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FIT_ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
COMPONENTS = (
    "supply_gate",
    "supply_amount",
    "surface_humidity",
    "growth",
    "soil_temperature",
    "soil_humidity",
    "moisture",
    "roots",
)


class Sample(NamedTuple):
    initial: object
    weather: object
    qair: object
    plant: object
    target: object
    moisture: object
    roots: object


def labels(folder, origin, name, days):
    raw = (folder / "run.json").read_bytes()
    record = json.loads(raw)
    verify(
        record["format"] == 1 and record["origin"]["case"] == origin["case"] and record["origin"]["mode"] == "control",
        "labels",
    )
    verify(record["source"] == scripts(package.SOURCES + ("compact_run",)), "physical target source")
    verify(record["script"] == scripts(("daily_labels",)), "target readout version")
    arm = record["arms"][name]
    n = len(days.end_clock)
    verify(n <= record["days"], "training interval")
    fields = package.read_npz(folder / (name + ".npz"), arm["sha"])
    np.testing.assert_array_equal(fields["clock"][:n], days.end_clock)
    return {k: v[:n] for k, v in fields.items()}, dict(
        report=sha(raw), daily=arm["sha"], name=name, parameters=arm["parameters"]
    )


def sample(site, state, days, z):
    from . import daily_boundary as b

    def ends(k):
        return np.concatenate((z[k][:, 1:], z["next_" + k][:, None]), axis=1)

    target = b.Fields(ends("humrel"), ends("qsurf"), z["growth"], z["stempdiag"], z["shumdiag"])
    plant = b.canopy(
        z["lai"], z["veget"], z["vcmax"], z["temp_growth"], site.arjv, site.salt, z["inundation"], days.new_year
    )
    return Sample(b.initial_vector(state), b.atmosphere(days), days.air.qair, plant, target, z["moisture"], z["roots"])


def normalize(data):
    from .daily_boundary import Norm, Scale

    def summary(parts, floor):
        x = np.stack(parts)
        return Scale(x.mean(axis=(0, 1, 2)), np.maximum(floor, x.std(axis=(0, 1, 2))))

    weather = summary(
        [s.weather for s in data], np.r_[1.0, 10.0, 0.0001, 0.1, 0.1, 1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 20.0]
    )
    q = summary([s.target.qsurf - s.qair for s in data], 0.001)
    temp = summary([s.target.stempdiag for s in data], 1.0)
    return Norm(weather, q, temp)


def loss_terms(pred, target, norm, moisture, roots):
    import jax.numpy as jnp
    import optax

    def robust(x):
        return jnp.mean(optax.huber_loss(x))

    y = pred.end
    mask = target.humrel > 1.0e-8
    gate = optax.sigmoid_binary_cross_entropy(pred.logit, mask.astype(pred.logit.dtype))
    return jnp.stack(
        (
            jnp.mean(gate),
            jnp.sum(optax.huber_loss((pred.amount - target.humrel) / 0.20) * mask) / jnp.maximum(1, mask.sum()),
            robust((y.qsurf - target.qsurf) / norm.humidity.divisor),
            robust((y.growth - target.growth) / 0.20),
            robust((y.stempdiag - target.stempdiag) / norm.temperature.divisor),
            robust((y.shumdiag - target.shumdiag) / 0.20),
            robust((pred.moisture - moisture) / 0.08),
            robust((pred.roots - roots) / 0.15),
        )
    )


def predict(p, norm, example):
    from .daily_boundary import prescribed

    return prescribed(p, norm, example.initial, example.weather, example.qair, example.plant)


def objective(p, norm, examples):
    import jax
    import jax.numpy as jnp

    def one(example):
        pred = predict(p, norm, example)
        parts = loss_terms(pred, example.target, norm, example.moisture, example.roots)
        miss = jnp.sum((pred.logit > 0.0) != (example.target.humrel > 1.0e-8))
        return parts, miss

    parts, miss = jax.vmap(one)(examples)
    return parts.mean(), (parts, miss)


def save(path, p, norm):
    import jax

    return package.save_npz(path, {f"leaf{i}": a for i, a in enumerate(jax.device_get(jax.tree.leaves((p, norm))))})


def restore(path, digest, config):
    import jax

    from .daily_boundary import Norm, Scale, initialize

    def scale(shape):
        return Scale(np.zeros(shape), np.ones(shape))

    template = (initialize(**config), Norm(scale(13), scale(()), scale(11)))
    leaves, treedef = jax.tree.flatten(template)
    arrays = package.read_npz(path, digest)
    verify(len(arrays) == len(leaves), "checkpoint structure")
    fields = [arrays[f"leaf{i}"] for i in range(len(leaves))]
    for x, y in zip(leaves, fields, strict=True):
        verify(x.shape == y.shape and y.dtype == np.float64 and np.isfinite(y).all(), "checkpoint leaf")
    p, norm = jax.tree.unflatten(treedef, fields)
    verify(all((s.divisor > 0).all() for s in norm), "normalizer")
    return jax.device_put((p, norm))


def load_fit(folder, which=None):
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(r["source"]["daily_boundary"] == scripts(("daily_boundary",))["daily_boundary"], "decoder version")
    step = r["completed"] if which is None else which
    ck = r["checkpoints"][str(step)]
    p, norm = restore(folder / ck["file"], ck["sha"], r["network"])
    return p, norm, dict(report=sha(raw), step=step, weights=ck["sha"], network=r["network"])


def prepare(args, ident, record):
    import jax

    verify(len(set(args.arms)) == len(args.arms) and set(args.arms) <= set(FIT_ARMS), "training arms")
    groups = {k: [] for k in args.arms}
    receipts = []
    for case, source in zip(args.cases, args.targets, strict=True):
        data, origin, _ = package.load(case, ident, record["physics"])
        site, state, _, days, _, _ = data
        segment = interval(days, int(state.clock), 0, args.days)
        proof = dict(case=origin["case"], site=origin["bundle"]["site_code"], arms=[])
        for name in args.arms:
            z, receipt = labels(source, origin, name, segment)
            groups[name].append(sample(site, state, segment, z))
            proof["arms"].append(receipt)
        receipts.append(proof)
    verify(len({r["site"] for r in receipts}) == len(receipts), "duplicate training site")
    record.update(inputs=receipts)
    norm = normalize([s for group in groups.values() for s in group])
    batches = {k: jax.tree.map(lambda *a: np.stack(a), *v) for k, v in groups.items()}
    return jax.block_until_ready(jax.device_put((batches, norm)))


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax
    import optax

    from .daily_boundary import initialize

    verify(0 < args.rate < 0.05 and args.updates > 0 and args.save_every > 0 and args.days > 0, "settings")
    config = dict(seed=args.seed, width=args.width, memory=args.memory)
    record = dict(
        **identity(args),
        runtime=ident,
        network=config,
        source=scripts(("daily_fit", "daily_boundary", "daily_labels")),
        days=args.days,
        arms=args.arms,
        updates=args.updates,
        rate=args.rate,
        components=COMPONENTS,
        history=[],
        checkpoints={},
    )
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    groups, norm = prepare(args, ident, record)
    p = initialize(**config)
    record.update(parameters=sum(x.size for x in jax.tree.leaves(p)), load_cpu_s=process_time() - c)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.rate))
    moments = opt.init(p)

    def do_step(p, moments, norm, s):
        (loss, (parts, miss)), g = jax.value_and_grad(objective, has_aux=True)(p, norm, s)
        update, mom = opt.update(g, moments, p)
        return optax.apply_updates(p, update), mom, (loss, parts, miss, optax.global_norm(g))

    rng = np.random.default_rng(args.seed)
    names = [
        n for _ in range((args.updates + len(args.arms) - 1) // len(args.arms)) for n in rng.permutation(args.arms)
    ]
    first = (p, moments, norm, groups[names[0]])
    exe, build = measured(lambda: jax.jit(do_step).lower(*first).compile())
    record.update(build=build, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
    print("built", record["parameters"], build, record["temp_bytes"], flush=True)

    def checkpoint(i):
        name = f"weights-{i:05d}.npz"
        digest = save(dest / name, p, norm)
        check = restore(dest / name, digest, config)
        jax.tree.map(np.testing.assert_array_equal, (p, norm), check)
        record["checkpoints"][str(i)] = dict(file=name, sha=digest)
        record.update(
            completed=i,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
        )
        write(dest / "run.json", record)

    checkpoint(0)
    for i, key in enumerate(names[: args.updates], 1):
        s = groups[key]
        (p, moments, (loss, parts, miss, gn)), timing = measured(
            lambda: jax.block_until_ready(exe(p, moments, norm, s))
        )
        verify(np.isfinite(loss) and np.isfinite(gn) and np.isfinite(parts).all(), "nonfinite training")
        row = dict(
            step=i,
            arm=str(key),
            loss=float(loss),
            parts=parts.tolist(),
            gate_misses=miss.tolist(),
            norm=float(gn),
            **timing,
        )
        record["history"].append(row)
        if i in (1, 5, 10, args.updates) or i % args.save_every == 0:
            checkpoint(i)
            print(i, key, float(loss), miss.tolist(), timing, record["peak_mib"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cases", "targets"):
        parser.add_argument("--" + name, type=Path, required=True, nargs="+")
    parser.add_argument("--arms", choices=FIT_ARMS, nargs="+", default=list(FIT_ARMS))
    parser.add_argument("--days", type=int, default=1095)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--memory", type=int, default=48)
    parser.add_argument("--rate", type=float, default=0.003)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--cpu", type=int, default=6)
    run(parser.parse_args())
