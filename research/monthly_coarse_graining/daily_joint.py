"""Optimize the fast-state decoder through its own multi-year carbon and canopy trajectories.

Each example starts at one physical year-end. Targets appear only in the
objective. Gradients propagate through every simulated day including annual
inundation updates and all 20 optical layers. The hard h switch uses its
own classification loss; no surrogate derivative is used in the plant model.
"""

import argparse
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from .compact_run import compile_checked, execute, interval
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

TERMS = ("daily_flux", "monthly_flux", "annual_flux", "stocks", "endpoints", *fit.COMPONENTS)
SUMMARY = ("gpp", "npp", "last_agb", "last_bgb", "zero_days", "false_zero", "missed_zero", "max_live_residual")
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


class Target(NamedTuple):
    obs: object
    end: object
    moisture: object
    roots: object


def carbon_terms(actual, ref):
    """Noleap month/year means, all-day stock errors, and year-end stocks."""
    import jax
    import jax.numpy as jnp
    from optax import huber_loss

    if actual.shape != ref.shape or ref.shape[1:] != (6,) or len(ref) % 365 != 0:
        raise ValueError("expected full calendar years and six columns")

    def mean(x):
        return huber_loss(x).mean()

    rows = jnp.array([0, 1, 4, 5])
    dx = actual - ref
    scale = jnp.maximum(jnp.sqrt(jnp.mean(ref[:, rows] ** 2, axis=0)), jnp.array([0.25, 0.2, 0.1, 0.05]))
    stocks = jnp.maximum(jnp.abs(ref[:, 2:4]) * 0.05, 0.25)
    flux = dx[:, rows] / scale
    years = flux.reshape((-1, 365, 4))
    index = jnp.asarray(MONTH)
    weights = jnp.asarray(np.bincount(MONTH))[:, None]
    months = (
        jax.vmap(lambda v: jax.ops.segment_sum(v, index, num_segments=12, indices_are_sorted=True))(years) / weights
    )
    err = dx[:, 2:4] / stocks
    return jnp.stack((mean(flux), mean(months / 0.35), mean(years.mean(1) / 0.15), mean(err), mean(err[364::365])))


def objective(p, norm, site, state, params, days, target, emphasis):
    import jax.numpy as jnp

    from . import daily_reduced as model

    _, (d, prediction, _) = model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    main = carbon_terms(d.obs, target.obs)
    aux = fit.loss_terms(prediction, target.end, norm, target.moisture, target.roots)
    loss = main.mean() + emphasis * aux.mean()
    miss = target.obs[:, 0] == 0.0
    z = d.obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            d.obs[:, 0].sum(),
            d.obs[:, 1].sum(),
            d.obs[-1, 2],
            d.obs[-1, 3],
            z.sum(),
            (z & ~miss).sum(),
            (~z & miss).sum(),
            jnp.max(jnp.abs(d.carbon.balance)),
        )
    )
    return loss, (jnp.concatenate((main, aux)), stats)


def prepare(args, ident, record):
    import jax

    samples = {name: [] for name in args.arms}
    proofs = []
    for case, source in zip(args.cases, args.targets, strict=True):
        (site, state, params, days, _, _), origin, _ = package.load(case, ident, record["physics"])
        part = interval(days, int(state.clock), 0, args.years * 365)
        site, state, part = jax.device_put((site, state, part))
        proof = dict(site=origin["bundle"]["site_code"], case=origin["case"], arms=[])
        for name in args.arms:
            z, receipt = fit.labels(source, origin, name, part)
            actual = params * np.array(ARMS[name])
            np.testing.assert_array_equal(actual, receipt["parameters"])
            sample = fit.sample(site, state, part, z)
            y = Target(z["obs"], sample.target, sample.moisture, sample.roots)
            samples[name].append((site, state, jax.device_put(actual), part, jax.device_put(y)))
            proof["arms"].append(receipt)
        proofs.append(proof)
    verify(len({x["site"] for x in proofs}) == len(proofs), "duplicate sites")
    record.update(inputs=proofs)
    return jax.block_until_ready(samples)


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax
    import optax

    verify(
        args.years > 0 and args.updates > 0 and args.save_every > 0 and 0 < args.rate < 0.05 and args.emphasis > 0,
        "settings",
    )
    verify(len(set(args.arms)) == len(args.arms) and set(args.arms) <= set(fit.FIT_ARMS), "training arms")
    p, norm, start = fit.load_fit(args.fit, args.step)
    sources = package.SOURCES + (
        "compact_run",
        "daily_canopy",
        "daily_labels",
        "daily_reduced",
        "daily_boundary",
        "daily_fit",
        "daily_joint",
    )
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(sources),
        days=args.years * 365,
        starting=start,
        network=start["network"],
        arms=args.arms,
        updates=args.updates,
        rate=args.rate,
        emphasis=args.emphasis,
        components=TERMS,
        summary=SUMMARY,
        history=[],
        checkpoints={},
    )
    groups = prepare(args, ident, record)
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.rate))
    moments = opt.init(p)

    @jax.jit
    def apply(p, mom, g):
        update, next_mom = opt.update(g, mom, p)
        return optax.apply_updates(p, update), next_mom, optax.global_norm(g), optax.global_norm(update)

    fun = jax.value_and_grad(objective, has_aux=True)
    record.update(load_cpu_s=process_time() - c)
    exe, record["build"] = compile_checked(fun, p, norm, *groups[args.arms[0]][0], args.emphasis)
    print("built", record["build"], flush=True)
    rng = np.random.default_rng(args.seed)
    names = [
        str(n) for _ in range((args.updates + len(args.arms) - 1) // len(args.arms)) for n in rng.permutation(args.arms)
    ]

    def checkpoint(i):
        name = f"weights-{i:05d}.npz"
        digest = fit.save(dest / name, p, norm)
        v = fit.restore(dest / name, digest, start["network"])
        jax.tree.map(np.testing.assert_array_equal, (p, norm), v)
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
        tick, work = perf_counter(), process_time()
        rows, grads = [], []
        for sample in groups[key]:
            ((loss, (parts, summary)), grad), timing = execute(exe, p, norm, *sample, args.emphasis)
            verify(
                np.isfinite(loss) and np.isfinite(parts).all() and np.isfinite(summary).all(), "nonfinite simulation"
            )
            rows.append(dict(loss=float(loss), parts=parts.tolist(), stats=summary.tolist(), **timing))
            grads.append(grad)
        avg = jax.tree.map(lambda *args: sum(args) / len(args), *grads)
        p, moments, gn, dn = jax.block_until_ready(apply(p, moments, avg))
        verify(np.isfinite(gn) and np.isfinite(dn), "nonfinite gradient or update")
        row = dict(
            step=i,
            arm=key,
            sites=rows,
            loss=float(np.mean([r["loss"] for r in rows])),
            norm=float(gn),
            update=float(dn),
            wall_s=perf_counter() - tick,
            cpu_s=process_time() - work,
        )
        record["history"].append(row)
        if i in (1, 5, 10, args.updates) or i % args.save_every == 0:
            checkpoint(i)
            print(
                i,
                key,
                row["loss"],
                row["norm"],
                [r["stats"][:5] for r in rows],
                row["cpu_s"],
                record["peak_mib"],
                flush=True,
            )
    verify(scripts(sources) == record["source"], "source changed while training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output", "fit"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cases", "targets"):
        parser.add_argument("--" + name, nargs="+", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--arms", nargs="+", choices=fit.FIT_ARMS, default=list(fit.FIT_ARMS))
    parser.add_argument("--years", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rate", type=float, default=0.0003)
    parser.add_argument("--emphasis", type=float, default=1.0)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--cpu", type=int, default=10)
    run(parser.parse_args())
