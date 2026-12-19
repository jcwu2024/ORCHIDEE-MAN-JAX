"""Backpropagate through continuous site-years of the fully coupled hybrid.

Only the loss consumes targets. At every optimization step all fast and slow
processes start from the same site restart, using the current shared decoder.
All dates in each site's requested prefix are used. No reset to target states.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from .compact_run import compile_checked, execute, interval
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, save, scripts
from .memory_inputs import runtime

TERMS = ("daily_flux", "annual_flux", "stocks", "moisture", "growth_water", "roots")


class Targets(NamedTuple):
    obs: object
    moisture: object
    growth: object
    roots: object


def target(folder, origin, part):
    """Use only the fitted prefix from the scoped physical control."""
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(r["format"] == 1 and r["offset"] == 0 and r["days"] >= len(part.end_clock), "target coverage")
    verify(r["contract"]["case"] == origin["case"] and r["contract"]["mode"] == "control", "target origin")
    verify(r["multipliers"] == [1.0] * 4 and r["physics"] == origin["bundle"]["physics"], "target parameters")
    verify(r["source"] == scripts(package.SOURCES + ("compact_run",)), "different target model")
    z = package.read_npz(folder / "daily.npz", r["daily"])
    n = len(part.end_clock)
    np.testing.assert_array_equal(z["clock"][:n], part.end_clock)
    values = Targets(*(z[k][:n] for k in ("obs", "moisture", "carbon.growth_water", "roots")))
    verify(all(np.isfinite(v).all() for v in values), "target values")
    return values, dict(
        report=sha(raw), daily=r["daily"], days=n, first=int(part.end_clock[0]), last=int(part.end_clock[-1])
    )


def terms(pred, ref):
    """Scaled robust penalties balance fluxes, annual sums, stocks and soil."""
    import jax.numpy as jnp
    from optax import huber_loss

    def robust(x):
        return huber_loss(x).mean()

    def flux(a):
        return a[:, jnp.array([0, 1, 4, 5])]

    def annual(x):
        return x.reshape(-1, 365, 4).mean(1)

    rate = flux(ref.obs)
    dx = flux(pred.obs) - rate
    scales = jnp.maximum(jnp.sqrt(jnp.mean(rate**2, axis=0)), jnp.asarray([0.25, 0.2, 0.1, 0.05]))
    stock = jnp.maximum(jnp.mean(ref.obs[:, 2:4], axis=0) * 0.10, 0.25)
    return jnp.stack(
        (
            robust(dx / scales),
            robust(annual(dx) / (0.25 * scales)),
            robust((pred.obs[:, 2:4] - ref.obs[:, 2:4]) / stock),
            robust((pred.moisture - ref.moisture) / 0.05),
            robust((pred.growth - ref.growth) / 0.25),
            robust((pred.roots - ref.roots) / 0.25),
        )
    )


def objective(p, norm, site, state, params, days, ref):
    import jax.numpy as jnp

    from .compact_model import integrate

    _, d = integrate(site, state, params, days, p, norm, remat=True)
    estimates = Targets(d.obs, d.moisture, d.carbon.growth_water, d.roots)
    diagnostics = terms(estimates, ref)
    loss = diagnostics.mean()
    summary = jnp.stack(
        (
            d.obs[:, 0].sum(),
            d.obs[:, 1].sum(),
            d.obs[-1, 2],
            d.obs[-1, 3],
            (d.obs[:, 0] == 0.0).sum(),
            jnp.max(jnp.abs(d.carbon.balance)),
            jnp.max(d.ledger.soil),
        )
    )
    return loss, (diagnostics, summary)


def prepare(args, ident, record):
    import jax

    samples = []
    weights = None
    specs = []
    for case, ref in zip(args.cases, args.controls, strict=True):
        (site, state, params, days, p, norm), origin, _ = package.load(case, ident, record["physics"], learned=True)
        m = origin["bundle"]
        verify(weights is None or m["weights"] == weights, "different starting weights")
        weights = m["weights"]
        part = interval(days, int(state.clock), 0, args.years * 365)
        desired, proof = target(ref, origin, part)
        proof.update(case=origin["case"], site=m["site_code"], parameter_values=params.tolist())
        specs.append(proof)
        samples.append((site, state, params, part, desired))
    verify(len({s["site"] for s in specs}) == len(samples), "duplicate sites")
    record.update(inputs=specs, initial=weights, seed=m["seed"], mode=m["mode"], terms=TERMS)
    return jax.block_until_ready(jax.device_put((p, norm, samples)))


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax
    import optax

    verify(args.years > 0 and args.updates > 0 and 0 < args.rate < 0.1, "training settings")
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(
            package.SOURCES
            + (
                "compact_fit",
                "compact_run",
            )
        ),
        rate=args.rate,
        years=args.years,
        updates=args.updates,
        history=[],
    )
    p, norm, samples = prepare(args, ident, record)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.rate))
    moments = opt.init(p)

    @jax.jit
    def step(p, moments, grad):
        update, mem = opt.update(grad, moments, p)
        return optax.apply_updates(p, update), mem, optax.global_norm(grad), optax.global_norm(update)

    trace = dest / "run.json"
    record.update(load_cpu_s=process_time() - c)
    write(trace, record)
    fun = jax.value_and_grad(objective, has_aux=True)
    exe, record["build"] = compile_checked(fun, p, norm, *samples[0])
    print("built", record["build"], flush=True)
    best = np.inf
    for i in range(args.updates + 1):
        tick, work = perf_counter(), process_time()
        data = []
        grads = []
        for sample in samples:
            ((loss, (parts, stats)), g), timing = execute(exe, p, norm, *sample)
            verify(np.isfinite(loss) and np.isfinite(parts).all() and np.isfinite(stats).all(), "non-finite metric")
            data.append(dict(loss=float(loss), parts=parts.tolist(), summary=stats.tolist(), timing=timing))
            grads.append(g)
        combined = float(np.mean([m["loss"] for m in data]))
        grad = jax.tree.map(lambda *parts: sum(parts) / len(parts), *grads)
        proposed, moments, gn, dn = jax.block_until_ready(step(p, moments, grad))
        verify(np.isfinite(float(gn)) and np.isfinite(float(dn)), "non-finite decoder gradient")
        name = f"weights-{i:04d}.npz"
        digest = save(dest / name, p, norm)
        if combined < best:
            best = combined
            record["best"] = i
        row = dict(
            index=i,
            weights=digest,
            file=name,
            loss=combined,
            sites=data,
            grad_norm=float(gn),
            proposed_step_norm=float(dn),
            step_applied=i < args.updates,
            wall_s=perf_counter() - tick,
            cpu_s=process_time() - work,
        )
        record["history"].append(row)
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(trace, record)
        print(i, combined, float(gn), [d["summary"][:5] for d in data], row["cpu_s"], flush=True)
        if i < args.updates:
            p = proposed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cases", "controls"):
        parser.add_argument("--" + name, nargs="+", type=Path, required=True)
    parser.add_argument("--years", type=int, default=3)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--rate", type=float, default=0.0001)
    parser.add_argument("--cpu", type=int, default=10)
    run(parser.parse_args())
