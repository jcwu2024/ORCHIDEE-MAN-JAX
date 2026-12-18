"""Does the timing of the soil state and the corrected evaporation forcing matter?

Local experiment only. The unmodified soil column runs once under prescribed
exchanges, supplying its own before/after states for all readout comparisons.
The learned diagnostic has no feedback to energy in this experiment.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .fit_water import direction_check, identity, save, scripts
from .paired_cost import pin


def inputs(mc, potential, penm, bare, corrected):
    import jax.numpy as jnp

    # No-lookahead rows at the original virtual-solve boundary. Penman
    # correction is visible to HYDROL; a zero column is the omission control.
    pen = jnp.log(jnp.maximum(penm, 1e-8)) if corrected else jnp.zeros_like(potential)
    return jnp.concatenate((mc, jnp.stack((jnp.log(jnp.maximum(potential, 1e-8)), pen, bare), axis=-1)), axis=-1)


def initial(seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    return tuple((rng.normal(size=(n, d)) / np.sqrt(n), np.zeros(d)) for n, d in ((14, 32), (32, 32), (32, 1)))


def readout(p, norm, x):
    import jax.numpy as jnp

    from .network_cost import dense

    a, b, c = p
    return dense(jnp.tanh(dense(jnp.tanh(dense(norm(x), a)), b)), c)[..., 0]


def path(dz, zz):
    import jax

    from .causal_water import column

    evolve = column(dz, zz)

    def step(soil, row):
        after, _, _, _ = evolve(soil, *row)
        return after, (soil.mc, after.mc, after.us, after.roots)

    return jax.jit(lambda state, net, demand: jax.lax.scan(step, state, (net, demand)))


def continuous(solve, sample, f):
    import jax
    import numpy as np

    state = jax.tree.map(lambda a: a[0], sample.dawn.soil)
    history = []
    for net, demand in zip(sample.days.net, sample.days.demand, strict=True):
        state, row = solve(state, net, demand)
        history.append(jax.device_get(row))
    before, after, us, roots = jax.tree.map(lambda *a: np.stack(a), *history)
    np.testing.assert_allclose(before, f["inlet_mc"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(after, f["final_mc"], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(us.sum(-1) > 1e-8, f["end_humrel"] > 1e-8)
    np.testing.assert_array_equal(roots > 0, f["roots"] > 0)
    return before, after


def run(args):
    start = perf_counter()
    proc = pin(args.cpu)
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    from .decoder_learning import load_site
    from .water_decoder import Scale
    from .water_ledger import _bare_limit

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    args.output.mkdir(exist_ok=False, parents=True)
    data = {k: load_site(args.source, k) for k in ("109", "359")}
    dz, zz = (data["109"][1][key][0, 0] for key in ("dz", "zz"))
    solve = path(dz, zz)
    report = dict(
        **identity(args),
        scripts=scripts(["bare_trial", "decoder_learning", "water_ledger", "causal_water", "fit_water"]),
        inputs={s: d[3] for s, d in data.items()},
        steps=args.steps,
        batch=256,
        seeds=[17, 41, 83],
        records={},
        soil_gap={},
        scope="prescribed net and demand, original soil path, no exchange feedback",
    )
    states = {}
    # Texture 2 has not entered the whole-column low-water branch in these captures.
    for s, (sample, f, _, _) in data.items():
        np.testing.assert_array_equal(f["dz"][0, 0], dz)
        np.testing.assert_array_equal(f["zz"][0, 0], zz)
        verify(not f["under"].any(), "outside ice-free, above-residual sample")
        states[s] = continuous(solve, sample, f)
        report["soil_gap"][s] = float(np.max(abs(states[s][1] - f["final_mc"])))

    @jax.jit
    def limit(mc, b, potential, bare, area):
        def point(x, cap, ev, frac, veg):
            return _bare_limit(x, dz, cap, ev, frac, veg, jnp.asarray(False), do_rsoil=False)

        return jax.vmap(jax.vmap(point))(mc, b, potential, bare, area)

    for s, (_, f, labels, _) in data.items():
        actual = limit(states[s][1], labels.proposal[..., 12], f["potential"], f["frac_bare"], f["vegtot"])
        np.testing.assert_allclose(actual, f["limit_out"], rtol=0, atol=1e-8)

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.003))

    @jax.jit
    def step(p, opt, norm, x, y):
        def loss(params):
            return jnp.mean(optax.huber_loss(readout(params, norm, x) - y, delta=0.1))

        value, g = jax.value_and_grad(loss)(p)
        delta, opt = optimizer.update(g, opt, p)
        return optax.apply_updates(p, delta), opt, value, g

    predict = jax.jit(readout)
    for scope, sites in (("paired", ["109", "359"]), ("transfer", ["109"])):
        for clock in (0, 1):
            for corrected in (False, True):
                rows = {}
                for s, (_, f, _, _) in data.items():
                    rows[s] = np.asarray(
                        inputs(states[s][clock], f["potential"], f["evapot_penm"], f["frac_bare"], corrected)
                    )
                x = np.concatenate([rows[s][data[s][2].b_mask] for s in sites])
                y = np.concatenate([data[s][2].proposal[..., 12][data[s][2].b_mask] for s in sites])
                std = x.std(0)
                norm = Scale(x.mean(0), np.where(std > 1e-12, std, 1.0))
                for seed in report["seeds"]:
                    key = f"{scope}_{'post' if clock else 'pre'}_{'pen' if corrected else 'plain'}_{seed}"
                    ix = np.random.default_rng(seed).integers(len(y), size=(args.steps, 256))
                    p = initial(seed)
                    opt = optimizer.init(p)
                    args0 = opt, norm, x[ix[0]], y[ix[0]]
                    _, _, first, g = jax.device_get(step(p, *args0))
                    direction = direction_check(p, g, lambda q: step(q, *args0)[2])
                    t0 = perf_counter()
                    history = []
                    for i in ix:
                        p, opt, value, _ = step(p, opt, norm, x[i], y[i])
                        history.append(float(value))
                    verify(np.isfinite(history).all(), "training loss")
                    record = report["records"][key] = dict(
                        initial=float(first),
                        final=history[-1],
                        wall_s=perf_counter() - t0,
                        direction=direction,
                        sampling=sha(ix.tobytes()),
                        checkpoint=save(args.output / (key + ".npz"), p, norm),
                    )
                    for s, (_, f, labels, _) in data.items():
                        b = predict(p, norm, rows[s])
                        yh = np.asarray(limit(states[s][1], b, f["potential"], f["frac_bare"], f["vegtot"]))
                        err = yh - f["limit_out"]
                        record[s] = dict(
                            mae=float(abs(err).mean()),
                            max_abs=float(abs(err).max()),
                            flips=int(((yh > 0) != (f["limit_out"] > 0)).sum()),
                            cap_mae=float(np.mean(abs(np.asarray(b) - labels.proposal[..., 12])[labels.b_mask])),
                        )
                    print(key, [(s, record[s]["mae"], record[s]["flips"]) for s in data], flush=True)
    report.update(cpu_s=process_time(), wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--steps", type=int, default=600)
    run(parser.parse_args())
