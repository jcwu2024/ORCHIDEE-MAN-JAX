"""Check four physical parameter derivatives through a continuous compact run.

The scalar is a diagnostic projection, independent of the teacher. Matrix rows
are derivatives per multiplier of a run.def value. The nonlocal perturbations
are separate functional tests, even on days with hard switches.
"""

import argparse
from time import perf_counter, process_time

import numpy as np

from .compact_run import OBS, PARAMS, compile_checked, execute, inputs, interval, read_case
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SCALE = np.array([1.0, 0.2, 0.1, 0.05, 0.1, 0.1])
SCORES = ("mean_GPP", "mean_NPP", "final_AGB", "final_BGB", "mean_resp_maint", "mean_resp_growth")


def simulate(q, site, state, params, days, p, norm, *, remat=False):
    from .compact_model import integrate

    return integrate(site, state, q * params, days, p, norm, remat=remat)[1]


def features(obs):
    """Physical units, daily means for fluxes and last day for stocks."""
    return obs.mean(0).at[2:4].set(obs[-1, 2:4])


def projection(q, *values, remat=False):
    import jax.numpy as jnp

    obs = features(simulate(q, *values, remat=remat).obs)
    return jnp.asarray(SCALE) @ obs, obs


def jacobian(q, *values):
    import jax
    import jax.numpy as jnp

    def one(direction):
        return jax.jvp(lambda f: projection(f, *values), (q,), (direction,))

    return jax.vmap(one, out_axes=(None, 0))(jnp.eye(4))


def probe(q, *values):
    """Record branch information only in forward probes."""
    import jax.numpy as jnp

    daily = simulate(q, *values)
    x = daily.obs
    first = x[:101]
    flags = jnp.column_stack(
        (x[:, 0] == 0, daily.ledger.water_available, daily.roots > 0, daily.carbon.limit_w < daily.carbon.limit_n)
    )
    return features(x), first.sum(0), jnp.sum(first[:, 0] == 0), flags


def events(a, b):
    mask = a != b
    rows = np.flatnonzero(mask.any(1))
    return dict(
        first_changed_day=int(rows[0] + 1) if len(rows) else None,
        days=int(len(rows)),
        zero_gpp=int(mask[:, 0].sum()),
        supply_count=int(mask[:, 1].sum()),
        roots=int(mask[:, 2:-1].any(1).sum()),
        allocation=int(mask[:, -1].sum()),
    )


def assess(jvp, rev, fd, weights=SCALE):
    """No pass by correlation or averaging small and large entries."""
    dot = jvp @ weights
    verify(np.isfinite(jvp).all() and np.isfinite(rev).all() and np.isfinite(fd).all(), "non-finite derivative")
    denom = np.maximum(np.abs(jvp), np.abs(fd))
    scaled = np.abs(jvp - fd) / (1.0e-6 + 1.0e-4 * denom)
    return dict(
        reverse_max_gap=float(np.max(abs(dot - rev))),
        reverse_ok=bool(np.allclose(dot, rev, rtol=1.0e-8, atol=1.0e-9)),
        fd_max_absolute=np.max(abs(jvp - fd), axis=(1, 2)).tolist(),
        fd_misses=np.sum(scaled > 1, axis=(1, 2)).tolist(),
        fd_max_scaled=scaled.max(axis=(1, 2)).tolist(),
        fd_each_entry_any_step=bool((scaled.min(axis=0) <= 1).all()),
    )


def differences(run, q, base, steps):
    differences = []
    checks = []
    for h in steps:
        matrix = []
        for axis, v in zip(PARAMS, np.eye(4), strict=True):
            pair = [run(q + sign * h * v) for sign in (-1, 1)]
            matrix.append((pair[1][0] - pair[0][0]) / (2 * h))
            checks.append(dict(h=h, axis=axis, events=[events(base[-1], z[-1]) for z in pair]))
        differences.append(matrix)
    return np.asarray(differences), checks


def inspect(q, values, steps, repeats, record, proc, output):
    import jax

    samples = record["samples"] = {}
    builds = record["builds"] = {}

    def build(name, fn):
        exe, builds[name] = compile_checked(fn, q, *values)
        samples[name] = []
        print("built", name, builds[name], flush=True)

        def call(mult):
            out, timing = execute(exe, mult, *values)
            samples[name].append(timing)
            return jax.device_get(out)

        return call

    def repeated(name, fn):
        active = build(name, fn)
        ref = active(q)
        for _ in range(1, repeats):
            other = active(q)
            jax.tree.map(np.testing.assert_array_equal, ref, other)
        print(name, samples[name], ref[0], flush=True)
        return ref

    (loss, jvalues), (jloss, jvp) = repeated("forward_jacobian", jacobian)
    verify(np.isfinite(jvp).all(), "non-finite JVP")
    np.testing.assert_allclose(jvp @ SCALE, jloss, rtol=1.0e-10, atol=1.0e-10)
    record.update(jacobian=jvp.tolist(), value=jvalues.tolist(), scalar=float(loss))
    write(output / "forward.json", record)

    def remat(z, *v):
        return projection(z, *v, remat=True)

    (value, rvalues), rev = repeated("reverse", jax.value_and_grad(remat, has_aux=True))
    np.testing.assert_allclose(value, loss, atol=1.0e-9, rtol=1.0e-10)
    np.testing.assert_allclose(rvalues, jvalues, atol=1.0e-9, rtol=1.0e-10)
    record.update(grad=rev.tolist(), dot=jloss.tolist(), peak_mib=proc.memory_info().peak_wset / 2**20)
    write(output / "ad.json", record)
    predict = build("forward", probe)
    base = predict(q)
    np.testing.assert_allclose(base[0], jvalues, atol=1.0e-9, rtol=1.0e-10)
    response = []
    for scale in (0.9, 1.0, 1.1):
        features, first, zero, flags = base if scale == 1.0 else predict(q * np.array([scale, 1.0, 1.0, 1.0]))
        response.append(
            dict(
                vcmax_scale=scale,
                features=features.tolist(),
                events=events(base[-1], flags),
                prefix_flux_sums={OBS[k]: float(first[k]) for k in (0, 1, 4, 5)},
                prefix_zeros=int(zero),
            )
        )
    print("VCMAX response", [(x["prefix_flux_sums"]["GPP"], x["prefix_zeros"]) for x in response], flush=True)
    record.update(response=response)
    write(output / "response.json", record)
    fd, ev = differences(predict, q, base, steps)
    record.update(fd=fd.tolist(), branch_changes=ev, comparison=assess(jvp, rev, fd))


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    verify(
        args.repeats > 0 and len(set(args.steps)) == len(args.steps) and all(0 < h < 0.1 for h in args.steps),
        "probe settings",
    )
    record = identity(args)
    data, _ = read_case(args, ident, record)
    site, state, params, days, p, norm = data
    part = interval(days, int(state.clock), 0, args.days)
    args.output.mkdir(parents=True, exist_ok=False)
    values = jax.block_until_ready(jax.device_put((site, state, params, part, p, norm)))
    record.update(
        days=len(part.end_clock),
        prefix_days=min(len(part.end_clock), 101),
        steps=args.steps,
        parameter_axes=PARAMS,
        physical_values=params.tolist(),
        scores=SCORES,
        projection=SCALE.tolist(),
        script=scripts(("compact_sensitivity",)),
        load_cpu_s=process_time() - c,
    )
    inspect(np.ones(4), values, args.steps, args.repeats, record, proc, args.output)
    record.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", record)
    print(record["comparison"], record["peak_mib"], flush=True)
    verify(record["comparison"]["reverse_ok"], "JVP/VJP disagreement")


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--steps", nargs="+", type=float, default=[1.0e-4, 1.0e-6])
    parser.add_argument("--repeats", type=int, default=1)
    parser.set_defaults(days=1095)
    run(parser.parse_args())
