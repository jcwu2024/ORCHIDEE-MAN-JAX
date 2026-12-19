"""Four-parameter twin experiment with independent original-physics replay.

Fit monthly production and autotrophic respiration plus year-end live shoot
and root biomass. No neural predictions enter the physical check. Real data,
observation error calibration and initial-state inference remain separate.
"""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from .compact_run import OBS, PARAMS, compile_checked, execute, inputs, interval, read_case
from .compact_score import metrics
from .daily_joint import MONTH
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

MODEL_FILES = (
    "compact_fast",
    "compact_water_scan",
    "compact_heat_scan",
    "compact_score",
    "daily_canopy",
    "daily_reduced",
    "daily_fit",
    "daily_boundary",
    "daily_labels",
    "daily_inverse",
    "daily_joint",
)
LOWER = np.array([0.80, 0.50, 0.80, 0.70])
UPPER = np.array([1.20, 1.50, 1.20, 1.30])
CHANNELS = ("mean_GPP", "mean_autotrophic_respiration", "end_AGB", "end_BGB")
HOLDOUTS = ("mixed_lo", "mixed_hi")


def observe(daily):
    """Each no-leap year yields 12 GPP, 12 Ra and 2 year-end stock samples."""
    import jax
    import jax.numpy as jnp

    if len(daily) == 0 or len(daily) % 365 != 0 or daily.shape[1:] != (6,):
        raise ValueError("expected full calendar years and six observables")
    yearly = jnp.asarray(daily).reshape((-1, 365, 6))
    f = jnp.stack((yearly[:, :, 0], yearly[:, :, 4] + yearly[:, :, 5]), axis=2)
    counts = jnp.asarray(np.bincount(MONTH))

    def reduce(a):
        return jax.ops.segment_sum(a, jnp.asarray(MONTH), num_segments=12, indices_are_sorted=True)

    means = jax.vmap(reduce)(f) / counts[:, None]
    return jnp.concatenate((means[:, :, 0], means[:, :, 1], yearly[:, -1, 2:4]), axis=1).ravel()


def normalize(values):
    """Nominal synthetic scales, fixed at the start. These are not empirical errors."""
    a = np.asarray(values).reshape((-1, 26))

    def flux(x):
        return max(float(np.sqrt(np.mean(x * x))) * 0.05, 0.01)

    sig = np.broadcast_to(np.repeat([flux(a[:, :12]), flux(a[:, 12:24]), 0.0, 0.0], [12, 12, 1, 1]), a.shape).copy()
    sig[:, 24:] = np.maximum(np.abs(a[:, 24:]) * 0.05, 0.25)
    return sig.ravel()


def condition(jac):
    """Local sensitivity diagnostics in parameter-multiplier coordinates."""
    _, s, v = np.linalg.svd(jac, full_matrices=False)
    rank = int(np.linalg.matrix_rank(jac))
    return dict(
        singular=s.tolist(),
        rank=rank,
        condition=float(s[0] / s[-1]) if rank == 4 else None,
        weakest_direction=v[-1].tolist(),
        linearized_std=np.sqrt(np.sum((v / s[:, None]) ** 2, axis=0)).tolist() if rank == 4 else None,
    )


def solve(model, target, sigma, q0, limit, prior=None):
    """A shared forward and JVP evaluation per proposal, with exact call counts."""
    from scipy.optimize import least_squares

    verify(
        target.ndim == 1 and sigma.shape == target.shape and np.all(sigma > 0) and np.isfinite(sigma).all(),
        "error scales",
    )
    tick, work = perf_counter(), process_time()
    history = []
    previous = None
    cached = None

    def evaluate(q):
        nonlocal previous, cached
        if previous is None or not np.array_equal(previous, q):
            (pred, jac), timing = model(q)
            pred, jac = np.asarray(pred), np.asarray(jac)
            verify(pred.shape == target.shape == sigma.shape and jac.shape == (len(target), 4), "inverse dimensions")
            r = (pred - target) / sigma
            j = jac / sigma[:, None]
            verify(np.isfinite(r).all() and np.isfinite(j).all(), "nonfinite residual or Jacobian")
            if prior is not None:
                r = np.r_[r, (q - 1.0) / prior]
                j = np.vstack((j, np.eye(4) / prior))
            cached = r, j
            previous = np.array(q)
            history.append(
                dict(
                    q=q.tolist(),
                    cost=float(r @ r / 2),
                    grad_inf=float(np.max(abs(j.T @ r))),
                    diagnostic=condition(j[: len(target)]),
                    **timing,
                )
            )
        return cached

    result = least_squares(
        lambda q: evaluate(q)[0],
        q0,
        jac=lambda q: evaluate(q)[1],
        bounds=(LOWER, UPPER),
        method="trf",
        max_nfev=limit,
        ftol=1.0e-8,
        xtol=1.0e-8,
        gtol=1.0e-8,
    )
    return dict(
        q=result.x.tolist(),
        cost=float(result.cost),
        status=int(result.status),
        message=result.message,
        optimality=float(result.optimality),
        at_bound=result.active_mask.tolist(),
        jacobian_requests=int(result.njev),
        residual_requests=int(result.nfev),
        executions=len(history),
        history=history,
        evaluation_cpu_s=sum(r["cpu_s"] for r in history),
        cpu_s=process_time() - work,
        wall_s=perf_counter() - tick,
    )


def physical(q, site, column, params, days):
    from .compact_model import integrate

    return integrate(site, column, q * params, days)[1].obs


def fast(q, site, column, params, days):
    from .compact_fast import integrate

    return integrate(site, column, q * params, days)[1].obs


def daily(q, site, initial, params, encoded, p, norm):
    from .daily_reduced import scan

    return scan(site, initial, q * params, encoded, p, norm)[1].obs


def matrix(fn):
    import jax
    import jax.numpy as jnp

    def fused(q, *args):
        def predict(z):
            return observe(fn(z, *args))

        def direction(v):
            return jax.jvp(predict, (q,), (v,))

        return jax.vmap(direction, out_axes=(None, 1))(jnp.eye(4))

    return fused


def profile(function, *args):
    import jax

    exe, build = compile_checked(function, *args)
    result, timing = execute(exe, *args)
    return jax.block_until_ready(result), dict(build=build, timing=timing)


def candidate(args, site, state, params, days, record):
    import jax

    from . import daily_reduced as model

    if args.solver == "daily":
        p, norm, receipt = fit.load_fit(args.fit, args.step)

        def prepare(p, norm, col, d):
            return model.begin(p, col), model.encode(p, norm, d)

        (initial, encoded), timing = profile(prepare, p, norm, state, days)
        record.update(fit=receipt, weather=timing)
        method = daily
        values = (site, initial, params, encoded, p, norm)
    else:
        method = fast if args.solver == "fast" else physical
        values = (site, state, params, days)
    q0 = np.ones(4)
    values = jax.block_until_ready(jax.device_put(values))
    exe, record["inverse_build"] = compile_checked(matrix(method), q0, *values)

    def call(q):
        return execute(exe, q, *values)

    return call


def physical_error(y, ref, observations, sigma, days):
    observed = np.asarray(observe(y[:days]))
    r = (observed - observations) / sigma
    return dict(
        objective=float(r @ r / 2),
        rms_in_sigma=float(np.sqrt(np.mean(r * r))),
        calibration=metrics(ref[:days], y[:days]),
        later=metrics(ref[days:], y[days:]) if len(y) > days else None,
    )


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax
    import scipy

    verify(not args.learned and (args.solver == "daily") == bool(args.fit), "model selection")
    verify(
        args.days > 0 and args.days % 365 == 0 and args.check_days >= args.days and args.check_days % 365 == 0,
        "calendar",
    )
    verify(
        len(set(args.arms)) == len(args.arms) and args.limit > 0 and (args.prior is None or args.prior > 0), "options"
    )
    verify(
        min(args.noise) >= 0
        and np.isfinite(args.noise).all()
        and len({f"{x:g}" for x in args.noise}) == len(args.noise),
        "noise factors",
    )
    record = dict(
        **identity(args),
        scipy=scipy.__version__,
        solver=args.solver,
        days=args.days,
        check_days=args.check_days,
        channels=CHANNELS,
        obs=OBS,
        parameter_names=PARAMS,
        bounds=[LOWER.tolist(), UPPER.tolist()],
        prior=args.prior,
        script=scripts(MODEL_FILES),
        results={},
    )
    data, met = read_case(args, ident, record)
    site, state, params, days, _, _ = data
    training = interval(days, int(state.clock), 0, args.days)
    full = interval(days, int(state.clock), 0, args.check_days)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    record.update(first_year=met["years"][0]["year"], baseline=params.tolist(), load_cpu_s=process_time() - c)

    def save():
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(dest / "run.json", record)

    predict = candidate(args, site, state, params, training, record)
    q0 = np.ones(4)
    (before, jac), timing = predict(q0)
    record.update(
        first_call=timing, initial_jacobian=np.asarray(jac).tolist(), initial_projection=np.asarray(before).tolist()
    )
    save()
    print("ready", args.solver, timing, record["peak_mib"], flush=True)
    targets = {}
    for key in args.arms:
        z, receipt = fit.labels(args.targets, record["origin"], key, full)
        truth = z["obs"]
        expected = np.array(ARMS[key])
        np.testing.assert_array_equal(params * expected, receipt["parameters"])
        clean = np.asarray(observe(truth[: args.days]))
        sigma = normalize(clean)
        targets[key] = truth, clean, sigma
        for scale in args.noise:
            seed = args.seed + HOLDOUTS.index(key)
            y = clean + np.random.default_rng(seed).normal(size=clean.shape) * sigma * scale
            result = solve(predict, y, sigma, q0, args.limit, args.prior)
            q = np.array(result["q"])
            tag = f"{key}-noise{scale:g}"
            record["results"][tag] = dict(
                arm=key,
                noise=scale,
                seed=seed,
                reference=receipt,
                expected=expected.tolist(),
                diagnostics=result,
                physical_parameters=(q * params).tolist(),
                relative_error_percent=((q / expected - 1) * 100).tolist(),
                observations=y.tolist(),
                sigma=sigma.tolist(),
            )
            save()
            print(tag, result["executions"], result["cost"], q, result["evaluation_cpu_s"], flush=True)

    # This replay is the original compact control, independent of the scanned
    # solver and of the learned model. The full delivery driver is a separate check.
    args_p = jax.block_until_ready(jax.device_put((site, state, params, full)))
    verify_fn, record["replay_build"] = compile_checked(physical, q0, *args_p)
    start, record["initial_physical_cost"] = execute(verify_fn, q0, *args_p)
    base = fit.labels(args.targets, record["origin"], "base", full)[0]["obs"]
    np.testing.assert_allclose(start, base, atol=1.0e-8, rtol=0)
    np.testing.assert_array_equal(np.asarray(start)[:, 0] == 0, base[:, 0] == 0)
    for tag, row in record["results"].items():
        q = np.asarray(row["diagnostics"]["q"])
        actual, timing = execute(verify_fn, q, *args_p)
        a = np.asarray(actual)
        verify(np.isfinite(a).all(), "invalid replay")
        truth, clean, sigma = targets[row["arm"]]
        row.update(
            replay_cost=timing,
            baseline_physical=physical_error(base, truth, clean, sigma, args.days),
            fitted_physical=physical_error(a, truth, clean, sigma, args.days),
            fitted_physical_noisy_cost=physical_error(a, truth, np.asarray(row["observations"]), sigma, args.days)[
                "objective"
            ],
            archive=package.save_npz(dest / (tag + ".npz"), dict(obs=a, clock=full.end_clock)),
        )
        save()
        print(
            "replay",
            tag,
            row["baseline_physical"]["objective"],
            row["fitted_physical"]["objective"],
            timing,
            flush=True,
        )
    verify(record["script"] == scripts(MODEL_FILES), "source changed")
    record.update(complete=True)
    save()


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(days=1095)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--solver", choices=("daily", "fast", "control"), default="daily")
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--check-days", type=int, default=2190)
    parser.add_argument("--arms", choices=HOLDOUTS, nargs="+", default=list(HOLDOUTS))
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--prior", type=float)
    run(parser.parse_args())
