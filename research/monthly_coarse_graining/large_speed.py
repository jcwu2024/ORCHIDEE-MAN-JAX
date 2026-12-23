"""In-memory cold-origin forecast and four-parameter AD timing on one CPU."""

import traceback
from time import perf_counter, process_time

import jax
import jax.numpy as jnp
import numpy as np
import psutil
from jax.experimental import checkify

from . import compact_run, daily_inverse, large_loss, large_model
from .bridge_runtime_core import observation
from .checked_fit import preserve_checks

# Four equally weighted physical quantities, using fixed scales and a uniform
# weighting over years and months. No observation targets enter this benchmark.
SCALES = (1.0, 1.0, 10.0, 10.0)  # flux g C m^-2 day^-1, stocks Mg DM ha^-1
DIRECTION = (0.5, -0.25, 0.75, -1.0)  # nominal parameter-multiplier coordinates
TOL = 1e-8


def projection(years):
    per_year = np.repeat(
        np.asarray([1 / (4 * 12 * SCALES[0]), 1 / (4 * 12 * SCALES[1]), 1 / (4 * SCALES[2]), 1 / (4 * SCALES[3])]),
        (12, 12, 1, 1),
    )
    return np.tile(per_year, years) / years


def _check_trajectory(case, end, daily):
    """Recompute the prescribed-stock ledger and retain every checked day."""
    obs, c = daily.obs, daily.carbon
    seed_amount = case.seed[:12].sum()
    initial = case.column.plant.carbon[:12].sum()
    source = jnp.zeros_like(c.live_carbon).at[0].set(seed_amount)
    delta = jnp.diff(jnp.concatenate((initial[None], c.live_carbon)))
    live_gap = delta - source - obs[:, 1] + c.death + c.turnover
    npp_gap = obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]
    checkify.check(
        jnp.all(daily.clock == case.days.end_clock) & (end.clock == case.days.end_clock[-1]),
        "incomplete source clock",
    )
    checkify.check(
        jnp.all(c.valid)
        & jnp.all(jnp.abs(c.balance) < TOL)
        & jnp.all(jnp.abs(live_gap) < TOL)
        & jnp.all(jnp.abs(npp_gap) < TOL)
        & jnp.all(jnp.abs(live_gap - c.balance) < TOL),
        "inconsistent daily carbon ledger",
    )
    checkify.check(
        (initial == 0)
        & (seed_amount > 0)
        & jnp.all(obs[0, jnp.array([0, 1, 4, 5])] == 0)
        & (daily.active[0] == 0)
        & (jnp.abs(end.plant.carbon[:12].sum() - c.live_carbon[-1]) < TOL),
        "cold prescribed cohort or final stock",
    )
    carbon_obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth), axis=1)
    checkify.check(
        jnp.all(obs == carbon_obs)
        & jnp.all((daily.active >= 0) & (daily.active <= 48))
        & jnp.all(daily.min_q >= 0)
        & jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves((daily, end))])),
        "invalid daily or final state",
    )


def trajectory(q, case, p, norm, *, signed=True):
    """Full continuous cold trajectory, with differentiable annual recomputation."""
    years = len(case.days.end_clock) // 365
    params = case.params * q
    blocks = jax.tree.map(lambda x: x.reshape((years, 365, *x.shape[1:])), case.days)
    first = jax.tree.map(lambda x: x[0], blocks)

    def start(day_block):
        return large_loss.unroll(
            p,
            norm,
            case.site,
            case.column,
            params,
            case.seed,
            day_block,
            signed=signed,
            trace=False,
            remat=True,
        )

    state, daily = jax.checkpoint(start)(first)
    if years > 1:
        rest = jax.tree.map(lambda x: x[1:], blocks)

        def advance(previous, day_block):
            return large_model.hybrid_continue(
                case.site,
                previous,
                params,
                day_block,
                p,
                norm,
                signed=signed,
                trace=False,
                remat=True,
            )

        state, suffix = jax.lax.scan(jax.checkpoint(advance), state, rest)
        daily = jax.tree.map(lambda a, b: jnp.concatenate((a, b.reshape((-1, *b.shape[2:])))), daily, suffix)
    _check_trajectory(case, state, daily)
    return state, daily


def _scalar(q, case, p, norm, cotangent):
    _, daily = trajectory(q, case, p, norm)
    return jnp.vdot(cotangent, daily_inverse.observe(daily.obs))


def _reverse(q, case, p, norm, cotangent):
    checked = preserve_checks(_scalar)
    return jax.value_and_grad(checked)(q, case, p, norm, cotangent)


def _tangent(q, case, p, norm, cotangent, direction):
    checked = preserve_checks(_scalar)
    return jax.jvp(lambda a: checked(a, case, p, norm, cotangent), (q,), (direction,))


def _finite(x):
    x = float(x)
    return x if np.isfinite(x) else None


def diagnostics(case, output, error):
    """Report full diagnostics only when checkify accepted the trajectory.

    An invalid trajectory can still expose the first nonvalid carbon record.
    Values after it are not read for the accepted-day summaries.
    """
    state, daily = output
    obs, c = np.asarray(daily.obs), daily.carbon
    live = np.asarray(c.live_carbon)
    source = np.zeros_like(live)
    source[0] = np.asarray(case.seed[:12]).sum()
    residual = np.diff(np.r_[np.asarray(case.column.plant.carbon[:12]).sum(), live])
    residual = residual - source - obs[:, 1] + c.death + c.turnover
    npp = obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]
    bad = np.flatnonzero(
        ~np.asarray(c.valid)
        | ~np.isfinite(obs).all(axis=1)
        | ~np.isfinite(residual)
        | ~np.isfinite(npp)
        | ~np.isfinite(c.balance)
        | (np.abs(residual) >= TOL)
        | (np.abs(npp) >= TOL)
        | (np.abs(c.balance) >= TOL)
        | (np.asarray(daily.clock) != np.asarray(case.days.end_clock))
    )
    first_bad = int(bad[0]) if bad.size else len(obs)
    row = dict(
        attempted_last_clock=int(state.clock),
        last_clock=int(state.clock) if error is None else None,
        negative_days=int((obs[:, 0] < 0).sum()) if error is None else None,
        closure=None,
        first_invalid_carbon_clock=int(daily.clock[first_bad]) if first_bad < len(obs) else None,
        first_invalid_carbon_gpp=_finite(obs[first_bad, 0]) if first_bad < len(obs) else None,
        carbon_valid_prefix_days=first_bad,
        carbon_valid_prefix_negative_days=int((obs[:first_bad, 0] < 0).sum()),
        carbon_valid_prefix_last_clock=int(daily.clock[first_bad - 1]) if first_bad else None,
    )
    if error is None:
        row["closure"] = dict(
            live_gC=_finite(np.max(np.abs(residual))),
            npp_gC=_finite(np.max(np.abs(npp))),
            reported_live_gC=_finite(np.max(np.abs(c.balance))),
        )
        row["terminal"] = dict(AGB=float(obs[-1, 2]), BGB=float(obs[-1, 3]))
    return row


def _memory():
    info = psutil.Process().memory_info()
    return dict(
        rss_bytes=int(info.rss),
        peak_rss_bytes=int(info.peak_wset) if hasattr(info, "peak_wset") else None,
        peak_private_bytes=int(info.peak_pagefile) if hasattr(info, "peak_pagefile") else None,
    )


def _timing(start, cpu):
    return dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu)


def _error():
    return traceback.format_exc()


def _run_kernel(fn, args, repeats, inspect):
    """Return timings and error evidence, retaining the first valid result."""
    row = dict(status="failed", build=None, warmup=None, calls=[], median_s=None)
    start, cpu = perf_counter(), process_time()
    try:
        executable, row["build"] = compact_run.compile_checked(fn, *args)
    except Exception:
        row.update(error=_error(), phase="build", build_failure=_timing(start, cpu), memory=_memory())
        return row, None

    previous = None
    for i in range(repeats + 1):
        start, cpu = perf_counter(), process_time()
        call = dict(status="failed")
        if i == 0:
            row["warmup"] = call
        else:
            row["calls"].append(call)
        try:
            (error, out), timing = compact_run.measured(lambda: jax.block_until_ready(executable(*args)))
            call.update(timing, memory=_memory())
            err = error.get()
            result = jax.device_get(out)
            call["diagnostics"] = inspect(result, err)
            failure = err or call["diagnostics"].get("numerical_error")
            if failure is not None:
                call["error"] = failure
                raise ValueError(failure)
            if previous is not None:
                jax.tree.map(np.testing.assert_array_equal, previous, result)
            else:
                previous = result
            call.update(status="ok", repeated_equal=True if i else None)
        except Exception:
            if "wall_s" not in call:
                call.update(_timing(start, cpu), memory=_memory())
            if "error" not in call:
                call["error"] = _error()
            row.update(error=call["error"], phase="warmup" if i == 0 else "hot")
            return row, None
    walls = [r["wall_s"] for r in row["calls"]]
    cpus = [r["cpu_s"] for r in row["calls"]]
    row.update(
        status="ok",
        median_s=float(np.median(walls)),
        min_s=float(min(walls)),
        max_s=float(max(walls)),
        median_cpu_s=float(np.median(cpus)),
    )
    return row, previous


def _differentiate_summary(output, error):
    value, derivative = output
    flat = np.asarray(derivative).ravel()
    summary = dict(value=_finite(value), derivative=[_finite(x) for x in flat])
    if error is None and (summary["value"] is None or any(x is None for x in summary["derivative"])):
        summary["numerical_error"] = "nonfinite ecological parameter derivative"
    return summary


def _ad_check(forward_value, reverse, tangent, direction, params):
    rv, gradient = reverse
    fv, dot = tangent
    adjoint_dot = float(np.asarray(gradient) @ direction)
    value_errors = [abs(float(rv) - forward_value), abs(float(fv) - forward_value)]
    value_limit = TOL * (1 + abs(forward_value))
    dot_error = abs(adjoint_dot - float(dot))
    dot_limit = TOL * (1 + max(abs(adjoint_dot), abs(float(dot))))
    return dict(
        passed=bool(max(value_errors) <= value_limit and dot_error <= dot_limit),
        forward_value=forward_value,
        reverse_value=float(rv),
        tangent_value=float(fv),
        value_errors=value_errors,
        value_limit=value_limit,
        reverse_dot=adjoint_dot,
        tangent=float(dot),
        error=dot_error,
        limit=dot_limit,
        multiplier_gradient=np.asarray(gradient).tolist(),
        physical_gradient=(np.asarray(gradient) / params).tolist(),
    )


def measure(case, p, norm, *, repeats=3):
    """Time independent signed/strict forwards and a signed 4-parameter VJP.

    The caller provides the cold-origin case and frozen weights. This function
    performs no I/O. It accepts complete no-leap years, including short test
    trajectories. The intended production call uses 50 years.
    """
    n = len(case.days.end_clock)
    params = np.asarray(case.params)
    if n == 0 or n % 365 or repeats < 1 or int(case.column.clock) != 0 or case.seed is None:
        raise ValueError("expected cold clock zero, complete no-leap years and positive repeats")
    if params.shape != (4,) or not np.isfinite(params).all() or not np.all(params > 0):
        raise ValueError("expected four positive nominal ecological parameters")
    np.testing.assert_array_equal(case.days.end_clock, 48 * np.arange(1, n + 1))
    np.testing.assert_array_equal(case.days.new_year, np.arange(n) % 365 == 0)
    cpu = psutil.Process().cpu_affinity()
    if len(cpu) != 1 or jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("requires one pinned CPU and JAX double precision")
    years = n // 365
    direction = np.asarray(DIRECTION)
    weights = projection(years)
    args, put = compact_run.measured(
        lambda: jax.block_until_ready(jax.device_put((np.ones(4), case, p, norm, weights, direction)))
    )
    q, dev_case, dev_p, dev_norm, cotangent, dev_direction = args
    forward_args = q, dev_case, dev_p, dev_norm
    report = dict(
        status="failed",
        days=n,
        years=years,
        repeats=repeats,
        cpu_affinity=cpu,
        parameter_axes=list(compact_run.PARAMS),
        parameters=params.tolist(),
        direction=direction.tolist(),
        projection_scales=list(SCALES),
        projection_channels=list(daily_inverse.CHANNELS),
        projection_length=len(weights),
        execution="full cold trajectory in annual checkpointed blocks",
        device_put=put,
        initial_memory=_memory(),
        signed={},
        strict={},
    )
    forwards = {}
    for mode in ("signed", "strict"):
        signed = mode == "signed"

        def forward(q, case, p, norm):
            return trajectory(q, case, p, norm, signed=signed)

        row, out = _run_kernel(forward, forward_args, repeats, lambda x, err: diagnostics(case, x, err))
        report[mode].update(status=row["status"], forward=row)
        forwards[mode] = out
    signed = report["signed"]
    if forwards["signed"] is None:
        reason = "signed forecast unavailable"
        signed.update(reverse=dict(status="skipped", reason=reason), jvp=dict(status="skipped", reason=reason))
        report["final_memory"] = _memory()
        return report
    forward_value = float(weights @ observation(forwards["signed"][1].obs))
    reverse, reverse_out = _run_kernel(_reverse, (*forward_args, cotangent), repeats, _differentiate_summary)
    tangent, tangent_out = _run_kernel(_tangent, (*forward_args, cotangent, dev_direction), 1, _differentiate_summary)
    signed.update(reverse=reverse, jvp=tangent, projected_value=forward_value)
    if reverse_out is not None and tangent_out is not None:
        signed["duality"] = _ad_check(forward_value, reverse_out, tangent_out, direction, params)
        if signed["duality"]["passed"]:
            signed["status"] = report["status"] = "ok"
        else:
            signed["status"] = report["status"] = "duality_failed"
    else:
        signed["status"] = "failed"
    report["final_memory"] = _memory()
    return report
