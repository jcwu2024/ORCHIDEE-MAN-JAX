"""Cached, cold-source autonomous evaluation and independent yearly scoring."""

import re
import traceback
from functools import partial
from time import perf_counter, process_time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import compact_run, large_loss, large_model, large_speed
from .daily_boundary import Fields


def _forecast(case, p, norm, *, signed):
    """Run an annual nested scan, keeping the actual old state between years."""
    years = len(case.days.end_clock) // 365
    blocks = jax.tree.map(lambda x: x.reshape((years, 365, *x.shape[1:])), case.days)
    first = jax.tree.map(lambda x: x[0], blocks)
    state, (daily, prediction) = large_loss.unroll(
        p,
        norm,
        case.site,
        case.column,
        case.params,
        case.seed,
        first,
        signed=signed,
        trace=True,
        remat=False,
    )
    boundary = prediction.end
    if years > 1:
        rest = jax.tree.map(lambda x: x[1:], blocks)

        def advance(previous, day_block):
            updated, (record, pred, _) = large_model.hybrid_continue(
                case.site,
                previous,
                case.params,
                day_block,
                p,
                norm,
                signed=signed,
                trace=True,
                remat=False,
            )
            return updated, (record, pred.end)

        state, suffix = jax.lax.scan(advance, state, rest)
        daily, boundary = jax.tree.map(
            lambda a, b: jnp.concatenate((a, b.reshape((-1, *b.shape[2:])))),
            (daily, boundary),
            suffix,
        )

    large_speed._check_trajectory(case, state, daily)
    n = len(case.days.end_clock)
    # Some emitted fields are kept only for process scoring. Check them before
    # admitting any trajectory, including rows with dormant C3 activity.
    valid = jnp.all(jnp.stack([jnp.isfinite(x).reshape((n, -1)).all(axis=1) for x in boundary]), axis=0)
    valid = valid & jnp.all(boundary.qsurf >= 0, axis=1)
    bad_clock = jnp.min(jnp.where(valid, case.days.end_clock[-1] + 48, case.days.end_clock))
    checkify.check(jnp.all(valid), "invalid predicted boundary at {clock}", clock=bad_clock)
    return state, daily, boundary


def _admit(case):
    clocks = np.asarray(case.days.end_clock)
    if clocks.ndim != 1 or not clocks.size or clocks.size % 365:
        raise ValueError("forecast requires complete no-leap years")
    if np.asarray(case.column.clock).shape != () or int(case.column.clock) != 0:
        raise ValueError("forecast requires the cold initial clock 0")
    n = len(clocks)
    expected = 48 * np.arange(1, n + 1)
    bad = np.flatnonzero(clocks != expected)
    if bad.size:
        raise ValueError(f"non-consecutive source clock at {expected[bad[0]]}")
    flags = np.asarray(case.days.new_year)
    if flags.shape != (n,):
        raise ValueError("wrong new-year flag shape")
    bad = np.flatnonzero(flags != (np.arange(n) % 365 == 0))
    if bad.size:
        raise ValueError(f"invalid new-year flag at {expected[bad[0]]}")
    if case.seed is None or np.shape(case.seed) != (21,):
        raise ValueError("forecast requires the source first prescribed cohort")
    if np.shape(case.params) != (4,) or not np.isfinite(case.params).all():
        raise ValueError("forecast requires four finite actual physical parameters")
    return n


def _signature(values):
    return jax.tree.structure(values), tuple(
        (tuple(x.shape), x.dtype, getattr(x, "weak_type", False)) for x in jax.tree.leaves(values)
    )


def _failure_clock(message, diagnostics):
    """Use the clock in the actual checked error when available."""
    clocks = [int(x) for x in re.findall(r"\bat\s+(\d+)\b", message)]
    invalid = diagnostics.get("first_invalid_carbon_clock")
    if invalid is not None:
        clocks.append(int(invalid))
    cold_checks = (
        "cold root",
        "cold pre-prescribe",
        "cold carbon transition",
        "cold inundation",
        "prescribed first cohort",
        "inaugural day",
        "first noleap day",
        "empty imposed PFT14",
    )
    if any(s in message for s in cold_checks):
        clocks.append(48)
    return min(clocks) if clocks else None


def _boundary_shapes(boundary, n):
    if not isinstance(boundary, Fields):
        raise ValueError("expected predicted daily boundary fields")
    shapes = ((n, 48), (n, 48), (n, 48), (n, 48, 11), (n, 48, 11))
    if any(np.shape(a) != s for a, s in zip(boundary, shapes, strict=True)):
        raise ValueError("invalid daily boundary shape")


class Runner:
    """One frozen weight tree, with executables reused across equivalent cases.

    The only simulation inputs are actual case values and these fixed weights.
    A failed case returns diagnostic evidence but no trajectory for scoring.
    """

    def __init__(self, p, norm):
        weights = p, norm
        if not all(np.asarray(a).dtype == np.float64 and np.isfinite(a).all() for a in jax.tree.leaves(weights)):
            raise ValueError("expected finite double precision weights and normalization")
        self._weights = jax.block_until_ready(jax.device_put(weights))
        self._compiled = {}

    def forecast(self, case, *, signed):
        record = dict(
            status="failed",
            signed=bool(signed),
            days=None,
            years=None,
            build=None,
            build_reused=False,
            temp_bytes=None,
            transfer=None,
            call=None,
            readback=None,
            first_day_clock=None,
            last_clock=None,
            negative_days=None,
            closure=None,
            first_failure_clock=None,
        )
        start, cpu = perf_counter(), process_time()
        phase = "input"
        try:
            n = _admit(case)
            record.update(days=n, years=n // 365, parameters=np.asarray(case.params).tolist(), initial_clock=0)
            phase = "transfer"
            values, record["transfer"] = compact_run.measured(lambda: jax.block_until_ready(jax.device_put(case)))
            args = values, *self._weights
            key = n, bool(signed)
            signature = _signature(args)
            phase = "build"
            if key in self._compiled:
                executable, build, previous = self._compiled[key]
                if signature != previous:
                    raise ValueError("forecast case differs from the compiled shape or dtype")
                record["build_reused"] = True
            else:
                executable, build = compact_run.compile_checked(partial(_forecast, signed=bool(signed)), *args)
                self._compiled[key] = executable, build, signature
                record["build"] = build
            record["temp_bytes"] = build["temp_bytes"]

            phase = "call"
            (error, output), record["call"] = compact_run.measured(lambda: jax.block_until_ready(executable(*args)))
            message = error.get()
            phase = "readback"
            if message is not None:
                record.update(error=message, reason=message, phase="checked")
                # Return no rejected water/heat data. Retain only the checked
                # error and the diagnostic position of the first invalid row.
                try:
                    (end, daily), record["readback"] = compact_run.measured(lambda: jax.device_get(output[:2]))
                    record["first_day_clock"] = int(daily.clock[0])
                    record.update(large_speed.diagnostics(case, (end, daily), message))
                except Exception:
                    record["diagnostics_error"] = traceback.format_exc()
                record["first_failure_clock"] = _failure_clock(message, record)
                return record, None, None

            (end, daily, boundary), record["readback"] = compact_run.measured(lambda: jax.device_get(output))
            phase = "audit"
            _boundary_shapes(boundary, n)
            if daily.obs.shape != (n, 6) or not all(np.asarray(x).dtype == np.float64 for x in (*boundary, daily.obs)):
                raise ValueError("forecast observation or boundary dtype and shape")
            record["first_day_clock"] = int(daily.clock[0])
            record.update(large_speed.diagnostics(case, (end, daily), None))
            if (
                record["first_day_clock"] != 48
                or record["last_clock"] != n * 48
                or record["carbon_valid_prefix_days"] != n
                or not all(x is not None and 0 <= x < large_speed.TOL for x in record["closure"].values())
            ):
                raise ValueError("forecast failed independent carbon or clock audit")
            record["status"] = "ok"
            return record, daily.obs, boundary
        except Exception as error:
            message = str(error)
            record.update(
                reason=message,
                error=traceback.format_exc(),
                phase=phase,
                first_failure_clock=_failure_clock(message, record),
            )
            # If an independent audit rejected a completed device result, its
            # attempted clock is evidence, not an accepted endpoint or score.
            record.update(last_clock=None, closure=None, negative_days=None)
            record.pop("terminal", None)
            return record, None, None
        finally:
            record.update(wall_s=perf_counter() - start, cpu_s=process_time() - cpu, memory=large_speed._memory())


def _years(n):
    if not n or n % 365:
        raise ValueError("expected complete no-leap years")
    return n // 365


def annual(obs):
    """Year-end AGB/BGB and accumulated annual GPP, NPP, maintenance, growth."""
    obs = np.asarray(obs)
    if obs.ndim != 2 or obs.shape[1] != 6 or not np.isfinite(obs).all():
        raise ValueError("expected six finite daily observations")
    x = obs.reshape((_years(len(obs)), 365, 6))
    return np.concatenate((x[:, -1, 2:4], x[:, :, [0, 1, 4, 5]].sum(axis=1)), axis=1)


def process_errors(boundary, z):
    """End-of-interval absolute errors per year: supply, humidity, wetness, temperature."""
    n = len(boundary.humrel)
    years = _years(n)
    _boundary_shapes(boundary, n)
    names = ("humrel", "qsurf", "shumdiag", "stempdiag")
    targets = {k: np.asarray(z[k]) for k in names}
    following = {k: np.asarray(z["next_" + k]) for k in names[:2]}
    for k, a in targets.items():
        if a.shape != np.shape(getattr(boundary, k)):
            raise ValueError("unmatched teacher boundary: " + k)
    if any(a.shape != (n,) for a in following.values()):
        raise ValueError("unmatched following-step teacher boundary")
    if "clock" in z:
        np.testing.assert_array_equal(z["clock"], 48 * np.arange(1, n + 1))
    # The supplied h/q labels are the entry values for each half-hour.
    # Match daily_fit.sample: rows 2..48 followed by that day's next value.
    # Process one year at a time to avoid full-horizon residual allocations.
    result = np.empty((years, 4), dtype=np.float64)
    for year in range(years):
        days = slice(year * 365, (year + 1) * 365)
        for j, name in enumerate(names):
            pred = np.asarray(getattr(boundary, name)[days])
            target = targets[name][days]
            if name in following:
                target = np.concatenate((target[:, 1:], following[name][days, None]), axis=1)
            if not np.isfinite(pred).all() or not np.isfinite(target).all():
                raise ValueError("nonfinite process boundary: " + name)
            result[year, j] = np.mean(np.abs(pred - target))
    return result
