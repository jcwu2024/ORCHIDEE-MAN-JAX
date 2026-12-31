"""One frozen parameter vector, ten contiguous blocks, exactly one physical initialization.

The forecast interface does not accept a target or a start column after 1961.
"""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from .. import compact_package, forge_bench, forge_steps
from ..d16 import panel, windows
from . import engine, model, route, source, split
from .split import require


def advance(weights, norm, site, state, params, seed, days):
    """Single-station primitive, also usable on CPU. No teacher state argument."""

    def year(x, y):
        end, trace = model.integrate(weights, norm, site, x, params, seed, y)
        ok = engine.finite((end, trace)) & (trace.balance.max() < 1e-8) & jnp.all(trace.clock == y.end_clock)
        return end, (
            trace.obs[-1, 2:4],
            trace.balance.max(0),
            ok,
            (trace.obs[:, 0] < 0).sum(),
            (trace.controls[:, -1] <= 0.01).sum(),
        )

    years = jax.tree.map(lambda x: x.reshape(5, 365, *x.shape[1:]), days)
    return jax.lax.scan(year, state, years)


def inputs(db, station, first, origin):
    m, raw, _ = db.read(station, first, score=True)
    if first == 1961:
        require(origin is None, "duplicate initialization")
        item = compact_package.rebuild(raw["origin"])
        init = model.begin(source.start_state(raw["start"]))
        require(int(init.clock) == 0 and not np.any(init.plant.carbon), "origin")
        origin = (item, init, m["files"]["origin"]["arrays"])
    else:
        require(raw.keys() == {"weather", "labels"} and origin is not None, "unexpected restart")
    require(origin[2] == m["files"]["origin"]["arrays"], "origin identity")
    days = source.check_weather(raw["weather"], m["years"], origin[0], first_year=first)
    label = raw["labels"]
    np.testing.assert_array_equal(days.end_clock, label["clock"])
    require(label["obs"].shape == (1825, 6) and np.isfinite(label["obs"]).all(), "year-end reference")
    return origin, days, label["obs"][364::365, 2:4], m["flags"]


def prepare(db, stations, first, prior):
    t = perf_counter()
    valid = {}
    failures = {}
    for s in stations:
        try:
            valid[s] = inputs(db, s, first, prior.get(s))
        except windows.OutsideDomain as exc:
            failures[s] = dict(reason=str(exc), category="unsupported", first=first)
        except Exception as exc:
            # Record the station, disallow selection on incomplete source integrity.
            failures[s] = dict(reason=str(exc), category="teacher_read", first=first)
    return valid, failures, perf_counter() - t


class Forecast:
    """Four arguments plus live state. The only transfer back is the small annual summary."""

    def __init__(self, norm, size):
        self.norm = norm
        self.size = size
        self.fn = jax.jit(jax.vmap(checkify.checkify(advance), in_axes=(None, None, 0, 0, 0, 0, 0)))
        self.exe = None
        self.build = None

    def batch(self, db, weights, stations):
        require(db.use == "evaluate" and 1 <= len(stations) <= self.size, "score lane")
        reports = {
            s: dict(predicted=[], reference=[], flags={}, negative_days=0, low_leaf_days=0, peak=0.0, complete_years=0)
            for s in stations
        }
        failed = {}
        timings = []
        t0 = perf_counter()
        with ThreadPoolExecutor(max_workers=1) as io:
            future = io.submit(prepare, db, stations, 1961, {})
            for first in route.YEARS:
                t = perf_counter()
                ready, issues, seconds = future.result()
                wait = perf_counter() - t
                failed.update(issues)
                if first == 1961:
                    lanes = list(ready)
                    if not lanes:
                        break
                    n = len(lanes)
                    lanes += [lanes[-1]] * (self.size - n)
                    origins = {s: ready[s][0] for s in lanes}
                    records = [
                        (origins[s][0]["site"], origins[s][1], origins[s][0]["params"], origins[s][0]["seed"])
                        for s in lanes
                    ]
                    site, state, params, seed = jax.device_put(forge_steps.stack(*records))
                active = [s for s in lanes[:n] if s not in failed]
                if not active:
                    break
                if first < 2006:
                    future = io.submit(prepare, db, active, first + 5, origins)
                t = perf_counter()
                # A failed lane is retained only as discarded padding. No other station consumes its output.
                block = forge_steps.stack(*(ready[s if s in ready else active[-1]][1] for s in lanes))
                args = jax.block_until_ready((weights, self.norm, site, state, params, seed, jax.device_put(block)))
                transfer = perf_counter() - t
                if self.exe is None:
                    self.exe, self.build = forge_bench.build(self.fn, args)
                    print("compiled forecast", self.size, self.build, flush=True)
                t = perf_counter()
                err, (state, summary) = jax.block_until_ready(self.exe(*args))
                compute = perf_counter() - t
                t = perf_counter()
                errors, (year_end, ledger, valid, neg, low), clocks = jax.device_get((err, summary, state.clock))
                for i, s in enumerate(lanes[:n]):
                    if s in failed:
                        continue
                    reason = jax.tree.map(lambda x: x[i], errors).get()
                    if reason or not valid[i].all() or clocks[i] != (first + 4 - 1960) * 17520:
                        failed[s] = dict(
                            reason=reason or "closure, nonfinite or clock", category="forecast", first=first
                        )
                        continue
                    r = reports[s]
                    r["predicted"].extend(year_end[i].tolist())
                    r["reference"].extend(ready[s][2].tolist())
                    r["flags"][str(first)] = ready[s][3]
                    r["complete_years"] += 5
                    r["peak"] = max(r["peak"], float(ledger[i].max()))
                    r["negative_days"] += int(neg[i].sum())
                    r["low_leaf_days"] += int(low[i].sum())
                timings.append(
                    dict(
                        first=first,
                        read_s=seconds,
                        wait_s=wait,
                        transfer_s=transfer,
                        compute_s=compute,
                        readback_s=perf_counter() - t,
                    )
                )
        for s, r in reports.items():
            r["passed"] = s not in failed
            r["strict"] = r["passed"] and r["negative_days"] == 0
            if r["passed"]:
                require(r["complete_years"] == 50, "incomplete")
                r["metrics"] = panel.stocks(r["reference"], r["predicted"])
            else:
                r["failure"] = failed[s]
        return reports, dict(seconds=perf_counter() - t0, blocks=timings)


def summarize(rows):
    successes = {k: r for k, r in rows.items() if r["passed"]}
    failures = {k: r["failure"] for k, r in rows.items() if not r["passed"]}
    summary = {}
    if successes:
        for k in next(iter(successes.values()))["metrics"]:
            summary[k] = float(np.mean([r["metrics"][k] for r in successes.values()]))
    # Equal weight to stock and growth. AGB and BGB are scaled separately.
    score = None
    if successes:
        score = float(
            np.mean(
                [
                    0.5 * summary["mae_" + key] / stock
                    + 0.25 * summary["net5_mae_" + key] / five
                    + 0.25 * summary["late_net_abs_" + key] / late
                    for key, stock, five, late in (("AGB", 15.0, 10.0, 15.0), ("BGB", 7.5, 5.0, 7.5))
                ]
            )
        )
    return dict(
        count=len(rows),
        passed=len(successes),
        failures=failures,
        strict=sum(r["strict"] for r in rows.values()),
        score=score,
        metrics=summary,
        rows=rows,
    )


def assess(db, forecast, weights, *, training_case=None):
    if training_case is None:
        ids = split.groups()["validation"]
        require(db.group == "validation" and set(ids) == set(db.stations), "complete validation set")
    else:
        ids = [training_case]
        require(db.group == "train" and training_case in db.stations, "pilot must use training station")
    rows = {}
    clocks = []
    for i in range(0, len(ids), forecast.size):
        r, clock = forecast.batch(db, weights, ids[i : i + forecast.size])
        rows.update(r)
        clocks.append(clock)
    require(rows.keys() == set(ids), "station denominator")
    return dict(**summarize(rows), training_probe=training_case is not None, times=clocks, build=forecast.build)
