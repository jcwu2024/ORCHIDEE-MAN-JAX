"""Locate unobserved daily discontinuities in the frozen 021 long-gradient audit."""

import argparse
import gc
import json
import os
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import carbon_pilot as pilot
from . import compact_carbon as carbon
from . import compact_package as package
from . import daily_inverse as inverse
from . import daily_reduced as model
from . import long_gradient as original
from . import long_panel, long_shared, shared_gradient
from .compact_run import PARAMS, compile_checked, execute
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITE = "021.0-111.0"
PAIRS = ((1e-6, 0), (1e-6, 3), (1e-4, 1), (1e-4, 0), (1e-4, 3))
AXES = (0, 1, 3)
LIMIT_MIB = 1.3 * 1024
MIN_VIRTUAL_KIB = 8 * 1024**2
LIMIT_CPU = 600
SOURCES = (
    "long_events",
    "long_gradient",
    "long_panel",
    "long_shared",
    "shared_gradient",
    "daily_inverse",
    "carbon_pilot",
    "compact_carbon",
    "feedback",
    "daily_reduced",
    "daily_canopy",
    "daily_boundary",
)


def carbon_branches(state, forcing, params):
    """Read the actual pre-turnover quantities from the existing daily carbon equations.

    This projects the source operands without replacing any model transition.
    The caller checks post-migration age/fraction and turnover against it.
    """
    import jax.numpy as jnp

    stock, age, ages, frac = state[:12], state[12], state[13:17], state[17:]
    gpp, parts, resource = forcing[0], forcing[1:13], forcing[13]
    alloc_min, residence = params
    # carbon_pilot.day 69–87, copied expressions in the same evaluation order.
    demand = parts.sum()
    cost = jnp.minimum(demand, 0.8 * gpp)
    draw = jnp.where(gpp > 0, (demand - cost) * parts / jnp.where(demand > 0, demand, 1.0), jnp.eye(12)[7] * demand)
    gross = pilot.fractions(stock[0], age, resource, alloc_min) * (gpp - cost)
    allocation = jnp.where(gross > 0, gross * 0.72, gross)
    old = stock - draw
    prior = old + allocation
    live = jnp.where(prior < 0, pilot.FLOOR, prior)
    fresh = allocation[0]
    masses = (frac * old[0]).at[0].add(fresh)
    active = (fresh > 0) & (masses[0] > 0)
    a0 = ages[0] * (masses[0] - fresh) / jnp.where(active, masses[0], 1.0)
    ages = ages.at[0].set(jnp.where(active, jnp.maximum(0.0, a0), ages[0]))
    frac = masses / live[0]
    live = live - live / (365.0 * residence)
    # carbon_pilot.day 91–100, stomate_turnover.f90::turn 606–627.
    risk = frac * jnp.where(ages > 365.0, jnp.minimum(0.99, (ages / 730.0) ** 4 / 730.0), 0.0)
    prefix = jnp.cumprod(1 - risk)
    loss = risk * jnp.insert(prefix[:-1], 0, 1.0)
    remaining = (frac - loss) / prefix[-1]
    turnover = jnp.zeros_like(live)
    idx = jnp.array([0, 5, 6])
    turnover = turnover.at[idx].set(live[idx] * loss.sum())
    turnover = turnover.at[6].add((live[6] - turnover[6]) / 90.0)
    next_ages, next_frac = pilot.migrate(ages, remaining)
    lai = stock[0] * 0.0153
    raw_light = jnp.exp(-0.5 * lai)
    light = jnp.maximum(0.1, raw_light)
    sap = 1.05 * resource / (2 * light + resource)
    raw_root = 1.05 * light / (light + 2 * resource)
    root = jnp.maximum(0.15, raw_root)
    raw_foliage = 1 - root - sap
    return dict(
        age=ages,
        frac=frac,
        risk=risk,
        turnover=turnover,
        next_ages=next_ages,
        next_frac=next_frac,
        age_gate=ages > 365.0,
        prior_gate=prior < 0,
        gross_gate=gross > 0,
        cap_gate=demand > 0.8 * gpp,
        youngest_gate=active,
        migrate_repr=remaining > pilot.FLOOR,
        migrate_gate=remaining[:-1] / (730.0 / 4) > pilot.FLOOR,
        light_gate=raw_light < 0.1,
        root_gate=raw_root < 0.15,
        foliage_low=raw_foliage < 0.2,
        foliage_high=raw_foliage > 0.5,
        lai_gate=lai > 12,
    )


def trace_trajectory(q, site, initial, params, encoded, p, norm):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    actual = q * params

    def day(old, met):
        new, (daily, pred, canopy) = model.advance(site, old, actual, met, p, norm, trace=True)
        forcing = carbon.CompactCarbonForcing(
            canopy.gpp, met.air.temp_air, pred.end.growth, pred.end.stempdiag, pred.end.shumdiag
        )
        gpp, _, _, _, _, air, root, _ = carbon.fold(forcing, actual[1], site.geometry.root_weights)
        parts = carbon.maintenance_parts(old.plant.carbon[:12], air, root)
        f = jnp.concatenate((gpp[None], parts, daily.carbon.resource[None]))
        readout = carbon_branches(old.plant.carbon, f, actual[2:])
        # Shadow equations must recover the original observed transition, with
        # the same zero-control tolerance used for long forward parity.
        checkify.check(jnp.abs(gpp - daily.carbon.gpp) <= 1e-9 + 1e-10 * jnp.abs(daily.carbon.gpp), "shadow GPP")
        checkify.check(
            jnp.abs(readout["turnover"].sum() - daily.carbon.turnover) <= 1e-9 + 1e-10 * jnp.abs(daily.carbon.turnover),
            "shadow turnover",
        )
        checkify.check(
            jnp.all(
                jnp.abs(readout["next_ages"] - new.plant.carbon[13:17])
                <= 1e-9 + 1e-10 * jnp.abs(new.plant.carbon[13:17])
            ),
            "shadow post-age",
        )
        checkify.check(
            jnp.all(
                jnp.abs(readout["next_frac"] - new.plant.carbon[17:]) <= 1e-9 + 1e-10 * jnp.abs(new.plant.carbon[17:])
            ),
            "shadow post-fraction",
        )
        return new, (daily, readout | dict(entry=old.plant.carbon, exit=new.plant.carbon, forcing=f))

    def block(state, weather):
        return jax.lax.scan(day, state, weather)

    end, records = jax.lax.scan(block, initial, encoded)
    return end, original.flatten_blocks(records)


def daily_jvp(q, *values):
    """Complete unaggregated directional derivatives, retaining every cross-year carry."""
    import jax
    import jax.numpy as jnp

    def observe(z):
        _, daily = original.trajectory(model, z, *values, "daily")
        return daily.obs

    def direction(v):
        return jax.jvp(observe, (q,), (v,))

    primal, jac = jax.lax.map(direction, jnp.eye(4, dtype=q.dtype)[jnp.asarray(AXES)])
    return primal, jnp.moveaxis(jac, 0, -1)


def day_date(day):
    year, offset = divmod(day - 1, 365)
    stamp = date(2001, 1, 1) + timedelta(days=offset)
    return f"{long_panel.START_YEAR + year:04d}-{stamp.month:02d}-{stamp.day:02d}"


def gate_changes(base, changed):
    result = {}
    for name in base:
        if np.asarray(base[name]).dtype.kind != "b":
            continue
        a, b = np.asarray(base[name]), np.asarray(changed[name])
        verify(a.shape == b.shape, "gate layout")
        diff = a != b
        dates = np.flatnonzero(diff.reshape((len(diff), -1)).any(axis=1))
        if len(dates):
            d = dates[0]
            result[name] = dict(
                changes=int(diff.sum()),
                days=int(len(dates)),
                first_day=int(d + 1),
                date=day_date(int(d + 1)),
                indices=np.argwhere(diff[d]).tolist(),
            )
        else:
            result[name] = dict(changes=0, days=0, first_day=None, date=None, indices=[])
    return result


def daily_error(jac, minus, plus, sigma, h):
    """Reuse the original scaled tolerance with per-day GPP, Ra and stocks."""

    def select(a):
        return np.column_stack((a[:, 0], a[:, 4] + a[:, 5], a[:, 2], a[:, 3]))

    verify(len(jac) % 365 == 0 and len(sigma) == len(jac) // 365 * 26, "daily observation calendar")
    scales = np.repeat(sigma.reshape(-1, 26)[:, [0, 12, 24, 25]], 365, axis=0)
    finite = select((plus - minus) / (2 * h)) / scales
    exact = select(jac) / scales
    mismatch = abs(finite - exact) / (1e-6 + 1e-4 * np.maximum(abs(finite), abs(exact)))
    result = {}
    for i, name in enumerate(inverse.CHANNELS):
        dates = np.flatnonzero(mismatch[:, i] > 1)
        d = int(dates[0]) if len(dates) else None
        result[name] = dict(
            days=int(len(dates)),
            first_day=d + 1 if d is not None else None,
            date=day_date(d + 1) if d is not None else None,
            first_ad=float(exact[d, i]) if d is not None else None,
            first_fd=float(finite[d, i]) if d is not None else None,
            max_scaled=float(mismatch[:, i].max()),
        )
    return result


class Budget(original.Budget):
    def __init__(self, proc, started):
        super().__init__(proc)
        self.started = started

    def room(self):
        verify(long_panel.free_virtual_kib() > MIN_VIRTUAL_KIB, "available virtual memory below 8 GiB")
        self.check()

    def check(self):
        verify(self.peak() < LIMIT_MIB, f"memory limit: {self.peak():.1f} MiB")
        verify(process_time() - self.started < LIMIT_CPU, "600 core-second budget")

    def compile(self, fn, entry, name, *values):
        self.room()
        executable, timing = compile_checked(fn, *values)
        entry["builds"][name] = timing
        self.check()
        verify(timing["temp_bytes"] < LIMIT_MIB * 2**20, f"temporary allocation limit: {name}")
        return executable

    def call(self, executable, *values):
        self.room()
        result, timing = execute(executable, *values)
        self.check()
        return result, timing


def observed_error(archive):
    j, f = archive["jacobian"] / archive["sigma"][:, None], archive["finite"] / archive["sigma"][None, :, None]
    scaled = abs(f - j[None]) / (1e-6 + 1e-4 * np.maximum(abs(f), abs(j[None])))
    out = {}
    for h, axis in PAIRS:
        i = original.STEPS.index(h)
        missed = np.flatnonzero(scaled[i, :, axis] > 1)
        first = int(missed[0]) if len(missed) else None
        out[f"{h}-{axis}"] = dict(
            count=int(len(missed)),
            first=first,
            year=1963 + first // 26 if first is not None else None,
            within_year=first % 26 if first is not None else None,
        )
    return out


def trace_arrays(record):
    daily, branch = record
    return np.asarray(daily.obs), {k: np.asarray(v) for k, v in branch.items()}


def gap(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-10)
    return float(np.max(np.abs(a - b)))


def isolated_turnover(base, sides, params, h, axis, day, cohort):
    """Replay one original carbon day, then vary only the crossing cohort age."""
    import jax
    import jax.numpy as jnp

    i = day - 1
    replays = []
    for sign, data in ((0, base), (-1, sides[0]), (1, sides[1])):
        scale = np.ones(4)
        scale[axis] += sign * h
        p = np.asarray(params) * scale
        old, f = data["entry"][i], data["forcing"][i]
        new, ledger = pilot.day(jnp.asarray(old), jnp.asarray(f), jnp.asarray(p[2:]))
        replays.append(
            dict(
                sign=sign,
                gate=bool(data["age_gate"][i, cohort]),
                age=float(data["age"][i, cohort]),
                fraction=float(data["frac"][i, cohort]),
                risk=float(data["risk"][i, cohort]),
                turnover=float(ledger.turnover.sum()),
                state_gap=gap(np.asarray(new), data["exit"][i]),
                turnover_gap=gap(np.asarray(ledger.turnover), data["turnover"][i]),
            )
        )
    stock, forcing = jnp.asarray(base["entry"][i]), jnp.asarray(base["forcing"][i])
    actual = jnp.asarray(params[2:])
    # For the youngest class the pre-risk age is the old age multiplied by
    # the source allocation dilution. Other classes retain their entry age.
    dilution = float(base["age"][i, cohort] / stock[13 + cohort])
    verify(dilution > 0, "zero leaf-age dilution")
    center = 365.0 / dilution
    displacement = max(abs(float(side["entry"][i, 13 + cohort]) - center) for side in sides)
    verify(displacement > 0, "no age crossing")

    def sweep(value):
        end, ledger = pilot.day(stock.at[13 + cohort].set(value), forcing, actual)
        return jnp.concatenate((ledger.turnover, end[:12]))

    twin = []
    for factor in (1.0, 0.5, 0.25):
        delta = displacement * factor
        lo, hi = sweep(center - delta), sweep(center + delta)
        mid, derivative = jax.jvp(sweep, (jnp.asarray(center),), (jnp.asarray(1.0),))
        twin.append(
            dict(
                delta=float(delta),
                lower=np.asarray(lo).tolist(),
                upper=np.asarray(hi).tolist(),
                center=np.asarray(mid).tolist(),
                ad=np.asarray(derivative).tolist(),
                fd=np.asarray((hi - lo) / (2 * delta)).tolist(),
                jump=float(np.asarray(hi[:12] - lo[:12]).sum()),
            )
        )
    return dict(day=day, date=day_date(day), cohort=cohort + 1, replay=replays, age_center=center, sweep=twin)


def run(args):
    start, cpu = perf_counter(), process_time()
    verify(args.cpu == 0 and long_panel.free_virtual_kib() > MIN_VIRTUAL_KIB, "CPU0 and >8 GiB virtual memory required")
    os.environ.update(long_panel.ENV)
    proc, ident = runtime(args)
    budget = Budget(proc, cpu)
    import jax

    raw = (args.gradient / "run.json").read_bytes()
    report = json.loads(raw)
    complete = long_panel.read_json(args.gradient / "complete.json")
    ref = report["sites"][SITE]
    verify(
        complete["run"] == sha(raw) and complete["group"] == "train" and ref["status"] == "ok", "frozen gradient report"
    )
    backend, ck, candidate, _, digest = long_shared.fixed_training_candidate(args.fit, args.training)
    verify(
        backend.name == "daily" and candidate == report["candidate"] and digest == report["training_report"],
        "same weight provenance",
    )
    verify(all(report["source"].get(k) == v for k, v in scripts(SOURCES[1:]).items()), "source identity")
    archive = package.read_npz(args.gradient / SITE / "derivatives.npz", ref["derivatives"])
    saved_base = package.read_npz(args.gradient / SITE / "base.npz", ref["base_daily"])
    years, receipt = long_shared.fixed_physics(args.physical, SITE)
    verify(years == original.YEARS and receipt == ref["physical_admission"], "physical admission")
    case, target, checks = long_shared.verify_and_load(args, SITE, years, ident)
    np.testing.assert_array_equal(case.params, ref["baseline_parameters"])
    verify(case.origin == ref["case"] and checks == ref["physical"], "same physical case")
    del target
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(SOURCES),
        candidate=candidate,
        gradient=sha(raw),
        site=SITE,
        builds={},
        timings={},
        archive_error=observed_error(archive),
        arms={},
        pairs={},
    )
    args.output.mkdir(parents=True, exist_ok=False)

    def save():
        record.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=budget.peak())
        long_panel.save_json(args.output / "run.json", record)

    predictor = backend(args.fit, ck)
    record["stage"] = "weather"
    save()
    initial, encoded = original.encode_weather(model, predictor, case, budget, record)
    values = jax.block_until_ready(
        jax.device_put((case.site, initial, case.params, encoded, predictor.p, predictor.norm))
    )
    q = np.ones(4, dtype=np.float64)
    record["stage"] = "daily_jvp"
    save()
    executable = budget.compile(daily_jvp, record, "daily_jvp", q, *values)
    (primal, jac), record["timings"]["daily_jvp"] = budget.call(executable, q, *values)
    jac = np.asarray(jac)
    np.testing.assert_allclose(primal, np.broadcast_to(saved_base["obs"], np.shape(primal)), atol=1e-9, rtol=1e-10)
    verify(np.isfinite(jac).all(), "daily JVP finite")
    grouped = np.column_stack([np.asarray(inverse.observe(jac[:, :, i])) for i in range(len(AXES))])
    record["daily_jvp_gap"] = gap(grouped, archive["jacobian"][:, AXES])
    record["daily_jvp"] = package.save_npz(args.output / "daily-jvp.npz", dict(jacobian=jac, axes=np.asarray(AXES)))
    del executable, primal
    jax.clear_caches()
    gc.collect()
    save()

    record["stage"] = "shadow_trace"
    executable = budget.compile(trace_trajectory, record, "trace", q, *values)

    def trace(scale, key, old_name, old_sha):
        (end, output), elapsed = budget.call(executable, scale, *values)
        obs, branch = trace_arrays(output)
        check = dict(
            observations=gap(
                np.asarray(inverse.observe(obs)), package.read_npz(args.gradient / SITE / old_name, old_sha)["values"]
            )
        )
        if key == "base":
            check["daily"] = shared_gradient.compare_forward(package.flatten(output[0]), saved_base)
        verify(int(end.clock) == int(saved_base["clock"][-1]), "terminal clock")
        digest = package.save_npz(args.output / (key + ".npz"), branch | {"obs": obs})
        record["arms"][key] = dict(timing=elapsed, readback=check, sha=digest)
        save()
        return obs, branch

    obs, base = trace(q, "base", "branch-base.npz", ref["baseline_probe"])
    for h, axis in PAIRS:
        key = f"{h}-{axis}"
        row = next(r for r in ref["branch_changes"] if r["step"] == h and r["axis"] == PARAMS[axis])
        sides = []
        for sign in (-1, 1):
            slug = f"fd-{h}-{axis}-{sign}"
            old = next(r for r in row["pair"] if r["sign"] == sign)
            sides.append(trace(q + sign * h * np.eye(4)[axis], slug, slug + ".npz", old["sha"]))
        changes = [gate_changes(base, side[1]) for side in sides]
        result = dict(
            gates=changes,
            daily_error=daily_error(jac[:, :, AXES.index(axis)], sides[0][0], sides[1][0], archive["sigma"], h),
        )
        first = min(
            (r["age_gate"]["first_day"] for r in changes if r["age_gate"]["first_day"] is not None), default=None
        )
        if first is not None:
            cohorts = np.flatnonzero(
                (base["age_gate"][first - 1] != sides[0][1]["age_gate"][first - 1])
                | (base["age_gate"][first - 1] != sides[1][1]["age_gate"][first - 1])
            )
            result["isolated"] = [
                isolated_turnover(base, [s[1] for s in sides], case.params, h, axis, first, int(c)) for c in cohorts
            ]
        record["pairs"][key] = result
        save()
        print(key, "turnover first gate day", first, "daily", result["daily_error"], flush=True)
        del sides
    record["stage"] = "complete"
    verify(
        record["source"] == scripts(SOURCES) and sha((args.gradient / "run.json").read_bytes()) == record["gradient"],
        "source changed",
    )
    save()
    long_panel.save_json(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "physical", "fit", "training", "gradient", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=0)
    run(parser.parse_args())
