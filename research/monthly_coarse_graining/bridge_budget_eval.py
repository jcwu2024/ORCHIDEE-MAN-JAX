"""B12 six-year fixed-canopy forecasts with separate free and teacher-entry scans."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
MODES = ("open", "penalty", "closed")
CONDITIONS = ("day", "free")
SEEDS = (43, 71)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "water", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_budget as b
from . import bridge_budget_projection as projection
from . import bridge_soil_archive as archive
from . import bridge_soil_eval as e
from . import bridge_trace as trace
from . import bridge_water_balance as balance
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = e.require
BUDGET_ATOL = 1e-8
WINDOWS = e.WINDOWS


def rollout_free(p, scale, code, plant, initial, reset, rain, closed):
    """Only initial state and prescribed weather/plant are available to this scan."""

    def daily(old, rows):
        code_day, plant_day, rain_day = rows
        new, pred = b.decode(p, scale, code_day, plant_day, old, reset, rain_day, closed)
        return new, (pred, old)

    return jax.lax.scan(daily, initial, (code, plant, rain))[1]


def rollout_day(p, scale, code, plant, teacher, reset, rain, closed):
    """Every day starts from all four matching teacher states."""

    def daily(_, rows):
        code_day, plant_day, rain_day, old = rows
        _, pred = b.decode(p, scale, code_day, plant_day, old, reset, rain_day, closed)
        return None, (pred, old)

    return jax.lax.scan(daily, None, (code, plant, rain, teacher))[1]


def previous(initial, water, ledger):
    state = e.previous(e.State(initial.mc, initial.roots, initial.h), water)
    return b.State(*state, np.r_[initial.store, ledger[:-1, 0]])


def water_output(pred):
    water = pred.water
    return e.Output(water.h, water.growth, water.profile, water.mc, water.roots)


def ledger_of(fields):
    return np.stack([fields[k] for k in b.LEDGER], axis=-1)


def inputs_for(payload, fields, arm):
    initial = b.State(payload["initial_mc"], payload["reset"], payload["initial_h"], fields["store_start"][0])
    target = e.site_target(payload, arm)
    ledger = ledger_of(fields)
    teacher = previous(initial, target, ledger)
    np.testing.assert_array_equal(teacher.store, fields["store_start"])
    return initial, target, ledger, teacher


def checked_source(payload, physical, water, site, index, raw):
    receipt, other = physical["receipts"][site], water["receipts"][site]
    require(
        (receipt["case"], receipt["report"], receipt["reference"])
        == (other["case"], other["report"], other["reference"]),
        "B12 site reference",
    )
    rain = np.asarray(raw["rain"][index]).copy()
    values = np.asarray(raw["daily"][index]).copy()
    width = np.asarray(other["thickness"])
    dz = np.asarray(other["dz"])
    np.testing.assert_array_equal(width, (dz + np.r_[dz[1:], 0.0]) / 2)
    require(rain.shape == (e.DAYS,) and (rain >= 0).all() and (width > 0).all(), "B12 rain/thickness")
    np.testing.assert_allclose(np.expm1(payload["weather"][..., 7]).sum(axis=1), rain, atol=BUDGET_ATOL, rtol=0)
    fields = balance.fields_of(values)
    np.testing.assert_allclose(payload["mc"] @ width, fields["soil_end"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(fields["soil_start"][:, 0], payload["initial_mc"] @ width, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        0.4 * payload["plant"][..., 0] * payload["plant"][..., 1], fields["store_capacity"], atol=1e-12, rtol=0
    )
    return rain, values, width, dz


def packet(target, pred, entry):
    raw = e.packet(target, water_output(pred))
    raw.update(
        ledger=pred.ledger,
        raw_mc=pred.raw_mc,
        raw_ledger=pred.raw_ledger,
        residual=pred.residual,
        imbalance=pred.imbalance,
        ground=pred.ground,
        entry_mc=entry.mc,
        entry_roots=entry.roots,
        entry_h=entry.h,
        entry_store=entry.store,
        growth_end=pred.water.growth[:, -1],
        profile_end=pred.water.profile[:, -1],
    )
    return raw


def budget_values(raw, rain, width):
    before = raw["entry_mc"] @ width
    ground = rain + raw["entry_store"] - raw["ledger"][:, 0] - raw["ledger"][:, 1]
    soil_end = raw["mc"] @ width
    raw_end = raw["raw_mc"] @ width
    target = before + ground
    residual = target - soil_end - raw["ledger"][:, 2:].sum(axis=1)
    imbalance = target - raw_end - raw["raw_ledger"][:, 2:].sum(axis=1)
    x = np.concatenate((raw["raw_mc"] * width, raw["raw_ledger"][:, 2:]), axis=-1)
    y = np.concatenate((raw["mc"] * width, raw["ledger"][:, 2:]), axis=-1)
    return dict(
        before=before,
        ground=ground,
        soil_end=soil_end,
        raw_end=raw_end,
        target=target,
        residual=residual,
        imbalance=imbalance,
        x=x,
        y=y,
    )


def check_budget(raw, rain, capacity, scale, closed):
    """Independent NumPy arithmetic, KKT for all days, scalar bisection at selected days."""
    n = len(rain)
    width = np.asarray(scale.thickness)
    sigma = np.r_[scale.node_change, scale.rms[2:]]
    require(
        width.shape == (11,) and sigma.shape == (15,) and (width > 0).all() and (sigma > 0).all(),
        "B12 projection units",
    )
    shapes = dict(
        mc=(n, 11),
        raw_mc=(n, 11),
        ledger=(n, 6),
        raw_ledger=(n, 6),
        entry_mc=(n, 11),
        entry_roots=(n, 11),
        entry_h=(n,),
        entry_store=(n,),
        residual=(n,),
        imbalance=(n,),
        ground=(n,),
    )
    for key, shape in shapes.items():
        value = raw[key]
        require(value.dtype == np.float64 and value.shape == shape and np.isfinite(value).all(), (key, "budget shape"))
    for mc in (raw["mc"], raw["raw_mc"]):
        require(mc.min() >= -1e-12 and mc.max() <= 0.41 + 1e-12, "B12 node bounds")
    for ledger in (raw["ledger"], raw["raw_ledger"]):
        require(
            ledger[:, 3:].min() >= -BUDGET_ATOL
            and (ledger[:, 0] <= capacity + BUDGET_ATOL).all()
            and (ledger[:, 1] <= rain + raw["entry_store"] - ledger[:, 0] + BUDGET_ATOL).all(),
            "B12 ledger bounds",
        )
    np.testing.assert_array_equal(raw["ledger"][:, :2], raw["raw_ledger"][:, :2])
    values = budget_values(raw, rain, width)
    require(values["ground"].min() >= -BUDGET_ATOL, "B12 effective ground")
    result = {}
    for key in ("residual", "imbalance", "ground"):
        maximum = float(abs(values[key] - raw[key]).max())
        require(maximum <= BUDGET_ATOL, ("B12 independent ledger", key, maximum))
        result[key + "_max_abs_difference"] = maximum
    result["residual_max_abs"] = float(abs(values["residual"]).max())
    result["raw_residual_max_abs"] = float(abs(values["imbalance"]).max())
    if not closed:
        np.testing.assert_array_equal(raw["raw_mc"], raw["mc"])
        np.testing.assert_array_equal(raw["raw_ledger"], raw["ledger"])
        result.update(
            projected=False,
            kkt_max_abs=None,
            reference_max_abs=None,
            reference_days=0,
            reference_candidate_adjustment_max=None,
        )
        return result
    require(result["residual_max_abs"] <= BUDGET_ATOL, "B12 closed daily balance")
    x, y, target = (values[k] for k in ("x", "y", "target"))
    lo = np.zeros(15)
    lo[11] = -np.inf
    hi = np.r_[0.41 * width, np.full(4, np.inf)]
    weight = sigma**2
    free = (y > lo + BUDGET_ATOL) & (y < hi - BUDGET_ATOL)
    index = np.argmax(np.where(free, weight, 0.0), axis=1)
    days = np.arange(n)
    lam = (y[days, index] - x[days, index]) / weight[index]
    reconstruction = np.clip(x + lam[:, None] * weight, lo, hi)
    kkt = float(abs(reconstruction - y).max())
    require(kkt <= BUDGET_ATOL, ("B12 all-day projection KKT", kkt))
    selected = sorted(
        set(range(0, n, 365))
        | set(range(364, n, 365))
        | {
            0,
            n - 1,
            int(abs(values["imbalance"]).argmax()),
            int(abs(y - x).sum(axis=1).argmax()),
            int(raw["ledger"][:, 2].argmin()),
            int(raw["ledger"][:, 2].argmax()),
        }
    )
    reference_delta = input_delta = 0.0
    for i in selected:
        # Only remove roundoff-scale excursions from the numerical reference's
        # feasible candidate interface. The forward trajectory is unchanged.
        candidate = np.clip(x[i], lo, hi)
        input_delta = max(input_delta, float(abs(candidate - x[i]).max()))
        independent = projection.project_numpy(candidate, target[i], sigma, width)
        reference_delta = max(reference_delta, float(abs(independent - y[i]).max()))
    require(input_delta <= BUDGET_ATOL and reference_delta <= BUDGET_ATOL, "B12 scalar projection reference")
    result.update(
        projected=True,
        kkt_max_abs=kkt,
        reference_max_abs=reference_delta,
        reference_days=len(selected),
        reference_candidate_adjustment_max=input_delta,
    )
    return result


def verify_prediction(pred, entry, first, initial, teacher, target, plant, reset, rain, scale, condition, closed):
    wet = pred.water.wet
    amount = pred.water.amount
    require(
        np.isfinite(wet).all() and np.isfinite(amount).all() and (amount >= 0).all() and (amount <= 1).all(),
        "B12 neural layer outputs",
    )
    np.testing.assert_array_equal(pred.water.profile, np.where(wet > 0, amount, 0.0))
    expected = teacher if condition == "day" else previous(initial, water_output(pred), pred.ledger)
    for name, actual, reference in zip(b.State._fields, entry, expected, strict=True):
        np.testing.assert_array_equal(actual, reference, err_msg=f"B12 {name} entry")
    annual = plant[:, -1] > 0
    np.testing.assert_array_equal(annual, np.arange(len(annual)) % 365 == 0)
    entering = e.State(entry.mc, np.where(annual[:, None], reset, entry.roots), entry.h)
    result = e.verify_rollout(
        water_output(pred),
        entering,
        water_output(first),
        e.State(initial.mc, initial.roots, initial.h),
        e.State(teacher.mc, teacher.roots, teacher.h),
        annual,
        reset,
        condition == "day",
        condition == "day",
    )
    for name in ("ledger", "raw_mc", "raw_ledger", "residual", "imbalance", "ground"):
        np.testing.assert_allclose(getattr(pred, name)[0], getattr(first, name), atol=BUDGET_ATOL, rtol=0)
    np.testing.assert_allclose(pred.water.z, np.arcsinh((pred.water.mc - 0.057) / 0.014), atol=1e-10, rtol=0)
    require(np.isfinite(pred.water.gate).all(), "B12 finite layer gate")
    raw = packet(target, pred, entry)
    result["budget"] = check_budget(raw, rain, 0.4 * plant[:, 0] * plant[:, 1], scale, closed)
    return raw, result


def source_files():
    from . import bridge_budget_fit as fit

    return tuple(
        dict.fromkeys(
            (*e.source_files(), *balance.SOURCES, *fit.SOURCES, "bridge_budget_projection", "bridge_budget_eval")
        )
    )


def sealed(folder):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(
        r["protocol"] == b.PROTOCOL == sha(b.PLAN) and r["source"] == scripts(source_files()), "B12 evaluation source"
    )
    require(
        r["mode"] in MODES
        and r["seed"] in SEEDS
        and tuple(r["arms"]) == b.ARMS
        and tuple(r["conditions"]) == CONDITIONS
        and len(r["sites"]) == (1 if r["pilot"] else 58)
        and r["sites"] == list(r["receipts"]),
        "B12 evaluation identity",
    )
    require(
        seal
        == dict(
            run=seal["run"],
            sites=len(r["sites"]),
            attempts=len(r["sites"]) * 2 * len(b.ARMS),
            successes=r["successes"],
            failures=r["failures"],
        )
        and r["successes"] + r["failures"] == seal["attempts"],
        "B12 attempt denominator",
    )
    return r, seal["run"]


def site_run(p, norm, scale, payload, values, rain, folder, closed, encoder, free, day, one):
    code, encode_time = encoder(p, norm, payload["weather"])
    first_code = jax.tree.map(lambda v: v[0], code)
    attempts = {k: {} for k in CONDITIONS}
    for i, arm in enumerate(b.ARMS):
        plant = payload["plant"][i]
        initial, target, _, teacher = inputs_for(payload, balance.fields_of(values[i]), i)
        try:
            first_result, single = one(p, scale, first_code, plant[0], initial, payload["reset"], rain[0], closed)
            first = jax.device_get(first_result[1])
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            for condition in CONDITIONS:
                attempts[condition][arm] = dict(status="failed", reason=repr(exc))
            print("failed first", folder.name, arm, repr(exc), flush=True)
            continue
        for condition in CONDITIONS:
            cpu, wall = process_time(), perf_counter()
            try:
                model, entrance = (free, initial) if condition == "free" else (day, teacher)
                result, timing = model(p, scale, code, plant, entrance, payload["reset"], rain, closed)
                pred, entry = jax.device_get(result)
                del result
                raw, checks = verify_prediction(
                    pred,
                    entry,
                    first,
                    initial,
                    teacher,
                    target,
                    plant,
                    payload["reset"],
                    rain,
                    scale,
                    condition,
                    closed,
                )
                receipt = e.save_payload(folder / (condition + "-" + arm + ".npz"), raw)
                attempts[condition][arm] = dict(
                    status="ok",
                    raw=receipt,
                    checks=checks,
                    execution=timing,
                    single=single,
                    cpu_s=process_time() - cpu,
                    wall_s=perf_counter() - wall,
                )
                del pred, entry, raw
            except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
                attempts[condition][arm] = dict(
                    status="failed", reason=repr(exc), cpu_s=process_time() - cpu, wall_s=perf_counter() - wall
                )
                print("failed", folder.name, condition, arm, repr(exc), flush=True)
    return dict(conditions=attempts, encode=encode_time)


def run(args):
    from . import bridge_budget_fit as fit

    start, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B12 runtime")
    require(args.output.resolve().is_relative_to((args.root / b.BASE).resolve()), "B12 output")
    physical, digest = archive.sealed(args.archive)
    maps = archive.arrays(args.archive, physical)
    for value in maps.values():
        archive.close_mapping(value)
    water, water_digest, water_arrays = balance.readback(args.water)
    try:
        require(
            water_digest == b.WATER
            and water["b8"]["run"] == digest
            and all(water[k] == physical[k] for k in ("sites", "arms", "runtime"))
            and physical["runtime"] == ident,
            "B12 teacher provenance",
        )
        path = args.root / b.BASE / "fit" / args.mode / str(args.seed)
        meta, fit_digest = fit.verified(args.root, args.mode, args.seed)
        require(
            meta["archive"] == digest and meta["water"] == water_digest and meta["runtime"] == ident,
            "B12 checkpoint provenance",
        )
        p, scale, norm = jax.device_put((fit.restore(path, meta), fit.scale_of(meta), b.day.normalization(physical)))
        sites = [e.PILOT_SITE] if args.pilot else physical["sites"]
        builds = {}
        record = dict(
            **ids,
            runtime=ident,
            environment=ENV,
            source=scripts(source_files()),
            protocol=b.PROTOCOL,
            mode=args.mode,
            seed=args.seed,
            pilot=args.pilot,
            archive=digest,
            water=water_digest,
            checkpoint=dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
            scale=meta["scale"],
            sites=sites,
            arms=list(b.ARMS),
            conditions=list(CONDITIONS),
            builds=builds,
            successes=0,
            failures=0,
            receipts={},
        )
        stamps = {
            file: file.stat().st_mtime_ns for folder in (args.archive, args.water) for file in folder.glob("*.npy")
        }
        encoder = e.Kernel(b.net.encode, "weather", builds)
        free = e.Kernel(rollout_free, "free", builds)
        day = e.Kernel(rollout_day, "day", builds)
        one = e.Kernel(b.decode, "single", builds)
        args.output.mkdir(parents=True, exist_ok=False)
        for site in sites:
            cpu, t = process_time(), perf_counter()
            index = physical["sites"].index(site)
            folder = args.output / site
            folder.mkdir()
            ref = physical["receipts"][site]
            try:
                payload = e.read_site(args.archive, physical, index)
                rain, values, width, _ = checked_source(payload, physical, water, site, index, water_arrays)
                np.testing.assert_array_equal(width, np.asarray(scale.thickness))
                result = site_run(
                    p, norm, scale, payload, values, rain, folder, b.MODES[args.mode][0], encoder, free, day, one
                )
                del payload
            except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
                result = dict(
                    conditions={k: {a: dict(status="failed", reason=repr(exc)) for a in b.ARMS} for k in CONDITIONS}
                )
                print("failed site", site, repr(exc), flush=True)
            ticket = dict(
                site=site,
                case=ref["case"],
                teacher=ref["report"],
                reference=ref["reference"],
                **result,
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - t,
            )
            for condition in CONDITIONS:
                require(tuple(ticket["conditions"][condition]) == b.ARMS, "B12 arm denominator")
                for a in ticket["conditions"][condition].values():
                    record["successes" if a["status"] == "ok" else "failures"] += 1
            write(folder / "site.json", ticket)
            record["receipts"][site] = sha(folder / "site.json")
            memory = proc.memory_info()
            record.update(
                cpu_s=process_time() - start,
                wall_s=perf_counter() - wall,
                peak_mib=memory.peak_wset / 2**20,
                peak_private_mib=memory.peak_pagefile / 2**20,
            )
            require(proc.cpu_affinity() == [args.cpu], "B12 CPU affinity")
            write(args.output / "run.json", record)
            print(
                args.mode,
                args.seed,
                len(record["receipts"]),
                site,
                record["successes"],
                record["failures"],
                round(record["cpu_s"], 2),
                flush=True,
            )
        require(
            scripts(source_files()) == record["source"]
            and sha(path / "run.json") == fit_digest
            and sha(args.archive / "run.json") == digest
            and sha(args.water / "run.json") == water_digest
            and all(p.stat().st_mtime_ns == v for p, v in stamps.items()),
            "B12 input changed",
        )
        write(
            args.output / "complete.json",
            dict(
                run=sha(args.output / "run.json"),
                sites=len(sites),
                attempts=len(sites) * 2 * len(b.ARMS),
                successes=record["successes"],
                failures=record["failures"],
            ),
        )
        print("complete", sealed(args.output)[1], record["cpu_s"], record["peak_private_mib"], flush=True)
    finally:
        for value in water_arrays.values():
            archive.close_mapping(value)


if __name__ == "__main__":
    run(cli)
