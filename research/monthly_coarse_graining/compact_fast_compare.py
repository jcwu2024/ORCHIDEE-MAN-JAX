"""Compare the independent fast physical column to frozen and live source runs."""

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

MODES = ("control", "heat", "fast")
ATOL = 1.0e-8
RTOL = 1.0e-10
SCALE = np.array([1.0, 0.2, 0.1, 0.05, 0.1, 0.1])


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_runtime(proc):
    import jax

    import jax_orchidee

    from . import compact_package as package

    folder = Path(__file__).resolve().parent
    source = {
        k: sha(folder / (k + ".py"))
        for k in package.SOURCES
        + (
            "compact_run",
            "compact_fast",
            "compact_fast_compare",
            "compact_heat_scan",
            "compact_water_scan",
        )
    }
    return dict(
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip(),
        backend=jax.default_backend(),
        jax=jax.__version__,
        numpy=np.__version__,
        x64=jax.config.x64_enabled,
        affinity=proc.cpu_affinity(),
        environment={
            k: os.getenv(k)
            for k in (
                "JAX_ENABLE_X64",
                "JAX_PLATFORMS",
                "XLA_FLAGS",
                "PJRT_NPROC",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        source=source,
    )


def load_case(base, code, nday, current_source):
    import jax

    from . import compact_package as package
    from .compact_run import interval

    case = base / "cases" / code
    case_record = json.loads((case / "case.json").read_text())
    (site, initial, params, days, _, _), origin, met = package.load(
        case, case_record["runtime"], case_record["physics"], learned=False
    )
    frozen = base / "span" / code
    receipt = json.loads((frozen / "run.json").read_text())
    if origin != receipt["origin"] or receipt["offset"] != 0 or receipt["physics"] != case_record["physics"]:
        raise ValueError("frozen source has different case, forcing or restart")
    if receipt["source"] != {k: current_source[k] for k in receipt["source"]}:
        raise ValueError("frozen source script identities differ")
    if nday is None:
        nday = receipt["days"]
    if nday > receipt["days"]:
        raise ValueError("frozen source stops before requested interval")
    daily = package.read_npz(frozen / "daily.npz", receipt["daily"])
    daily = {k: v[:nday] for k, v in daily.items()}
    final = package.read_npz(frozen / "final.npz", receipt["final"]) if nday == receipt["days"] else None
    segment = interval(days, int(initial.clock), 0, nday)
    np.testing.assert_array_equal(daily["clock"], segment.end_clock)
    meta = dict(
        origin=origin,
        frozen=dict(
            manifest=sha(frozen / "run.json"),
            daily=receipt["daily"],
            final=receipt["final"],
            days=receipt["days"],
            source=receipt["source"],
        ),
        years=[y["year"] for y in met["years"]][: (nday + 364) // 365],
    )
    return jax.device_put((site, initial, params, segment)), meta, daily, final


def fields(value):
    """Flatten named numeric packets, also allowing diagnostic nonfinite arrays."""
    result = {}

    def add(name, x):
        if isinstance(x, tuple) and hasattr(x, "_fields"):
            x = x._asdict()
        if isinstance(x, dict):
            for key, v in x.items():
                add(f"{name}.{key}" if name else key, v)
        else:
            result[name] = np.asarray(x)

    add("", value)
    return result


def first_event(mask, a, b, clocks):
    if not np.any(mask):
        return None
    index = tuple(int(v) for v in np.unravel_index(np.argmax(mask), mask.shape))
    event = dict(index=index, source=a[index].item(), candidate=b[index].item())
    if clocks is not None:
        event.update(day=index[0] + 1, clock=int(clocks[index[0]]))
    return event


def gates(data):
    """Daily source predicates visible in the shared compact diagnostic packet."""
    return {
        "zero_gpp": data["obs"][:, 0] == 0.0,
        "water_available": data["ledger.water_available"],
        "active_roots": data["ledger.active_roots"],
        "roots_positive": data["roots"] > 0,
        "allocation_water_limited": data["carbon.limit_w"] < data["carbon.limit_n"],
        "carbon_valid": data["carbon.valid"],
        "maintenance_uncut": data["carbon.maintenance_uncut"],
        "negative_half_hours": data["carbon.negative_half_hours"],
    }


def comparison(source, candidate, clocks=None):
    if set(source) != set(candidate):
        raise ValueError("result fields differ")
    result = {}
    for name, a in source.items():
        b = candidate[name]
        if a.shape != b.shape:
            raise ValueError((name, "shape", a.shape, b.shape))
        finite = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        exact = a.dtype.kind in "biu"
        failed_abs = ~finite | (a != b if exact else diff > ATOL)
        failed_scaled = ~finite | (a != b if exact else diff > ATOL + RTOL * np.abs(a))
        scale = max(1.0, float(np.abs(a).max()))
        result[name] = dict(
            finite=bool(finite.all()),
            max_abs=float(diff[finite].max()) if finite.any() else None,
            max_scaled=float(diff[finite].max() / scale) if finite.any() else None,
            absolute_misses=int(failed_abs.sum()),
            scaled_misses=int(failed_scaled.sum()),
            first_absolute=first_event(failed_abs, a, b, clocks),
            first_scaled=first_event(failed_scaled, a, b, clocks),
        )

    def earliest(key):
        events = [(name, row[key]) for name, row in result.items() if row[key] is not None]
        if events and clocks is not None:
            name, event = min(events, key=lambda row: row[1]["clock"])
            return {"field": name, **event}
        return None

    out = dict(
        fields=result,
        absolute_pass=all(not v["absolute_misses"] for v in result.values()),
        scaled_pass=all(not v["scaled_misses"] for v in result.values()),
        first_absolute=earliest("first_absolute"),
        first_scaled=earliest("first_scaled"),
    )
    if clocks is not None:
        g0, g1 = gates(source), gates(candidate)
        gate_result = {}
        for name, a in g0.items():
            mask = a != g1[name]
            gate_result[name] = dict(count=int(mask.sum()), first=first_event(mask, a, g1[name], clocks))
        changed = [(name, v["first"]) for name, v in gate_result.items() if v["count"]]
        out["gate_changes"] = gate_result
        if changed:
            name, event = min(changed, key=lambda item: item[1]["clock"])
            out["first_gate"] = {"name": name, **event}
        else:
            out["first_gate"] = None
    return out


def annual_carbon(source, candidate, years):
    ref, got = source["obs"], candidate["obs"]
    results = []
    for i, year in enumerate(years):
        a, b = (v[i * 365 : (i + 1) * 365] for v in (ref, got))
        x, y = (z.sum(0) for z in (a, b))
        x[2:4], y[2:4] = a[-1, 2:4], b[-1, 2:4]
        results.append(
            dict(
                year=year,
                reference=x.tolist(),
                candidate=y.tolist(),
                delta=(y - x).tolist(),
                daily_max_abs=np.abs(b - a).max(0).tolist(),
            )
        )
    return results


def integrator(mode):
    from . import compact_fast, compact_model

    if mode == "control":
        return compact_model.integrate

    def run(site, initial, params, days, *, remat=False):
        return compact_fast.integrate(site, initial, params, days, remat=remat, water_scan=mode == "fast")

    return run


def gate_integrator(mode):
    """Project only the observable half-hour source gates during integration."""
    import jax
    import jax.numpy as jnp

    from . import compact_fast, compact_heat_scan, compact_model, compact_water

    def run(site, initial, params, days):
        factors = compact_heat_scan.prepare_factors(site.heat)
        water_step = compact_fast._water_step if mode == "fast" else compact_water.step
        _, wilt, residual, _ = compact_water._litter(site.water, initial.fast.soil.soil.mc)

        def previous(first, after):
            return jnp.concatenate((first[None], after[:-1]))

        def step(state, day):
            if mode == "control":
                new, (daily, detail) = compact_model.advance(site, state, params, day, trace=True)
            else:
                new, (daily, detail) = compact_fast._advance(site, state, params, day, factors, water_step, trace=True)
            _, x, e, w, t, _, c, _ = detail
            evap_active = e.evapot > 1e-8
            full_litter, residual_litter = w.litter > wilt, w.litter > residual
            beta_litter_branch = jnp.where(evap_active, jnp.where(full_litter, 2, jnp.where(residual_litter, 1, 0)), 0)
            old_humrel = previous(state.fast.humrel, w.humrel)
            old_limit = previous(state.fast.soil.limit, c.limit)
            old_ae = previous(state.fast.soil.ae, c.ae)
            flags = dict(
                assimilate=x.assimilate,
                gpp_zero=x.gpp == 0,
                gpp_negative=x.gpp < 0,
                roots_active=c.soil.roots > 0,
                uptake_active=c.soil.us > 0,
                water_available=old_humrel > 1e-8,
                water_and_light=(old_humrel > 1e-8) & (day.air.swdown > 1e-8),
                beta_active=c.limit > 0,
                old_beta_active=old_limit > 1e-8,
                old_ae_active=old_ae > 1e-8,
                potential_active=evap_active,
                litter_above_wilt=full_litter,
                litter_above_residual=residual_litter,
                beta_litter_branch=beta_litter_branch,
                beta_litter_branch_after_under=jnp.where(w.under, 0, beta_litter_branch),
                under=w.under,
                feasible=w.feasible,
                transpiration_zero=e.transpir == 0,
                wet_dew=e.wet < 0,
                bare_dew=e.bare < 0,
                snow_free=e.snow == 0,
                flood_free=e.flood == 0,
                warm_surface=e.temp_sol > 273.15,
                warm_soil=jnp.all(t.ptn_pftmean[:, 0, :] > 273.15, axis=-1),
            )
            return new, (daily, flags)

        return jax.lax.scan(step, initial, days)

    return run


def compare_half_hour(source, candidate, day_clocks):
    if set(source) != set(candidate):
        raise ValueError("half-hour gate fields differ")
    result = {}
    for name, ref in source.items():
        actual = candidate[name]
        if actual.shape != ref.shape or ref.shape[:2] != (len(day_clocks), 48):
            raise ValueError((name, "half-hour gate shape"))
        mask = ref != actual
        event = first_event(mask, ref, actual, None)
        if event is not None:
            day, half = event["index"][:2]
            event.update(day=day + 1, half_hour=half + 1, clock=int(day_clocks[day] - 47 + half))
        result[name] = dict(count=int(mask.sum()), first=event)
    entries = [(name, v["first"]) for name, v in result.items() if v["count"]]
    first = None
    if entries:
        name, event = min(entries, key=lambda x: x[1]["clock"])
        first = {"field": name, **event}
    return dict(gates=result, first_gate=first, exact=not entries)


def half_hour_audit(args, info, proc):
    import jax

    from . import compact_package as package

    sites = {}
    for code in args.sites:
        data, origin, frozen_daily, frozen_final = load_case(args.base, code, args.days, info["source"])
        results = {}
        for mode in args.modes:
            exe, compiled = build(gate_integrator(mode), data)
            error, (state, (daily, flags)), timing = measured(exe, data)
            del exe
            jax.clear_caches()
            gc.collect()
            now, final = fields(daily), fields(dict(column=state))
            current = dict(
                checkify=error,
                build=compiled,
                timing=timing,
                frozen_daily=comparison(frozen_daily, now, np.asarray(daily.clock)),
                frozen_final=comparison(frozen_final, final) if frozen_final is not None else None,
            )
            if mode == "control":
                control = flags
            else:
                if "control" not in results:
                    raise ValueError("half-hour mode requires a preceding control")
                current["half_hour"] = compare_half_hour(control, flags, np.asarray(daily.clock))
            if args.forward_record is not None:
                path, previous = args.forward_record
                if previous["sites"][code]["case"] != origin or previous["sites"][code]["days"] != len(daily.clock):
                    raise ValueError("ordinary trajectory case or interval differs")
                if mode in previous["sites"][code]["modes"]:
                    ordinary = previous["sites"][code]["modes"][mode]
                    dest = path.parent / code / mode
                    ordinary_daily = package.read_npz(dest / "daily.npz", ordinary["daily_sha"])
                    ordinary_final = package.read_npz(dest / "final.npz", ordinary["final_sha"])
                    current["ordinary_daily"] = comparison(ordinary_daily, now, np.asarray(daily.clock))
                    current["ordinary_final"] = comparison(ordinary_final, final)
            results[mode] = current
            print("half-hour", code, mode, error, current.get("half_hour", {}).get("first_gate"), timing, flush=True)
        sites[code] = dict(case=origin, days=len(data[-1].end_clock), modes=results)
        info.update(sites=sites, peak_mib=proc.memory_info().peak_wset / 2**20)
        write(args.output / "run.json", info)


def measured(exe, args):
    import jax

    t, cpu = perf_counter(), process_time()
    error, value = jax.block_until_ready(exe(*args))
    result = dict(wall_s=perf_counter() - t, cpu_s=process_time() - cpu)
    return error.get(), jax.device_get(value), result


def build(fn, args):
    import jax
    from jax.experimental import checkify

    t, cpu = perf_counter(), process_time()
    executable = jax.jit(checkify.checkify(fn)).lower(*args).compile()
    memory = executable.memory_analysis()
    info = dict(
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        temp_bytes=memory.temp_size_in_bytes,
        argument_bytes=memory.argument_size_in_bytes,
        output_bytes=memory.output_size_in_bytes,
    )
    jax.clear_caches()
    gc.collect()
    return executable, info


def signature(args):
    import jax

    return jax.tree.structure(args), tuple((np.shape(x), np.asarray(x).dtype.str) for x in jax.tree.leaves(args))


def samples_summary(samples):
    return dict(
        samples=samples,
        median_wall_s=statistics.median(x["wall_s"] for x in samples),
        median_cpu_s=statistics.median(x["cpu_s"] for x in samples),
    )


def forward(args, info, proc):
    import jax

    from . import compact_package as package
    from .compact_run import audit

    cached = {}
    sites = {}
    for code in args.sites:
        data, origin, frozen_daily, frozen_final = load_case(args.base, code, args.days, info["source"])
        shape = signature(data)
        if shape not in cached:
            cached.clear()
            jax.clear_caches()
            gc.collect()
            exe = {}
            builds = {}
            for mode in args.modes:
                exe[mode], builds[mode] = build(integrator(mode), data)
                print("compiled", code, mode, builds[mode], flush=True)
            cached[shape] = exe, builds
        exe, builds = cached[shape]
        outcomes = {}
        timings = {mode: [] for mode in exe}
        for mode, program in exe.items():
            error, value, warm = measured(program, data)
            outcomes[mode] = (error, value, warm)
            print("warm", code, mode, error, warm, flush=True)
        for rep in range(args.repeats):
            order = args.modes if rep % 2 == 0 else tuple(reversed(args.modes))
            for mode in order:
                error, value, timing = measured(exe[mode], data)
                if error != outcomes[mode][0]:
                    raise ValueError("non-deterministic checkify result")
                if error is None:
                    jax.tree.map(np.testing.assert_array_equal, outcomes[mode][1], value)
                timings[mode].append(timing)
                print("paired", code, rep, mode, timing, flush=True)
        result = dict(case=origin, days=len(data[-1].end_clock), builds=builds, modes={})
        for mode, (error, (state, daily), warm) in outcomes.items():
            now, final = fields(daily), fields(dict(column=state))
            d = comparison(frozen_daily, now, np.asarray(daily.clock))
            f = comparison(frozen_final, final) if frozen_final is not None else None
            raw = dict(
                checkify=error,
                warm=warm,
                **samples_summary(timings[mode]),
                daily_frozen=d,
                final_frozen=f,
                annual_carbon=annual_carbon(frozen_daily, now, origin["years"]),
            )
            if "control" in outcomes:
                c_state, c_daily = outcomes["control"][1]
                raw.update(
                    daily_live=comparison(fields(c_daily), now, np.asarray(daily.clock)),
                    final_live=comparison(fields(dict(column=c_state)), final),
                )
            if error is None:
                try:
                    raw["audit"] = audit(now, jax.device_get(data[1]), state, 0, origin["years"][0])
                except (AssertionError, ValueError) as exc:
                    raw["audit_error"] = str(exc)
                dest = args.output / code / mode
                dest.mkdir(exist_ok=False, parents=True)
                raw.update(
                    daily_sha=package.save_npz(dest / "daily.npz", now),
                    final_sha=package.save_npz(dest / "final.npz", final),
                )
            result["modes"][mode] = raw
            print("comparison", code, mode, "first abs", d["first_absolute"], "gate", d["first_gate"], flush=True)
        sites[code] = result
        info.update(sites=sites, peak_mib=proc.memory_info().peak_wset / 2**20)
        write(args.output / "run.json", info)


def projection(run, q, site, initial, params, days, *, remat=False):
    import jax.numpy as jnp

    _, daily = run(site, initial, q * params, days, remat=remat)
    yearly = daily.obs.reshape((-1, 365, 6))
    annual = yearly.mean(1).at[:, 2:4].set(yearly[:, -1, 2:4])
    aggregate = daily.obs.mean(0).at[2:4].set(daily.obs[-1, 2:4])
    return jnp.asarray(SCALE) @ aggregate, annual


def derivative(mode, kind):
    import jax
    import jax.numpy as jnp

    run = integrator(mode)

    if kind == "reverse":

        def target(q, *values):
            return projection(run, q, *values, remat=True)

        return jax.value_and_grad(target, has_aux=True)

    def forward_jvp(q, *values):
        def one(direction):
            return jax.jvp(lambda p: projection(run, p, *values), (q,), (direction,))

        return jax.vmap(one, out_axes=(None, 0))(jnp.eye(4, dtype=q.dtype))

    return forward_jvp


def gradient(args, info, proc):
    import jax
    import jax.numpy as jnp

    cache = {}
    sites = {}
    for code in args.sites:
        data, origin, _, _ = load_case(args.base, code, args.days, info["source"])
        values = (jnp.ones(4, dtype=jnp.float64), *data)
        shape = signature(values)
        if shape not in cache:
            cache.clear()
            jax.clear_caches()
            gc.collect()
            exe = {}
            builds = {}
            for mode in args.modes:
                exe[mode], builds[mode] = build(derivative(mode, args.method), values)
                print("compiled", code, mode, builds[mode], flush=True)
            cache[shape] = exe, builds
        exe, builds = cache[shape]
        outcomes = {}
        timings = {mode: [] for mode in exe}
        for mode, program in exe.items():
            error, value, warm = measured(program, values)
            outcomes[mode] = (error, value, warm)
            print("warm", code, mode, error, warm, flush=True)
        for rep in range(args.repeats):
            order = args.modes if rep % 2 == 0 else tuple(reversed(args.modes))
            for mode in order:
                error, value, timing = measured(exe[mode], values)
                if error != outcomes[mode][0]:
                    raise ValueError("non-deterministic checkify result")
                if error is None:
                    jax.tree.map(np.testing.assert_array_equal, outcomes[mode][1], value)
                timings[mode].append(timing)
                print("paired", code, rep, mode, timing, flush=True)
        result = dict(case=origin, days=len(data[-1].end_clock), builds=builds, modes={})
        for mode, (error, ((loss, annual), tangent), warm) in outcomes.items():
            d = fields(dict(loss=loss, annual=annual, tangent=tuple_dict(tangent)))
            mode_info = dict(
                checkify=error,
                warm=warm,
                **samples_summary(timings[mode]),
                values={name: a.tolist() for name, a in d.items()},
            )
            if "control" in outcomes:
                (c_loss, c_annual), c_tangent = outcomes["control"][1]
                ref = fields(dict(loss=c_loss, annual=c_annual, tangent=tuple_dict(c_tangent)))
                mode_info["control"] = comparison(ref, d)
            if args.method == "reverse" and args.jvp_record is not None:
                previous = args.jvp_record["sites"][code]
                if previous["case"] != origin or previous["days"] != len(data[-1].end_clock):
                    raise ValueError("JVP record case or interval differs")
                baseline = previous["modes"][mode]["values"]
                ref = {
                    "gradient": np.asarray(baseline["tangent.scalar"]),
                    "loss": np.asarray(baseline["loss"]),
                    "annual": np.asarray(baseline["annual"]),
                }
                now = {"gradient": np.asarray(tangent), "loss": np.asarray(loss), "annual": np.asarray(annual)}
                mode_info["jvp_reverse"] = comparison(ref, now)
                mode_info["jvp_reverse"]["projection_gradient_pass"] = bool(
                    np.allclose(ref["gradient"], now["gradient"], atol=1e-9, rtol=1e-8)
                )
            result["modes"][mode] = mode_info
            print("gradient", code, mode, mode_info["values"], flush=True)
        sites[code] = result
        info.update(sites=sites, peak_mib=proc.memory_info().peak_wset / 2**20)
        write(args.output / "run.json", info)


def tuple_dict(tangent):
    return dict(scalar=tangent[0], annual=tangent[1]) if isinstance(tangent, tuple) else dict(scalar=tangent)


def write(path, data):
    """Results are written only under the newly created experiment directory."""

    def finite(x):
        if isinstance(x, dict):
            return {k: finite(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [finite(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x

    path.write_text(json.dumps(finite(data), indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sites", choices=("109", "359"), nargs="+", default=("109", "359"))
    parser.add_argument("--days", type=int, help="default uses the entire frozen span")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--method", choices=("forward", "gates", "jvp", "reverse"), default="forward")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu", type=int, default=22)
    parser.add_argument("--jvp-record", type=Path)
    parser.add_argument("--forward-record", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.sites)) != len(args.sites) or len(set(args.modes)) != len(args.modes):
        parser.error("positive repeats and unique sites/modes required")
    if args.method in ("jvp", "reverse") and (args.days is None or args.days % 365):
        parser.error("derivative comparisons require complete source years")
    reference = {}
    if args.jvp_record is not None:
        reference["jvp"] = sha(args.jvp_record)
        args.jvp_record = json.loads(args.jvp_record.read_text())
        if args.jvp_record["method"] != "jvp" or args.jvp_record["projection"] != SCALE.tolist():
            parser.error("incompatible JVP reference projection")
    if args.forward_record is not None:
        reference["forward"] = sha(args.forward_record)
        args.forward_record = (args.forward_record, json.loads(args.forward_record.read_text()))

    import psutil

    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    info = record_runtime(proc)
    if not info["x64"] or info["backend"] != "cpu":
        raise ValueError("comparison requires the x64 CPU backend")
    args.output.mkdir(exist_ok=False, parents=True)
    info.update(method=args.method, atol=ATOL, rtol=RTOL, projection=SCALE.tolist(), reference=reference)
    run = {"forward": forward, "gates": half_hour_audit, "jvp": gradient, "reverse": gradient}[args.method]
    run(args, info, proc)


if __name__ == "__main__":
    main()
