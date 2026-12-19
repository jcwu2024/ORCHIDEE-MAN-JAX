"""Replay archived daily-hybrid estimates in the complete CPU physical driver."""

import argparse
import json
import os
import pickle
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .compact_audit import npz, read_json, sha
from .delivery_capture import digest_state, prepare, row_for, transition, verify
from .fast_deck import patch_deck
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_run import FIELDS, SOURCES, audit, later, read_start, schedule, source_year
from .memory_inputs import runtime

PARAMS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
OBS = FIELDS[:6]
CASES = {"359": "mixed_lo-noise0", "109": "mixed_hi-noise0"}
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"


def sources(root, station, control=False):
    source = root / "outputs/research/monthly_coarse_graining"
    roll = source / "roll_20261219"
    bundle = roll / "bundles" / (station + "-control")
    manifest = read_json(bundle / "manifest.json")
    compact = source / "compact_20261219"
    inverse = compact / "daily/inverse/joint/Y3-s17-v2" / station
    fit = read_json(inverse / "run.json")
    base = np.array(manifest["start"]["parameter_readback"])
    fitted = fit["results"][CASES[station]]
    origin = fit["origin"]["bundle"]
    for key in ("start", "physics", "package", "deck", "config"):
        verify(origin[key] == manifest[key], ("origin", key))
    verify(
        manifest["physics"] == PHYSICS
        and manifest["mode"] == "control"
        and fit["complete"]
        and fit["solver"] == "daily"
        and fit["days"] == 1095
        and fit["check_days"] == 2190
        and tuple(fit["parameter_names"]) == PARAMS
        and tuple(fit["obs"]) == OBS
        and fitted["noise"] == 0,
        "inverse contract",
    )
    np.testing.assert_array_equal(base, fit["baseline"])
    np.testing.assert_array_equal(base * fitted["diagnostics"]["q"], fitted["physical_parameters"])
    deck = (bundle / "used_run.def").read_bytes()
    verify(sha(bundle / "used_run.def") == manifest["deck"], "original deck")
    params = base if control else np.array(fitted["physical_parameters"])
    candidate = deck if control else patch_deck(deck, dict(zip(PARAMS, params, strict=True)))
    label = compact / "daily/long" / station
    clean = read_json(label / "run.json", fitted["reference"]["report"])
    verify(clean["origin"] == fit["origin"], "target origin")
    verify(clean["arms"]["base"]["parameters"] == base.tolist(), "base label")
    verify(clean["arms"][fitted["arm"]]["sha"] == fitted["reference"]["daily"], "clean reference")
    archived = npz(inverse / (CASES[station] + ".npz"), fitted["archive"])
    clock = manifest["start"]["initial_clock"] + 48 * np.arange(1, 2191)
    np.testing.assert_array_equal(archived["clock"], clock)
    verify(archived["obs"].shape == (2190, 6), "compact return shape")
    return source, bundle, manifest, fit, fitted, candidate, params


def effective(context, expected, arjv):
    """Use both compiled consumer payloads, including independent DIFFUCO ARJV."""
    from jax_orchidee.driver import orchestration as d

    p = d._compiled_stomate_parameter_values(context)
    x = d._compiled_diffuco_parameter_values(context)
    actual = [
        float(p.vcmax25[13]),
        float(p.maint_resp_slope[13, 0]),
        float(p.alloc_min[13]),
        float(p.residence_time[13]),
    ]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(float(x.trans_co2["arjv"]), arjv)
    np.testing.assert_array_equal(float(context.run_def_values["ARJV__00014"]), arjv)
    return dict(zip(PARAMS, actual, strict=True), ARJV=arjv)


def compare_daily(reference, candidate, year, clock):
    verify(reference.shape == candidate.shape and reference.shape[1] in (6, 10), "comparison shape")
    delta = candidate - reference
    verify(np.isfinite(delta).all(), "nonfinite comparison")
    fields = FIELDS[: reference.shape[1]]

    def position(i):
        return dict(day=int(i) + 1, year=int(year + i // 365), doy=int(i % 365) + 1, clock=int(clock + 48 * (i + 1)))

    def first(mask):
        idx = np.argwhere(mask)
        if not len(idx):
            return None
        i, j = map(int, idx[0])
        return dict(
            **position(i),
            field=fields[j],
            reference=float(reference[i, j]),
            candidate=float(candidate[i, j]),
            delta=float(delta[i, j]),
        )

    mismatch = np.flatnonzero((reference[:, 0] == 0) != (candidate[:, 0] == 0))
    return dict(
        days=len(reference),
        atol=1e-8,
        pass_gate=bool(np.all(abs(delta) <= 1e-8) and not len(mismatch)),
        first_difference=first(delta != 0),
        first_above_atol=first(abs(delta) > 1e-8),
        zero_gpp_mismatch=[position(i) for i in mismatch],
        fields={
            field: dict(
                max_abs=float(np.max(abs(delta[:, j]))),
                rmse=float(np.sqrt(np.mean(delta[:, j] ** 2))),
                mean_delta=float(np.mean(delta[:, j])),
                above_atol=int((abs(delta[:, j]) > 1e-8).sum()),
                max_at=position(np.argmax(abs(delta[:, j]))),
            )
            for j, field in enumerate(fields)
        },
    )


def reference_year(source, station, year):
    roll = source / "roll_20261219"
    for directory in sorted(roll.glob(f"B28-{station}-control*")):
        path = directory / str(year)
        if (path / "year.json").is_file():
            run = read_json(directory / "run.json")
            receipt = read_json(path / "year.json", run["years"][str(year)])
            verify(receipt["year"] == year, "baseline year")
            if receipt["days"] != 365:
                continue
            ledger = path / "days.jsonl"
            verify(sha(ledger) == receipt["daily_sha256"], "baseline ledger")
            rows = [json.loads(line) for line in ledger.read_text(encoding="utf8").splitlines()]
            np.testing.assert_array_equal([r["clock"] for r in rows], receipt["initial_clock"] + 48 * np.arange(1, 366))
            return receipt, np.array([[r[k] for k in FIELDS] for r in rows]), path
    raise ValueError(("no complete native control", station, year))


def simulate(args, source, manifest, params, deck, state, year, clock, predecessor, days, arjv):
    import jax

    from jax_orchidee.driver import orchestration as d

    started, cpu = perf_counter(), process_time()
    folder = args.output / str(year)
    folder.mkdir(exist_ok=False)
    verify(not d.driver_year_handoff_state_gaps(state), "incoming handoff")
    base_receipt, baseline, baseline_path = reference_year(source, args.site, year)
    verify(base_receipt["initial_clock"] == clock and base_receipt["arjv"] == arjv, "baseline alignment")
    receipt = dict(manifest["start"], year=year, parameter_readback=params.tolist())
    cfg, ctx, checks = prepare(args.root, folder, receipt, deck, 1.0)
    info = dict(
        year=year,
        days=days,
        initial_clock=clock,
        previous_sha256=predecessor,
        start_state=digest_state(state),
        **checks,
        before_first_day=effective(ctx, params, arjv),
        reference_path=str(baseline_path),
        reference_year_sha256=sha(baseline_path / "year.json"),
    )
    verify(info["deck_sha256"] == sha(folder / "used_run.def"), "candidate deck on disk")
    if year == manifest["start"]["year"]:
        verify(info["start_state"] == base_receipt["start_state"], "identical initial state")
    # Ordinary native first day; the returned context contains the year's rebased forcing and static inputs.
    result = transition(cfg, ctx, state, year, 1)
    verify(result.ready_for_day_end_state, "first day")
    jax.block_until_ready(result.day_end_state.fields_by_component)
    row = row_for(1, result, state)
    verify(row["clock"] == clock + 48, "first source clock")
    state, ctx = result.day_end_state, result.prepared_context
    info.update(
        first_state=row["state_sha256"],
        previous_carbon=row["previous_carbon"],
        first_day=row,
        after_first_day=effective(ctx, params, arjv),
    )
    info.update(source_year(args.root, ctx, year, clock))
    for name in ("forcing_sha256", "co2", "first_forcing"):
        verify(info[name] == base_receipt[name], ("same forcing", name))
    write(folder / "first_day.json", info)
    print("first day", year, row["GPP"], info["after_first_day"], flush=True)
    rows = [[row[k] for k in FIELDS]]
    if args.control:
        for day in range(2, days + 1):
            result = transition(cfg, ctx, state, year, day)
            verify(result.ready_for_day_end_state, "control day")
            jax.block_until_ready(result.day_end_state.fields_by_component)
            row = row_for(day, result, state)
            verify(row["clock"] == clock + 48 * day, "control clock")
            rows.append([row[k] for k in FIELDS])
            state = result.day_end_state
    else:
        parts = schedule([days], args.block)[0]
        # The existing full driver block obtains both compiled parameter payloads from ctx
        # (retained_joint.block) and uses an identity multiplier with no learned weights.
        info["later_parameters"] = effective(ctx, params, arjv)
        state, extra = later(cfg, ctx, state, year, parts, None, None, info)
        rows.extend(extra)
    verify(len(rows) == days and int(state.tstep) == 48 * days - 1, "local endpoint")
    last = int(state.source_clock_runtime.last_applied_istp)
    verify(last == clock + 48 * days and not d.driver_year_handoff_state_gaps(state), "global endpoint")
    rows = np.array(rows)
    info.update(audit(rows, info["previous_carbon"]))
    ledger = folder / "days.jsonl"
    with ledger.open("x", encoding="utf8") as log:
        for i, values in enumerate(rows, 1):
            print(
                json.dumps(
                    dict(day=i, clock=clock + 48 * i, **dict(zip(FIELDS, map(float, values), strict=True))),
                    allow_nan=False,
                ),
                file=log,
            )
    blob = pickle.dumps(state, protocol=5)
    (folder / "final.pkl").write_bytes(blob)
    info.update(
        last_clock=last,
        last_state=digest_state(state),
        restart_sha256=sha(folder / "final.pkl"),
        daily_sha256=sha(ledger),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - started,
    )
    if args.control:
        info["control"] = compare_daily(baseline[:days], rows, year, clock)
    write(folder / "year.json", info)
    print("year done", year, info["sums"], info["closure"], info["cpu_s"], flush=True)
    return state, info


def run(args):
    t, c = perf_counter(), process_time()
    source, bundle, manifest, fit, fitted, deck, params = sources(args.root, args.site, args.control)
    year = manifest["start"]["year"]
    receipt, _, baseline_path = reference_year(source, args.site, year)
    # Match the archived native compiler flags before importing JAX, also avoiding cache-key changes.
    launcher_flags = os.getenv("XLA_FLAGS")
    native_flags = read_json(baseline_path.parent / "run.json")["environment"]["XLA_FLAGS"]
    if native_flags is None:
        os.environ.pop("XLA_FLAGS", None)
    else:
        os.environ["XLA_FLAGS"] = native_flags
    proc, ident = runtime(args)
    info = identity(args)
    verify(info["physics"] == manifest["physics"] and ident["source_sha256"] == manifest["package"], "runtime")
    config = args.root / "configs/orchidee_man_250919.yaml"
    verify(sha(config) == manifest["config"], "configuration")
    arjv = receipt["arjv"]
    contract = dict(bundle=sha(bundle / "manifest.json"), physics=PHYSICS, params=params.tolist(), arjv=arjv)
    state, year, clock, predecessor = read_start(bundle, manifest, None, contract)
    args.output.mkdir(parents=True, exist_ok=False)
    info.update(
        contract=contract,
        manifest=manifest,
        case=CASES[args.site],
        control=args.control,
        runtime=ident,
        launcher_xla_flags=launcher_flags,
        environment={
            k: os.getenv(k)
            for k in ("PJRT_NPROC", "XLA_FLAGS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        scripts=scripts((*SOURCES, "native_return", "fast_deck")),
        years={},
        inverse=sha(source / "compact_20261219/daily/inverse/joint/Y3-s17-v2" / args.site / "run.json"),
        inverse_archive=fitted["archive"],
        multipliers=fitted["diagnostics"]["q"],
        block=0 if args.control else args.block,
    )
    report = args.output / "run.json"
    write(report, info)
    for days in [args.control_days] if args.control else [365] * 6:
        state, row = simulate(args, source, manifest, params, deck, state, year, clock, predecessor, days, arjv)
        info["years"][str(year)] = sha(args.output / str(year) / "year.json")
        clock, predecessor = row["last_clock"], row["restart_sha256"]
        info.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
        write(report, info)
        if args.control:
            verify(row["control"]["pass_gate"], "unchanged control")
        year += 1
    info["complete"] = True
    write(report, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--site", choices=CASES, required=True)
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--block", type=int, default=28)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--control-days", type=int, default=7)
    run(parser.parse_args())
