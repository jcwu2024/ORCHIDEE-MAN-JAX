"""Two-year, cold-start, unmodified physical control for the three historical training cases.

This process writes evidence only. The autonomous forecast never reads its
packets, daily values, fluxes or first-day result as model inputs.
"""

import argparse
import json
import os
import pickle
import traceback
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from .delivery_capture import SLOW, prepare, sha, transition, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITES = ("021.0-111.0", "189.0-093.0", "313.0-079.0")
BASE = Path("outputs/research/monthly_coarse_graining")
BUNDLE = BASE / "compact_20261219/panel/bundles"
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
NAMES = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME", "ARJV")
NATIVE = ("RESTART_FILEIN", "SECHIBA_restart_in", "STOMATE_RESTART_FILEIN")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


def inputs(root, site, ident):
    """Bind the actual paper getin_p values and compare with the old deck, never its state."""
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
    from jax_orchidee.driver.run_def_materialization import materialize_case_run_def_values, read_run_def_values

    verify(site in SITES, "training site outside cold diagnostic")
    ref = resolve_paper_landpoint_reference(root, site)
    verify(ref.layout == "raw_server_copy", "paper layout")
    bundle = root / BUNDLE / site
    m = json.loads((bundle / "manifest.json").read_bytes())
    verify(m["site_code"] == m["start"]["site"] == site and m["mode"] == "control", "site identity")
    verify(m["physics"] == PHYSICS and m["package"] == ident["source_sha256"], "delivery identity")
    verify(sha((root / "configs/orchidee_man_250919.yaml").read_bytes()) == m["config"], "configuration")
    verify(sha(ref.run_def.read_bytes()) == m["history"]["original_deck_sha256"], "original station")
    deck = (bundle / "used_run.def").read_bytes()
    verify(sha(deck) == m["deck"], "materialized deck")
    current = materialize_case_run_def_values(
        base_used_run_def=ref.used_run_def, case_run_def=ref.run_def, base_is_fortran_used_truth=True
    )
    values = read_run_def_values(bundle / "used_run.def")
    diff = sorted(k for k in current.keys() | values.keys() if current.get(k) != values.get(k))
    # Imposed vegetation bypasses the historical platform-specific vegetation map path.
    verify(diff in ([], ["VEGETATION_FILE"]) and current["IMPOSE_VEG"] == "y", ("different decks", diff))
    verify(all(current[k] == "NONE" for k in NATIVE) and float(current["TIME_SKIP"]) == 0, "expected cold start")
    original = read_run_def_values(ref.run_def)
    actual = [float(current[k + "__00014"]) for k in NAMES]
    np.testing.assert_allclose(actual, [float(original[k + "__00014"]) for k in NAMES], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(m["start"]["parameter_readback"], actual[:4])
    proof = dict(
        original=str(ref.run_def),
        original_sha=m["history"]["original_deck_sha256"],
        used=str(ref.used_run_def),
        used_sha=sha(ref.used_run_def.read_bytes()),
        compared_keys=len(current),
        different_keys=diff,
        deck=m["deck"],
        config=m["config"],
        restart={k: current[k] for k in NATIVE},
        site=site,
        parameter_readback=actual[:4],
        arjv=actual[4],
    )
    return proof, deck


def packet(path, state):
    raw = pickle.dumps(state, protocol=5)
    with path.open("xb") as f:
        f.write(raw)
    verify(sha(path.read_bytes()) == sha(raw), "packet round trip")
    return sha(raw)


def first_day(config, context, folder):
    from jax_orchidee.driver import orchestration as d

    first = d.paper_1961_driver_cold_start_day_scaffold(config, year=1961, prepared_context=context)
    verify(first.ready_for_first_day_end_state and first.completed_steps == 48, "cold day")
    entry = first.first_step_coverage.initialized_payloads
    cold = entry["stomate_cold_start_entry_state"]
    first_step = entry["cold_start_first_step_previous_state"]
    verify(int(first_step.source_clock_runtime.last_applied_istp) == 1 and int(first_step.tstep) == 0, "first clock")
    np.testing.assert_array_equal(cold.biomass, 0)
    np.testing.assert_array_equal(cold.pft_present, False)
    pp = entry["diffuco_first_step_precall"].payload
    trace = dict(
        mode=first.initial_state_mode,
        initial_carbon=float(np.sum(cold.biomass)),
        pre_main_lai=float(pp["lai"][0, 13]),
        pre_main_veget=float(pp["veget"][0, 13]),
        first_half_hour_sha=packet(folder / "step1.pkl", first_step),
        initial_mc=np.asarray(entry["hydrol_cold_start_state"].mc)[0, :, 3].tolist(),
        first_istp=int(first_step.source_clock_runtime.last_applied_istp),
    )
    result = SimpleNamespace(
        day_end_state=first.first_day_end_state,
        prepared_context=first.prepared_context,
        daily_modelout=d._driver_modelout_from_outputs(
            first.stomate_outputs, day_index=1, start_tstep=0, steps_per_stomate=48
        ),
    )
    return result, trace


def simulate(args, proof, deck, folder, previous, year):
    import jax

    from jax_orchidee.driver import orchestration as d

    from .hybrid_run import FIELDS, audit, daily, later, schedule, source_year
    from .native_return import effective

    t0, c0 = perf_counter(), process_time()
    folder.mkdir()
    config, context, checks = prepare(args.root, folder, dict(proof, year=year), deck, 1.0)
    params, arjv = proof["parameter_readback"], proof["arjv"]
    clock = (year - 1961) * 17520
    info = dict(year=year, initial_clock=clock, before=effective(context, params, arjv), **checks)
    if year == 1961:
        verify(previous is None, "no predecessor permitted")
        result, info["cold"] = first_day(config, context, folder)
        initial = info["cold"]["initial_carbon"]
    else:
        verify(year == 1962 and int(previous.source_clock_runtime.last_applied_istp) == clock, "year handoff")
        initial = float(np.asarray(previous.fields_by_component[SLOW]["biomass"])[0, 13].sum())
        result = transition(config, context, previous, year, 1)
        verify(result.ready_for_day_end_state, "native restart")
    context, state = result.prepared_context, result.day_end_state
    jax.block_until_ready(state.fields_by_component)
    verify(int(state.source_clock_runtime.last_applied_istp) == clock + 48 and int(state.tstep) == 47, "day-one clock")
    row = np.asarray(daily(result))
    info.update(
        first_sha=packet(folder / "day1.pkl", state),
        after=effective(context, params, arjv),
        **source_year(args.root, context, year, clock),
    )
    info.update(first=dict(zip(FIELDS, row.tolist(), strict=True)), initial=initial, day1_wall_s=perf_counter() - t0)
    info.update(first_audit=audit(row[None], initial))
    write(folder / "first.json", info)
    print("native first", year, info["first"], info["day1_wall_s"], flush=True)
    # Exactly the established native_return control path with all four scales 1,
    # no learned component, no teacher and the complete native state.
    parts = schedule([365], 28)[0]
    state, extra = later(config, context, state, year, parts, None, None, info)
    days = np.vstack((row, extra))
    verify(days.shape == (365, len(FIELDS)) and int(state.tstep) == 17519, "days")
    verify(not d.driver_year_handoff_state_gaps(state), "handoff")
    end = int(state.source_clock_runtime.last_applied_istp)
    verify(end == clock + 17520, "annual clock")
    info.update(audit(days, initial))
    path = folder / "days.npy"
    np.save(path, days, allow_pickle=False)
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), days)
    info.update(
        last_clock=end,
        fields=list(FIELDS),
        daily=sha(path.read_bytes()),
        final=packet(folder / "final.pkl", state),
        wall_s=perf_counter() - t0,
        cpu_s=process_time() - c0,
    )
    write(folder / "year.json", info)
    print("native end", year, info["endpoint"], info["closure"], info["wall_s"], flush=True)
    return state, sha((folder / "year.json").read_bytes())


def run(args):
    t0, c0 = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        proc, ident = runtime(args)
        from .hybrid_run import SOURCES

        proof, deck = inputs(args.root, args.site, ident)
        record = identity(args)
        verify(record["physics"] == PHYSICS, "changed physics tree")
        record.update(
            runtime=ident,
            inputs=proof,
            years={},
            source=scripts((*SOURCES, "native_return", "bridge_cold_native")),
            xla_flags=os.getenv("XLA_FLAGS"),
        )
        write(args.output / "inputs.json", record)
        state = None
        for year in (1961, 1962):
            state, record["years"][str(year)] = simulate(args, proof, deck, args.output / str(year), state, year)
        record.update(
            wall_s=perf_counter() - t0, cpu_s=process_time() - c0, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
    except Exception:
        write(args.output / "failure.json", dict(trace=traceback.format_exc(), wall_s=perf_counter() - t0))
        raise


if __name__ == "__main__":
    run(options())
