"""Time the ordinary later-day block with optional recorded module boundaries.

The replay is diagnostic conditional computation. Its boundary tapes cannot
be used for independent predictions or physical parameter sensitivities.
"""

import argparse
import json
import pickle
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .delivery_capture import digest_state, prepare, read_inputs, sha, transition, verify
from .memory_inputs import runtime
from .paired_cost import paired

MODULES = {
    "water": "run_hydrol_first_step_module_from_precall",
    "exchange": "run_pft14_local_enerbil_precall_from_first_step_precall",
    "energy": "run_enerbil_first_step_local_from_precall",
    "heat": "run_thermosoil_first_step_module",
}


def select_fields(value, names):
    """Keep the shape/type of the result record and discard unused members."""
    return value._replace(**{k: None for k in value._fields if k not in names})


def project(stage, result):
    """Project the exact compact driver's consumers, with metadata intact."""
    if stage == "water":
        m = result.module
        soil = select_fields(
            m.soil,
            ("mc", "mcl", "profil_froz_hydro_ns", "water2infilt", "run2peat",
             "run2man", "wt_ab", "wt_ab_tide"),
        )
        module = m._replace(
            soil=soil, vegupd=None, split=None,
            canop=select_fields(m.canop, ("qsintveg",)),
            flood=select_fields(m.flood, ("flood_res",)),
        )
        return result._replace(
            module=module,
            diagnostics=result.diagnostics._replace(layer_by_tile=(), stress_by_tile=()),
            module_inputs={k: result.module_inputs[k] for k in
                           ("njsc", "temp_hydro", "stempdiag", "soilflxresid")
                           if k in result.module_inputs},
            diagnostic_inputs={}, routing_zero=None,
        )
    if stage == "exchange":
        kwargs = {k: result.kwargs[k] for k in
                  ("pft_index", "veget_max", "control_salinity", "control_inudate")
                  if k in result.kwargs}
        co2 = result.kwargs["trans_co2_inputs"]
        kwargs["trans_co2_inputs"] = {k: co2[k] for k in ("ca", "min_sechiba") if k in co2}
        boundary = result.result.boundary
        chain = boundary.process_chain
        co2 = chain.trans_co2
        co2 = select_fields(co2, ("canopy",))._replace(
            canopy=select_fields(co2.canopy, ("leaf_ci",)))
        chain = select_fields(chain, ("trans_co2",))._replace(trans_co2=co2)
        boundary = select_fields(boundary, ("drag", "process_chain"))._replace(
            drag=select_fields(boundary.drag, ("q_cdrag_pft",)), process_chain=chain)
        return result._replace(kwargs=kwargs, result=result.result._replace(boundary=boundary))
    if stage == "heat":
        module = select_fields(result.module, ("humlev", "profile", "final"))._replace(
            humlev=select_fields(result.module.humlev, ("shum_ngrnd_perma",)),
            final=select_fields(result.module.final, ("deeptemp_prof", "deephum_prof")))
        return result._replace(boundary_payload={}, module=module)
    if stage == "energy":
        return result._replace(step=select_fields(result.step, ("pottemp",)))
    raise ValueError(stage)


class Tape:
    def __init__(self):
        self.rows = {}
        self.structures = {}

    def record(self, stage, clock, *values):
        import numpy as np

        rows = self.rows.setdefault(stage, {})
        key = int(clock)
        verify(key not in rows, (stage, key))
        rows[key] = tuple(np.array(x, copy=True) for x in values)

    def observe(self, stage, clock, value):
        import jax

        leaves, tree = jax.tree.flatten(project(stage, value))
        dynamic = tuple(i for i, x in enumerate(leaves) if isinstance(x, (jax.Array, jax.core.Tracer)))
        fixed = tuple(None if i in dynamic else x for i, x in enumerate(leaves))
        self.structures[stage] = (tree, dynamic, fixed)
        jax.debug.callback(lambda t, *x: self.record(stage, t, *x),
                           clock, *(leaves[i] for i in dynamic), ordered=True)

    def finish(self, days):
        import numpy as np

        result = {}
        for k, (tree, dynamic, fixed) in self.structures.items():
            rows = self.rows[k]
            verify(sorted(rows) == list(range(48, 48 * (1 + days))), (k, sorted(rows)))
            arrays = tuple(np.stack(x) for x in zip(*(rows[i] for i in sorted(rows)), strict=True))
            result[k] = (tree, dynamic, fixed, arrays)
        verify(set(result) == set(MODULES), "captured module set")
        return result


def restore(tape, stage, step):
    import jax
    import jax.numpy as jnp

    tree, indices, fixed, tables = tape[stage]
    leaves = list(fixed)
    for index, table in zip(indices, tables, strict=True):
        leaves[index] = jax.lax.dynamic_index_in_dim(jnp.asarray(table), step - 48, keepdims=False)
    return jax.tree.unflatten(tree, leaves)


@contextmanager
def installed(record=None, tape=None, stages=()):
    """Trace one module dispatch at the current actual driver source step."""
    from jax_orchidee.driver import orchestration as driver

    original = {k: getattr(driver, name) for k, name in MODULES.items()}
    original_step = driver._paper_1961_next_step_runtime_result_compact
    cursor = None

    def step(*a, **kw):
        nonlocal cursor
        cursor = kw["source_clock"].local_tstep
        try:
            return original_step(*a, **kw)
        finally:
            cursor = None

    def wrapper(k):
        def call(*a, **kw):
            if record is not None:
                value = original[k](*a, **kw)
                record.observe(k, cursor, value)
                return value
            if k in stages:
                return restore(tape, k, cursor)
            return original[k](*a, **kw)
        return call

    driver._COMPILED_SECHIBA_SCAN_CACHE.clear()
    driver._COMPILED_LATER_DAY_BLOCK_CACHE.clear()
    driver._paper_1961_next_step_runtime_result_compact = step
    for k, name in MODULES.items():
        setattr(driver, name, wrapper(k))
    try:
        yield
    finally:
        driver._paper_1961_next_step_runtime_result_compact = original_step
        for k, name in MODULES.items():
            setattr(driver, name, original[k])
        driver._COMPILED_SECHIBA_SCAN_CACHE.clear()
        driver._COMPILED_LATER_DAY_BLOCK_CACHE.clear()


def block(config, context, previous, year, days):
    """Use the original year driver's exact compiled later-day block inputs."""
    import jax
    import numpy as np

    from jax_orchidee.driver import orchestration as d

    first = d._paper_1961_later_day_transition_inputs(
        context=context, current_state=previous, year=year, start=48,
        steps_per_stomate=48, fixed_format_trace_dir=None, static_trace_fields=None,
        prebuild_day_payloads=True,
    )
    forcing = tuple(d._paper_compiled_forcing_day(
        context, year=year, start_tstep=i * 48, steps_per_stomate=48,
        source_clock_runtime=previous.source_clock_runtime,
    ) for i in range(1, 1 + days))
    forcing = jax.tree.map(lambda *v: np.stack(v), *forcing)
    numbers = np.arange(2, 2 + days, dtype=np.int32)
    tables = first.hydrol_runtime_static_tables
    params = d._compiled_stomate_parameter_values(context)
    land = d._compiled_landpoint_payload(first.compiled_base_payload_template)
    args = (
        d.fast_state_from_previous_packet(previous), forcing, numbers, params,
        d._compiled_hydrol_table_arrays(tables), land,
        context.first_step_restart_state.stomate,
        {k: v for k, v in context.first_step_restart_state.stomate_readstart.season_state._asdict().items()
         if k != "provenance"},
        d._compiled_diffuco_parameter_values(context),
    )
    options = dict(
        context=context, initial_state=previous, year=year, block_forcing=forcing,
        block_day_numbers=numbers, prebound_hydrol_runtime_static_tables=tables,
        daily_carbon_dispatch=d._paper_daily_carbon_static_dispatch(context, previous),
        stomate_parameter_values=params, landpoint_payload=land,
    )
    return args, options


def summarize(result):
    import numpy as np

    from jax_orchidee.driver import orchestration as d

    state, (_, output) = result
    packet = d.previous_packet_from_fast_state(state)
    return dict(
        clock=int(packet.source_clock_runtime.last_applied_istp),
        state_sha256=digest_state(packet),
        daily={k: np.asarray(getattr(output, k + "_model"))[:, 0, 13].tolist()
               for k in ("GPP", "NPP", "AGB", "BGB")},
    )


def state_comparison(result, reference):
    import jax
    import numpy as np

    a, b = result[0], reference
    aa = jax.tree.leaves(a.values_by_component)
    bb = jax.tree.leaves(b.values_by_component)
    verify(a.spec == b.spec and len(aa) == len(bb), "comparison layout")
    gaps = []
    for x, y in zip(aa, bb, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        verify(x.shape == y.shape and x.dtype == y.dtype, "comparison shape/dtype")
        if x.dtype.kind == "f":
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-7, equal_nan=True)
            finite = np.isfinite(x)
            gaps.append(float(np.max(np.abs(x[finite] - y[finite]), initial=0.0)))
        else:
            np.testing.assert_array_equal(x, y)
    return {"floating_leaves": len(gaps), "max_abs": max(gaps)}


def run(args):
    from contextlib import nullcontext
    start = time.perf_counter()
    proc, ident = runtime(args)
    import jax
    import numpy as np

    from jax_orchidee.driver import orchestration as d

    args.output.mkdir(parents=True, exist_ok=False)
    initial, receipt, deck, ref = read_inputs(args.root, "359", ident)
    cfg, context, info = prepare(args.root, args.output, receipt, deck, 1.0)
    year = receipt["year"]
    first = transition(cfg, context, initial, year, 1)
    verify(first.ready_for_day_end_state, "day one")
    state = first.day_end_state
    first_hash = digest_state(state)
    verify(first_hash == digest_state(ref[1]), "day-one ordinary archived control")
    ctx = first.prepared_context
    print("day-one verified", round(time.perf_counter() - start, 1), flush=True)
    d.release_driver_jit_caches(year=year, boundary="retained joint block")
    inputs, options = block(cfg, ctx, state, year, args.days)
    jax.block_until_ready(inputs)
    ref_path = args.root / "outputs/research/monthly_coarse_graining/coupled_bare_20261218/359-control/days.jsonl"
    reference = [json.loads(x) for x in ref_path.read_bytes().splitlines()]
    request = tuple(args.replay)
    raw = args.tape.read_bytes() if args.tape else None
    tape = pickle.loads(raw) if raw else None
    recorder = Tape() if args.mode == "capture" else None
    hook = nullcontext() if args.mode == "plain" else installed(recorder, tape, request)
    with hook:
        tic = time.perf_counter()
        executable, _ = d._paper_compiled_later_day_block_executable(cfg, **options)
        compile_s = time.perf_counter() - tic
        print("block compiled", round(compile_s, 2), flush=True)
        def call():
            return executable(*inputs)
        result = jax.block_until_ready(call())
        jax.effects_barrier()
        result_summary = summarize(result)
        verify(result_summary["clock"] == receipt["initial_clock"] + 48 * (1 + args.days), "end clock")
        gaps = {k: float(np.max(np.abs(np.asarray(series) - [r[k] for r in reference[1:1 + args.days]])))
                for k, series in result_summary["daily"].items()}
        print("comparison", gaps, result_summary["state_sha256"] == reference[args.days]["state_sha256"], flush=True)
        verify(max(gaps.values()) < 1e-7, gaps)
        comparison = state_comparison(result, pickle.loads(args.state.read_bytes())) if args.state else None
        (args.output / "state.pkl").write_bytes(pickle.dumps(result[0], protocol=5))
        if recorder:
            target = args.output / "boundary.pkl"
            data = recorder.finish(args.days)
            target.write_bytes(pickle.dumps(data, protocol=5))
            tape_meta = {k: dict(leaves=len(v[-1]), bytes=sum(x.nbytes for x in v[-1])) for k, v in data.items()}
        else:
            tape_meta = None
            # Synchronization is already part of the original executable via
            # source checks. The explicit synchronization covers all state.
            stats = paired({"hot": call}, args.repeats)["hot"]
            elapsed_summary = summarize(jax.block_until_ready(call()))
            verify(result_summary == elapsed_summary, "stable timed output")
            print("timing", stats, flush=True)
    rec = dict(
        command=sys.argv, mode=args.mode, replay=request, runtime=ident, cpu=args.cpu,
        affinity=proc.cpu_affinity(), site="359", year=year, first_state=first_hash,
        forcing=receipt["forcing_sha256"], checkpoint=receipt["checkpoint_sha256"],
        deck=info, days=args.days, reference_sha256=sha(ref_path.read_bytes()),
        result=result_summary, reference_gaps=gaps,
        state_comparison=comparison,
        reference_state_match=result_summary["state_sha256"] == reference[args.days]["state_sha256"],
        compile_s=compile_s, tape_input_sha256=sha(raw) if raw else None,
        tape_output=tape_meta, timing=None if recorder else stats,
        seconds=time.perf_counter() - start, process_cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        script=sha(Path(__file__).read_bytes()),
    )
    (args.output / "run.json").write_text(json.dumps(rec, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--mode", choices=("plain", "capture", "replay", "wrapper"), required=True)
    cli.add_argument("--tape", type=Path)
    cli.add_argument("--state", type=Path, help="Optional matching ordinary block final state for full-leaf comparison")
    cli.add_argument("--replay", nargs="*", choices=tuple(MODULES), default=[])
    cli.add_argument("--days", type=int, choices=range(1, 7), default=6)
    cli.add_argument("--repeats", type=int, default=9)
    cli.add_argument("--cpu", type=int, default=8)
    run(cli.parse_args())
