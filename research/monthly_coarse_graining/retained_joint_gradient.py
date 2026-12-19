"""Scalar observation loss and four physical parameter JVPs on the same block."""

import argparse
import json
import pickle
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .delivery_capture import digest_state, prepare, read_inputs, sha, transition, verify
from .memory_inputs import runtime
from .paired_cost import paired
from .retained_joint import block, installed

PARAMETERS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
METRICS = ("GPP", "NPP", "AGB", "BGB")


def scaled_parameters(params, q):
    """Independent multiplicative perturbations of the four PFT14 inputs."""
    import jax.numpy as jnp

    return params._replace(
        vcmax25=jnp.asarray(params.vcmax25).at[13].multiply(q[0]),
        maint_resp_slope=jnp.asarray(params.maint_resp_slope).at[13, 0].multiply(q[1]),
        alloc_min=jnp.asarray(params.alloc_min).at[13].multiply(q[2]),
        residence_time=jnp.asarray(params.residence_time).at[13].multiply(q[3]),
    )


def loss(metrics, target, scale):
    import jax.numpy as jnp

    return 0.5 * jnp.mean(jnp.square((metrics - target) / scale))


def evaluator(config, options):
    """Same daily transition called inside the delivery compiled block.

    This exposes the uncompiled function to AD. The original executable
    uses the identical daily transition but cannot itself be differentiated.
    Return all four observation series so a cost-only objective cannot erase
    physical paths which are needed to predict an observed variable.
    """
    import jax
    import jax.numpy as jnp

    from jax_orchidee.driver import orchestration as d

    context = options["context"]
    initial = d.fast_state_from_previous_packet(options["initial_state"])
    tables = options["prebound_hydrol_runtime_static_tables"]
    dispatch = options["daily_carbon_dispatch"]
    imin, imax = int(tables.mineral.imin), int(tables.mineral.imax)
    provenance = context.first_step_restart_state.stomate_readstart.season_state.provenance

    def evaluate(q, target, scale, inputs):
        state0, forcing, numbers, params, water, land, restart, season, exchange = inputs
        params = scaled_parameters(params, q)

        def day(state, row):
            weather, day_number = row
            result = d.paper_1961_driver_later_day_runtime_result(
                config, previous_state=state,
                day_index=2, year=1961, start_tstep=48,
                used_run_def_path=context.run_def_path, prepared_context=context,
                module_jit=True, diffuco_local_jit=True,
                use_static_jit_daily_carbon=False, prebuild_day_payloads=True,
                use_compiled_sechiba_day=True,
                prebound_hydrol_runtime_static_tables=d._hydrol_runtime_static_tables_from_compiled_arrays(
                    water, imin=imin, imax=imax),
                materialize_compiled_entries=False, outer_compiled_daily_carbon_dispatch=dispatch,
                compiled_forcing_series=weather, model_day_number=day_number,
                compiled_stomate_parameter_values=params, compiled_landpoint_payload=land,
                compiled_stomate_restart_template=restart,
                compiled_stomate_season_template=d.StomateRestartSeasonState(**season, provenance=provenance),
                compiled_diffuco_parameter_values=exchange,
            )
            packet = result.day_end_state
            values = tuple(tuple(packet.fields_by_component[c][k] for k in names)
                           for c, names in zip(initial.spec.components, initial.spec.field_names_by_component, strict=True))
            next_state = d.DriverFastStateBundle(packet.tstep, values, initial.spec, packet.source_clock_runtime)
            observed = result.daily_modelout.modelout
            metrics = jnp.stack(tuple(getattr(observed, k + "_model")[0, 13] for k in METRICS))
            return next_state, metrics

        _, metrics = jax.lax.scan(day, state0, (forcing, numbers))
        return loss(metrics, target, scale), metrics
    return evaluate


def run(args):
    start = time.perf_counter()
    proc, ident = runtime(args)
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import checkify

    from jax_orchidee.driver import orchestration as d

    args.output.mkdir(parents=True, exist_ok=False)
    initial, receipt, deck, ref = read_inputs(args.root, "359", ident)
    cfg, context, info = prepare(args.root, args.output, receipt, deck, 1.0)
    year = receipt["year"]
    checkpoint_start = False
    if args.checkpoint_start:
        # The existing delivery day-one state was verified byte-for-byte by
        # the ordinary benchmark. Admit its actual source binding before use.
        admitted = d._paper_context_after_initial_main(
            d._paper_native_initialization_context(context, year=year))
        if admitted.source_clock_setup.binding == ref[1].source_clock_runtime.binding:
            state, context = ref[1], admitted
            d._require_source_day_alignment(context, state, start=48)
            checkpoint_start = True
    if not checkpoint_start:
        day_one = transition(cfg, context, initial, year, 1)
        verify(day_one.ready_for_day_end_state, "day one")
        state, context = day_one.day_end_state, day_one.prepared_context
    first_hash = digest_state(state)
    verify(first_hash == digest_state(ref[1]), "day-one ordinary archived control")
    print("day-one verified", round(time.perf_counter() - start, 1), flush=True)
    d.release_driver_jit_caches(year=year, boundary="retained joint parameter gradient")
    inputs, opts = block(cfg, context, state, year, args.days)
    reference_path = args.root / "outputs/research/monthly_coarse_graining/coupled_bare_20261218/359-control/days.jsonl"
    reference = [json.loads(x) for x in reference_path.read_bytes().splitlines()]
    actual = np.array([[r[k] for k in METRICS] for r in reference[1:1 + args.days]])
    # A reproducible nonzero misfit applied only at the objective, with no
    # reference observations entering any model state or weather.
    scale = jnp.asarray([1.0, 1.0, 10.0, 10.0])
    target = jnp.asarray(actual) + 0.1 * scale
    q = jnp.ones(4)
    directions = tuple(jnp.eye(4))
    evaluate = evaluator(cfg, opts)

    def derivative(q, direction, target, scale, data):
        return jax.jvp(lambda v: evaluate(v, target, scale, data), (q,), (direction,))

    raw = args.tape.read_bytes() if args.tape else None
    if args.guarded:
        from .retained_joint_guarded import guarded_installed

        verify(raw is not None, "the guarded gradient scenario requires a water tape")
        hook = guarded_installed(tape=pickle.loads(raw), stages=("water",))
    else:
        hook = installed(tape=pickle.loads(raw), stages=("water",)) if raw else nullcontext()
    with hook:
        def setup(fn, data):
            t = time.perf_counter()
            exe = jax.jit(checkify.checkify(fn)).lower(*data).compile()
            print(fn.__name__, "compiled", time.perf_counter() - t, flush=True)
            meta = dict(compile_s=time.perf_counter() - t, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
            def call(*args):
                err, result = exe(*args)
                err.throw()
                return jax.block_until_ready(result)
            return call, meta

        forward, fm = setup(evaluate, (q, target, scale, inputs))
        f = forward(q, target, scale, inputs)
        np.testing.assert_allclose(f[1], actual, rtol=0, atol=1e-7)
        print("primal", float(f[0]), flush=True)
        first_timing = paired({"forward": lambda: forward(q, target, scale, inputs)}, args.repeats)
        (args.output / "primal.json").write_text(json.dumps(dict(
            command=sys.argv, days=args.days, first_state=first_hash,
            checkpoint_start=checkpoint_start, metrics=np.asarray(f[1]).tolist(),
            objective=float(f[0]), timings=first_timing, meta=fm,
            peak_mib=proc.memory_info().peak_wset / 2**20), indent=2), encoding="utf8")
        d.release_driver_jit_caches(year=year, boundary="before parameter JVP")
        derivative_call, dm = setup(derivative, (q, directions[0], target, scale, inputs))
        records = []
        for i, direction in enumerate(directions):
            primal, tangents = derivative_call(q, direction, target, scale, inputs)
            np.testing.assert_allclose(primal[1], f[1], rtol=0, atol=1e-7)
            np.testing.assert_allclose(primal[0], f[0], rtol=0, atol=1e-9)
            verify(np.isfinite(tangents[0]) and np.isfinite(tangents[1]).all(), (PARAMETERS[i], "finite AD"))
            fd = []
            for h in (1e-3, 1e-4, 1e-5):
                plus = forward(q + h * direction, target, scale, inputs)
                minus = forward(q - h * direction, target, scale, inputs)
                fd.append(dict(h=h, loss=float((plus[0] - minus[0]) / (2 * h)),
                               metrics=np.asarray((plus[1] - minus[1]) / (2 * h)).tolist()))
            records.append(dict(parameter=PARAMETERS[i], loss=float(tangents[0]),
                                metrics=np.asarray(tangents[1]).tolist(), finite_differences=fd))
        times = paired({
            "forward": lambda: forward(q, target, scale, inputs),
            "four_parameter_directions": lambda: tuple(
                derivative_call(q, x, target, scale, inputs) for x in directions),
        }, args.repeats)
    report = dict(
        command=sys.argv, runtime=ident, affinity=proc.cpu_affinity(), cpu=args.cpu,
        checkpoint=receipt["checkpoint_sha256"], forcing=receipt["forcing_sha256"],
        year=year, site="359", deck=info, first_state=first_hash, days=args.days,
        checkpoint_start=checkpoint_start,
        replay_water=bool(raw), tape_sha256=sha(raw) if raw else None,
        guarded=args.guarded,
        reference=sha(reference_path.read_bytes()), scale=scale.tolist(), target=target.tolist(),
        metrics=np.asarray(f[1]).tolist(), objective=float(f[0]), gradients=records,
        meta=dict(forward=fm, one_direction=dm), timings=times,
        peak_mib=proc.memory_info().peak_wset / 2**20, seconds=time.perf_counter() - start,
        process_cpu_s=time.process_time(), script=sha(Path(__file__).read_bytes()),
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("timing", times, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--tape", type=Path)
    p.add_argument("--checkpoint-start", action="store_true")
    p.add_argument("--guarded", action="store_true")
    p.add_argument("--cpu", type=int, default=8)
    p.add_argument("--days", type=int, choices=range(2, 7), default=2)
    p.add_argument("--repeats", type=int, default=7)
    run(p.parse_args())
