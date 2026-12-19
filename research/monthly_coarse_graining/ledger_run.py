"""Independent forecast and numeric continuation of the daily mineral-water ledger."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import flux_run
from .compact_run import OBS, PARAMS, compile_checked, execute, inputs, interval, read_case
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = flux_run.SOURCES + ("daily_evap", "ledger_decoder", "ledger_model", "ledger_fit", "ledger_run")
FLOWS = ("soil_ae", "uptake", "runoff", "drainage")


def block(site, state, params, part, p, norm):
    from . import ledger_model as model

    return model.scan(site, state, params, model.encode(p, norm, part), p, norm)


def simulate(values, length, cache):
    """Checked contiguous blocks, with the full ledger state carried on device."""
    import jax

    site, state, params, days, p, norm = values
    verify(length > 0 and len(days.end_clock) > 0, "segment length")
    segments, times, builds = [], [], {}
    for i in range(0, len(days.end_clock), length):
        part = jax.tree.map(lambda x: x[i : i + length], days)
        args = (site, state, params, part, p, norm)
        key = flux_run.signature(args)
        if key not in cache:
            cache[key], builds[str(len(part.end_clock))] = compile_checked(block, *args)
        (state, daily), timing = execute(cache[key], *args)
        host_state, host_daily = jax.device_get((state, daily))
        flux_run.finite(host_state, f"state after source clock {part.end_clock[-1]}")
        flux_run.finite(host_daily, f"daily packet from source clock {part.end_clock[0]}")
        segments.append(host_daily)
        times.append(timing)
    daily = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *segments)
    samples = [{k: sum(t[k] for t in times) for k in ("cpu_s", "wall_s")}]
    return (host_state, daily), dict(samples=samples, builds=builds, segments=len(segments))


def audit(fields, initial, final, site, days=None):
    """Audit signed mineral and combined water balance separately from the model."""
    from jax_orchidee.sechiba import hydrol

    flux_run.finite(initial, "initial state")
    flux_run.finite(final, "final state")
    result = flux_run.audit(fields, initial.canopy, final.canopy, days)
    n = len(fields["clock"])
    for name in (*FLOWS, "soil_mm", "water_residual"):
        verify(fields[name].shape == (n,), f"daily {name} shape")

    dz = np.asarray(site.water.dz)
    verify(dz.shape == (11,) and abs(dz.sum() - 2000.0) < 1e-5 and np.all(site.heat.njsc == 2), "warm mineral grid")
    depth = float((0.5 * (dz + np.r_[dz[1:], 0.0])).sum())
    capacity = hydrol.USDA_MCS[1] * depth
    mcr = hydrol.USDA_MCR[1] * depth
    soil = fields["soil_mm"]
    start, end = float(initial.soil_mm), float(final.soil_mm)
    verify(0.0 <= start <= capacity + 1e-8 and np.all((soil >= 0.0) & (soil <= capacity + 1e-8)), "soil water domain")
    np.testing.assert_array_equal(np.asarray(final.soil_mm), soil[-1])
    ae, uptake, runoff, drain = (fields[k] for k in FLOWS)
    verify(np.all(runoff >= 0.0) and np.all(drain >= 0.0), "negative release")

    delta = np.diff(np.r_[start, soil])
    canopy_delta = np.diff(np.r_[initial.canopy.store, fields["store"]])
    release = ae + uptake + runoff + drain
    soil_gap = delta - fields["ground"] + release
    water_gap = delta + canopy_delta + fields["wet"] + release - fields["rain"]
    closure = result["closure"]
    closure.update(soil_mm=float(np.max(np.abs(soil_gap))), water_mm=float(np.max(np.abs(water_gap))),
                   water_model_mm=float(np.max(np.abs(fields["water_residual"]))))
    verify(max(closure[k] for k in ("soil_mm", "water_mm", "water_model_mm")) < 1e-8, ("water closure", closure))
    soil_cumulative = end - start - fields["ground"].sum() + sum(fields[k].sum() for k in FLOWS)
    water_cumulative = (end - start + float(final.canopy.store - initial.canopy.store) + fields["wet"].sum()
                        + sum(fields[k].sum() for k in FLOWS) - fields["rain"].sum())

    result["water"].update({key: flux_run.signed(fields[key]) for key in FLOWS})
    below = soil < mcr
    deficit = mcr - soil[below]
    result["mineral"] = dict(
        initial_mm=start, final_mm=end, min_daily_mm=float(soil.min()), max_daily_mm=float(soil.max()),
        capacity_mm=capacity, uniform_mcr_mm=mcr, below_mcr_days=int(below.sum()),
        below_mcr_max_deficit_mm=float(deficit.max()) if deficit.size else 0.0,
        below_mcr_sum_deficit_mm_days=float(deficit.sum()),
        below_mcr=[dict(clock=int(clock), deficit_mm=float(gap)) for clock, gap in zip(fields["clock"][below], deficit, strict=True)],
        initial_mcr_deficit_mm=max(0.0, mcr - start),
        initial_ae_mm=float(initial.ae), final_ae_mm=float(final.ae),
        cumulative_soil_residual_mm=float(soil_cumulative), cumulative_water_residual_mm=float(water_cumulative),
    )
    return result


def load_weights(folder, step=None):
    """Bind exact training report bytes using the public decoder checkpoint loader."""
    from . import ledger_decoder as decoder

    raw = (folder / "run.json").read_bytes()
    info = json.loads(raw)
    verify(info["kind"] == "column_joint" and info["roster"]["group"] == "train", "column training lineage")
    selected = info["completed"] if step is None else step
    verify(type(selected) is int and 0 < selected <= info["completed"], "column training step")
    ck = info["checkpoints"][str(selected)]
    verify(Path(ck["file"]).name == ck["file"], "checkpoint filename")
    weight = (folder / ck["file"]).read_bytes()
    verify(sha(weight) == ck["sha"], "column checkpoint digest")
    # Training replaces run.json atomically. Load its exact snapshot, so
    # appending training history cannot silently change the forecast receipt.
    with TemporaryDirectory(prefix="orc-ledger-fit-") as temp:
        snapshot = Path(temp)
        (snapshot / "run.json").write_bytes(raw)
        (snapshot / ck["file"]).write_bytes(weight)
        p, norm, receipt = decoder.load_fit(snapshot, selected)
    verify(receipt == dict(report=sha(raw), step=selected, weights=ck["sha"], network=info["network"]), "column weight receipt")
    for name in ("kind", "source", "network", "roster", "experiment"):
        verify(info["contract"][name] == info[name], "column training contract")
    training_sha = sha(json.dumps(info["contract"], sort_keys=True, separators=(",", ":")).encode())
    lineage = dict(step=selected, weights=ck["sha"], network=info["network"], training_contract=training_sha)
    return flux_run.LoadedWeights(p, norm, receipt, raw, ck["file"], lineage)


def prepare(args, ident, record):
    import jax

    from . import ledger_model as model

    verify(not args.learned and args.repeats >= 1 and args.block > 0, "runner options")
    (site, column, params, days, _, _), met = read_case(args, ident, record)
    loaded = load_weights(args.fit, args.step)
    p, norm, receipt = loaded.p, loaded.norm, loaded.receipt
    state = model.begin(site, p, column)
    scale = np.asarray(args.scale, dtype=np.float64)
    verify(scale.shape == (4,) and np.isfinite(scale).all() and np.all(scale > 0) and params[2] * scale[2] <= 0.8,
           "parameters")
    params = params * scale
    source = {**record["source"], **json.loads(loaded.report)["source"], **scripts(SOURCES)}
    verify(source == scripts(tuple(source)), "column source provenance")
    contract = dict(case=record["origin"]["case"], mode="ledger", source=source, weights=receipt["weights"],
                    fit=loaded.lineage, parameters=dict(zip(PARAMS, params.tolist(), strict=True)))
    offset = 0
    if args.resume:
        state, offset, previous = flux_run.continuation(state, args.resume, contract, int(column.clock))
        record["previous"] = previous
    part = interval(days, int(state.clock), offset, args.days)
    record.update(origin={**record["origin"], "mode": "ledger"}, source=source, contract=contract, fit=receipt,
                  offset=offset, initial_clock=int(state.clock), multipliers=scale.tolist(), days=len(part.end_clock),
                  block=args.block, year=met["years"][0]["year"], fit_checkpoint=loaded.checkpoint,
                  fit_path=str(args.fit.resolve()), fit_snapshot=receipt["report"])
    return jax.block_until_ready(jax.device_put((site, state, params, part, p, norm))), loaded.report


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    record = dict(**identity(args), format=1, obs=OBS)
    values, fit_report = prepare(args, ident, record)
    record.update(load_cpu_s=process_time() - c, load_wall_s=perf_counter() - t)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "fit-run.json").open("xb") as stream:
        stream.write(fit_report)
    cache = {}
    for i in range(args.repeats):
        result, timing = simulate(values, args.block, cache)
        if i == 0:
            first = result
            record.update(timing)
        else:
            jax.tree.map(np.testing.assert_array_equal, first, result)
            record["samples"].extend(timing["samples"])
    end, daily = first
    fields = package.flatten(daily)
    site, initial, days = jax.device_get((values[0], values[1], values[3]))
    checks = audit(fields, initial, end, site, days)
    verify(record["source"] == scripts(tuple(record["source"])), "runner changed")
    verify(record["fit"]["weights"] == sha((args.fit / record["fit_checkpoint"]).read_bytes()), "checkpoint changed while running")
    record.update(**checks, daily=package.save_npz(dest / "daily.npz", fields),
                  final=package.save_npz(dest / "final.npz", package.flatten(dict(column=end))),
                  cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(dest / "run.json", record)
    summary = {key: value for key, value in record["mineral"].items() if key != "below_mcr"}
    print(record["total"], record["zero_days"], record["closure"], summary, record["samples"], flush=True)


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--block", type=int, default=1095)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scale", type=float, nargs=4, default=[1.0] * 4, metavar=PARAMS)
    run(parser.parse_args())
