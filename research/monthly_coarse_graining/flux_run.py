"""Run the flux daily hybrid from an independent numeric case and fixed weights.

Only the case initial state, atmospheric driver and selected weight packet
enter a trajectory. Each block or continuation inherits the complete flux
state, including its own signed daily water feedback and canopy store.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from . import daily_run
from .compact_run import OBS, PARAMS, compile_checked, execute, inputs, interval, read_case
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .rooted_run import restore

SOURCES = daily_run.SOURCES + (
    "rooted_run",
    "shared_fit",
    "canopy_bridge",
    "flux_day",
    "negative_gpp",
    "flux_boundary",
    "flux_model",
    "flux_fit",
    "flux_run",
)
FLUXES = ("transpir", "wet", "bare", "ground")


class LoadedWeights(NamedTuple):
    p: object
    norm: object
    receipt: dict
    report: bytes
    checkpoint: str
    lineage: dict


def finite(tree, label):
    """Keep nonfinite forecast failures visible to shared_assess.evaluate."""
    import jax

    for path, value in jax.tree_util.tree_leaves_with_path(tree):
        if not np.isfinite(np.asarray(value)).all():
            raise FloatingPointError(f"nonfinite {label}: {jax.tree_util.keystr(path)}")


def block(site, state, params, part, p, norm):
    from . import flux_model as model

    return model.scan(site, state, params, model.encode(p, norm, part), p, norm)


def signature(args):
    """Cache only compiled argument schemas, never a site's values or weights."""
    import jax

    return jax.tree.structure(args), tuple(
        (x.shape, x.dtype, getattr(x, "weak_type", False)) for x in jax.tree.leaves(args)
    )


def simulate(values, length, cache):
    """Execute checked consecutive blocks and transfer each daily packet once."""
    import jax

    site, state, params, days, p, norm = values
    verify(length > 0 and len(days.end_clock) > 0, "segment length")
    segments, times, builds = [], [], {}
    for i in range(0, len(days.end_clock), length):
        part = jax.tree.map(lambda x: x[i : i + length], days)
        args = (site, state, params, part, p, norm)
        key = signature(args)
        if key not in cache:
            cache[key], builds[str(len(part.end_clock))] = compile_checked(block, *args)
        (state, daily), timing = execute(cache[key], *args)
        host_state, host_daily = jax.device_get((state, daily))
        finite(host_state, f"state after source clock {part.end_clock[-1]}")
        finite(host_daily, f"daily packet from source clock {part.end_clock[0]}")
        segments.append(host_daily)
        times.append(timing)
    daily = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *segments)
    samples = [{k: sum(t[k] for t in times) for k in ("cpu_s", "wall_s")}]
    return (host_state, daily), dict(samples=samples, builds=builds, segments=len(segments))


def signed(values):
    """Statistics of signed daily totals; a day can contain cancelling fluxes."""
    z = np.asarray(values)
    return dict(
        total=float(z.sum()),
        positive=float(np.maximum(z, 0).sum()),
        negative=float(np.minimum(z, 0).sum()),
        negative_days=int((z < 0).sum()),
        zero_days=int((z == 0).sum()),
        min=float(z.min()),
        max=float(z.max()),
    )


def audit(fields, initial, final, days=None):
    """Independently close the daily canopy reservoir and live carbon ledger.

    Soil moisture and surface temperature are predicted boundaries. This
    audit covers C and the interception reservoir only, not the mineral
    water column or the complete energy balance.
    """
    finite(fields, "daily fields")
    finite(initial, "initial state")
    finite(final, "final state")
    result = daily_run.audit(fields, initial, final)
    n = len(fields["clock"])
    for name in (*FLUXES, "rain", "store", "canopy_balance", "min_surface"):
        verify(fields[name].shape == (n,), f"daily {name} shape")
    rain, wet, ground, store = (fields[k] for k in ("rain", "wet", "ground", "store"))
    gap = np.diff(np.r_[initial.store, store]) + wet + ground - rain
    closure = result["closure"]
    closure.update(canopy_mm=float(np.max(np.abs(gap))), canopy_step_mm=float(fields["canopy_balance"].max()))
    verify((fields["canopy_balance"] >= 0).all() and max(closure["canopy_mm"], closure["canopy_step_mm"]) < 1e-8,
           ("canopy closure", closure))
    verify((rain >= 0).all() and (fields["min_surface"] > 273.15).all(), "warm rain/surface domain")
    if days is not None:
        np.testing.assert_array_equal(fields["clock"], days.end_clock)
        np.testing.assert_allclose(rain, np.asarray(days.air.precip_rain).sum(1), rtol=0.0, atol=1e-10)
    np.testing.assert_array_equal(np.asarray(final.store), store[-1])
    np.testing.assert_array_equal(np.asarray(final.previous), np.array([fields[k][-1] for k in FLUXES]))
    verify(float(final.temperature) >= fields["min_surface"][-1] and 0.0 <= float(final.limit) <= 1.0, "final boundary")
    result.update(
        negative_gpp_days=int((fields["obs"][:, 0] < 0).sum()),
        negative_gpp_half_hours=int(fields["carbon.negative_half_hours"].sum()),
        water={k: signed(fields[k]) for k in (*FLUXES, "rain")},
        interception=dict(
            initial_store_mm=float(initial.store),
            final_store_mm=float(final.store),
            min_daily_store_mm=float(store.min()),
            max_daily_store_mm=float(store.max()),
            cumulative_residual_mm=float(final.store - initial.store + wet.sum() + ground.sum() - rain.sum()),
        ),
        min_surface_K=float(fields["min_surface"].min()),
    )
    return result


def load_weights(folder, step=None):
    """Bind one training-report snapshot and its immutable selected checkpoint."""
    from .flux_boundary import restore as restore_weights

    raw = (folder / "run.json").read_bytes()
    info = json.loads(raw)
    verify(info["kind"] == "flux_joint" and info["roster"]["group"] == "train", "flux training lineage")
    # The decoder's load_fit checks these five model files. Read the report
    # once here so a concurrently advancing training run cannot change the
    # checkpoint or the actual report receipt between two manifest reads.
    model_sources = ("daily_boundary", "flux_boundary", "flux_day", "flux_model", "canopy_bridge",
                     "daily_reduced", "negative_gpp", "compact_carbon")
    for name, digest in scripts(model_sources).items():
        verify(info["source"].get(name) == digest, "flux forecast source")
    selected = info["completed"] if step is None else step
    verify(type(selected) is int and 0 < selected <= info["completed"], "flux training step")
    ck = info["checkpoints"][str(selected)]
    p, norm = restore_weights(folder / ck["file"], ck["sha"], info["network"])
    if not info["experiment"]["feedback"]:
        verify(np.all(np.asarray(p["water_context"]) == 0.0), "control connection changed")
    # Training history can grow, but the training contract and a selected
    # weight packet must remain immutable across prediction continuations.
    for name in ("kind", "source", "network", "roster", "experiment"):
        verify(info["contract"][name] == info[name], "fit training contract")
    training_sha = sha(json.dumps(info["contract"], sort_keys=True, separators=(",", ":")).encode())
    lineage = dict(step=selected, weights=ck["sha"], network=info["network"], training_contract=training_sha)
    receipt = dict(report=sha(raw), step=selected, weights=ck["sha"], network=info["network"])
    return LoadedWeights(p, norm, receipt, raw, ck["file"], lineage)


def continuation(template, folder, contract, initial_clock):
    """Admit a previous independently written run under its exact contract."""
    raw = (folder / "run.json").read_bytes()
    old = json.loads(raw)
    verify(old["format"] == 1 and old["contract"] == contract, "incompatible continuation")
    verify(old["fit"]["report"] == old["fit_snapshot"] == sha((folder / "fit-run.json").read_bytes()), "restart fit report")
    verify(type(old["offset"]) is int and old["offset"] >= 0 and type(old["days"]) is int and old["days"] > 0,
           "restart interval")
    offset = old["offset"] + old["days"]
    verify(old["initial_clock"] == initial_clock + 48 * old["offset"], "restart initial clock")
    data = package.read_npz(folder / "daily.npz", old["daily"])
    finite(data, "previous daily packet")
    np.testing.assert_array_equal(data["clock"], old["initial_clock"] + 48 * np.arange(1, old["days"] + 1))
    state = restore(template, folder, old["final"])
    verify(int(state.clock) == old["last_clock"] == initial_clock + 48 * offset, "restart clock")
    return state, offset, sha(raw)


def prepare(args, ident, record):
    import jax

    from . import flux_model as model

    verify(not args.learned and args.repeats >= 1 and args.block > 0, "runner options")
    (site, column, params, days, _, _), met = read_case(args, ident, record)
    loaded = load_weights(args.fit, args.step)
    p, norm, receipt = loaded.p, loaded.norm, loaded.receipt
    state = model.begin(p, column)
    scale = np.asarray(args.scale, dtype=np.float64)
    verify(scale.shape == (4,) and np.isfinite(scale).all() and np.all(scale > 0) and params[2] * scale[2] <= 0.8,
           "parameters")
    params = params * scale
    source = {**record["source"], **scripts(SOURCES)}
    contract = dict(
        case=record["origin"]["case"], mode="flux", source=source, weights=receipt["weights"], fit=loaded.lineage,
        parameters=dict(zip(PARAMS, params.tolist(), strict=True)),
    )
    offset = 0
    if args.resume:
        state, offset, previous = continuation(state, args.resume, contract, int(column.clock))
        record["previous"] = previous
    part = interval(days, int(state.clock), offset, args.days)
    record.update(
        origin={**record["origin"], "mode": "flux"}, source=source, contract=contract, fit=receipt,
        offset=offset, initial_clock=int(state.clock), multipliers=scale.tolist(), days=len(part.end_clock),
        block=args.block, year=met["years"][0]["year"], fit_checkpoint=loaded.checkpoint,
        fit_path=str(args.fit.resolve()), fit_snapshot=receipt["report"],
    )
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
    checks = audit(fields, jax.device_get(values[1]), end, jax.device_get(values[3]))
    verify(record["source"] == scripts(tuple(record["source"])), "runner changed")
    verify(record["fit"]["weights"] == sha((args.fit / record["fit_checkpoint"]).read_bytes()), "checkpoint changed while running")
    record.update(
        **checks,
        daily=package.save_npz(dest / "daily.npz", fields),
        final=package.save_npz(dest / "final.npz", package.flatten(dict(column=end))),
        cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", record)
    print(record["total"], record["zero_days"], record["closure"], record["water"], record["samples"], flush=True)


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--block", type=int, default=1095)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scale", type=float, nargs=4, default=[1.0] * 4, metavar=PARAMS)
    run(parser.parse_args())
