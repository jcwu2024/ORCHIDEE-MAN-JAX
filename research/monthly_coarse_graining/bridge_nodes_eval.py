"""B13b six-year water forecasts, preserving autonomous daily memory in both controls."""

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
MODES = ("split", "linked")
CONDITIONS = ("day", "free")
SEEDS = (43, 71)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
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

from . import bridge_nodes as b
from . import bridge_nodes_archive as nodes
from . import bridge_nodes_diagnostics as diagnostic
from . import bridge_soil_archive as archive
from . import bridge_soil_eval as e
from . import bridge_trace as trace
from .compact_audit import array_sha, read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = e.require
WINDOWS = e.WINDOWS
PROFILE_ATOL = 1e-10
SHAPE_COUNTS = (
    "nonpositive",
    "oversaturated",
    "mixed",
    "low",
    "low_nonuniform",
    "incompatible_source_shape",
    "incompatible_exact_shape",
)
SHAPE_EXTREMA = ("minimum", "maximum", "low_spread_max")
HINT_COUNTS = ("supply_hint_actual", "supply_hint_teacher", "direct_hint_actual")
NODE_CASES = ("below", "equal", "above")


def rollout_free(p, dz, code, plant, initial, reset, linked):
    """Only the initial state and prescribed plants/weather are available."""

    def daily(old, rows):
        code_day, plant_day = rows
        new, pred = b.decode(p, dz, code_day, plant_day, old, reset, linked)
        return new, (pred, old, new.memory)

    return jax.lax.scan(daily, initial, (code, plant))[1]


def rollout_day(p, dz, code, plant, teacher, memory, reset, linked):
    """Give the three teacher water states each morning, retaining model memory."""

    def daily(previous_memory, rows):
        code_day, plant_day, known = rows
        old = b.State(*known, previous_memory)
        new, pred = b.decode(p, dz, code_day, plant_day, old, reset, linked)
        return new.memory, (pred, old, new.memory)

    return jax.lax.scan(daily, memory, (code, plant, teacher))[1]


def independent_profile(mc, dz):
    """Same daily shape as the forward path, independently applied to saved nodes."""
    return jax.lax.map(lambda day: diagnostic.profile(day, dz), mc)


def initial_state(payload):
    return b.State(payload["initial_mc"], payload["reset"], payload["initial_h"], np.zeros(b.HIDDEN, dtype=np.float64))


def water_state(state):
    return e.State(state.mc, state.roots, state.h)


def consumed(pred, linked):
    return pred.profile if linked else pred.direct


def water_output(pred, linked):
    return e.Output(pred.h, pred.growth, consumed(pred, linked), pred.mc[..., -1, :], pred.roots)


def expected_memory(initial, memory):
    return np.vstack((initial.memory, memory[:-1]))


def node_class(mc):
    return (mc >= b.day.WILT).astype(np.int8) + (mc > b.day.WILT)


def node_shape(mc):
    lo, hi = mc.min(axis=-1), mc.max(axis=-1)
    low = hi < b.day.WILT
    mixed = (lo < b.day.WILT) & ~low
    spread = hi - lo
    nonpositive = lo <= 0
    oversaturated = hi > b.day.SATURATION
    incompatible = (lo < b.day.WILT - 1e-12) & ~(low & (spread <= 1e-12))
    exact_incompatible = mixed | (low & (spread > 0))
    counts = np.array(
        [
            v.sum(dtype=np.int64)
            for v in (nonpositive, oversaturated, mixed, low, low & (spread > 0), incompatible, exact_incompatible)
        ]
    )
    extrema = np.array([lo.min(), hi.max(), spread[low].max(initial=0.0)], dtype=np.float64)
    return counts, extrema


def window_moments(actual, predicted):
    return np.stack([e.error_moments(predicted[cut] - actual[cut], (0, 1)) for cut in WINDOWS.values()])


def response_moments(actual, predicted, actual_base, predicted_base):
    physical = actual - actual_base
    modeled = predicted - predicted_base
    error = modeled - physical
    values = (physical, modeled, error, abs(physical), abs(modeled), abs(error))
    return np.stack([np.stack([v[cut].sum(axis=(0, 1)) for v in values], axis=-1) for cut in WINDOWS.values()])


def layer_packet(actual, predicted):
    dry, truth = predicted == 0, actual == 0
    return (
        window_moments(actual, predicted),
        np.stack([dry[cut].sum(axis=(0, 1)) for cut in WINDOWS.values()]),
        np.stack([(dry[cut] != truth[cut]).sum(axis=(0, 1)) for cut in WINDOWS.values()]),
    )


def node_packet(teacher, pred):
    actual, selected = node_class(teacher), node_class(pred.mc)
    pair = 3 * actual + selected
    cases, near, node_prompt, node_teacher_prompt, bounds, shapes, extrema = [], [], [], [], [], [], []
    for cut in WINDOWS.values():
        category = pair[cut]
        cases.append(np.stack([(category == k).sum(axis=(0, 1)) for k in range(9)], axis=-1).reshape(11, 3, 3))
        near.append(
            np.stack(
                [((v[cut] > b.day.WILT) & (v[cut] <= b.day.WILT + 1e-8)).sum(axis=(0, 1)) for v in (teacher, pred.mc)],
                axis=-1,
            )
        )
        node_prompt.append(((pred.node_wet[cut] > 0) != (selected[cut] == 2)).sum(axis=(0, 1)))
        node_teacher_prompt.append(((pred.node_wet[cut] > 0) != (actual[cut] == 2)).sum(axis=(0, 1)))
        bounds.append(
            np.stack(
                ((pred.mc[cut] <= 0).sum(axis=(0, 1)), (pred.mc[cut] > b.day.SATURATION).sum(axis=(0, 1))), axis=-1
            )
        )
        count, extreme = node_shape(pred.mc[cut])
        shapes.append(count)
        extrema.append(extreme)
    return dict(
        node=window_moments(teacher, pred.mc),
        node_z=window_moments(
            np.arcsinh((teacher - b.day.WILT) / b.day.INTERVAL), np.arcsinh((pred.mc - b.day.WILT) / b.day.INTERVAL)
        ),
        node_classes=np.stack(cases),
        node_near=np.stack(near),
        node_prompt_mismatch=np.stack(node_prompt),
        node_teacher_prompt=np.stack(node_teacher_prompt),
        node_bound_counts=np.stack(bounds),
        node_shape_counts=np.stack(shapes),
        node_shape_extrema=np.stack(extrema),
    )


def packet(target, teacher_nodes, pred, entry, memory, linked, base=None, base_target=None, base_nodes=None):
    """Save compact whole-window moments and daily carried state, not every half-hour node."""
    raw = e.packet(target, water_output(pred, linked))
    raw.update(node_packet(teacher_nodes, pred))
    for name, profile in (("diagnostic", pred.profile), ("direct", pred.direct)):
        raw[name], raw[name + "_zero"], raw[name + "_switch"] = layer_packet(target.profile, profile)
    raw["profile_cross"], raw["cross_direct_zero"], raw["cross_switch"] = layer_packet(pred.profile, pred.direct)
    raw.update(
        diagnostic_end=pred.profile[:, -1],
        direct_end=pred.direct[:, -1],
        entry_mc=entry.mc,
        entry_roots=entry.roots,
        entry_h=entry.h,
        memory_end=memory,
    )
    raw["hints"] = np.array(
        [
            [
                ((pred.gate[cut] > 0) != (pred.h[cut] > e.GATE)).sum(),
                ((pred.gate[cut] > 0) != (target.h[cut] > e.GATE)).sum(),
                ((pred.wet[cut] > 0) != (pred.direct[cut] > 0)).sum(),
            ]
            for cut in WINDOWS.values()
        ],
        dtype=np.int64,
    )
    if base is not None:
        raw["node_response"] = response_moments(teacher_nodes, pred.mc, base_nodes, base["mc"])
        raw["node_z_response"] = response_moments(
            np.arcsinh((teacher_nodes - b.day.WILT) / b.day.INTERVAL),
            np.arcsinh((pred.mc - b.day.WILT) / b.day.INTERVAL),
            np.arcsinh((base_nodes - b.day.WILT) / b.day.INTERVAL),
            np.arcsinh((base["mc"] - b.day.WILT) / b.day.INTERVAL),
        )
        for name, values in (("diagnostic", pred.profile), ("direct", pred.direct)):
            raw[name + "_response"] = response_moments(target.profile, values, base_target.profile, base[name])
    return raw


def validate_prediction(
    pred, entry, memory, first_state, first, reconstructed, initial, teacher, plant, reset, linked, condition
):
    n = len(plant)
    sizes = dict(
        mc=(n, 48, 11),
        roots=(n, 11),
        h=(n, 48),
        growth=(n, 48),
        profile=(n, 48, 11),
        direct=(n, 48, 11),
        wet=(n, 48, 11),
        amount=(n, 48, 11),
        node_wet=(n, 48, 11),
        amplitude=(n, 48, 11),
        gate=(n, 48),
    )
    for name, shape in sizes.items():
        value = getattr(pred, name)
        require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(), ("B13b", name))
    require((pred.amount >= 0).all() and (pred.amount <= 1).all(), "B13b amplitude")
    np.testing.assert_array_equal(pred.direct, np.where(pred.wet > 0, pred.amount, 0.0))
    require(
        reconstructed.shape == pred.profile.shape
        and reconstructed.dtype == pred.profile.dtype
        and np.isfinite(reconstructed).all(),
        "B13b diagnostic shape",
    )
    maximum = float(abs(reconstructed - pred.profile).max())
    require(maximum <= PROFILE_ATOL, ("B13b independent node diagnostic", maximum))
    np.testing.assert_array_equal(reconstructed > 0, pred.profile > 0)
    np.testing.assert_array_equal(reconstructed == 1, pred.profile == 1)
    annual = plant[:, -1] > 0
    np.testing.assert_array_equal(annual, np.arange(n) % 365 == 0)
    expected = teacher if condition == "day" else e.previous(water_state(initial), water_output(pred, linked))
    for a, z in zip(water_state(entry), expected, strict=True):
        np.testing.assert_array_equal(a, z)
    require(
        memory.shape == entry.memory.shape == (n, b.HIDDEN)
        and memory.dtype == np.float64
        and entry.memory.dtype == np.float64
        and np.isfinite(memory).all(),
        "B13b memory shape",
    )
    np.testing.assert_array_equal(initial.memory, np.zeros(b.HIDDEN))
    np.testing.assert_array_equal(entry.memory, expected_memory(initial, memory))
    entering = e.State(entry.mc, np.where(annual[:, None], reset, entry.roots), entry.h)
    proof = e.verify_rollout(
        water_output(pred, linked),
        entering,
        water_output(first, linked),
        water_state(initial),
        teacher,
        annual,
        reset,
        condition == "day",
        condition == "day",
    )
    first_max = 0.0
    first_elements = 0
    for name, values, one in zip(b.Output._fields, pred, first, strict=True):
        require(values[0].shape == one.shape, "B13b first shape")
        first_max = max(first_max, float(abs(values[0] - one).max()))
        first_elements += int(one.size)
        if name in ("profile", "direct"):
            np.testing.assert_array_equal(values[0] > 0, one > 0)
            np.testing.assert_array_equal(values[0] == 1, one == 1)
        if name == "mc":
            np.testing.assert_array_equal(node_class(values[0]), node_class(one))
        if name in ("wet", "node_wet", "gate"):
            np.testing.assert_array_equal(values[0] > 0, one > 0)
    require(first_max <= PROFILE_ATOL, "B13b first full output")
    np.testing.assert_allclose(memory[0], first_state.memory, atol=PROFILE_ATOL, rtol=0)
    proof.update(
        diagnostic=dict(max_abs=maximum, elements=int(pred.profile.size), support_mismatch=0, full_mismatch=0),
        first_full=dict(max_abs=first_max, elements=first_elements),
        memory=dict(
            entry_sha=array_sha(entry.memory),
            end_sha=array_sha(memory),
            elements=int(memory.size),
            transitions=n - 1,
            zero_initial=True,
        ),
    )
    return proof


def site_run(p, norm, dz, payload, node_maps, index, folder, linked, encoder, free, day, one, profile_check):
    code, encode_time = encoder(p, norm, payload["weather"])
    first_code = jax.tree.map(lambda v: v[0], code)
    initial = initial_state(payload)
    reset = payload["reset"]
    attempts = {k: {} for k in CONDITIONS}
    for condition in CONDITIONS:
        base = base_target = base_nodes = None
        for i, arm in enumerate(b.ARMS):
            cpu, wall = process_time(), perf_counter()
            try:
                target = e.site_target(payload, i)
                teacher_nodes = np.asarray(node_maps[index, i])
                require(
                    teacher_nodes.shape == (e.DAYS, 48, 11)
                    and teacher_nodes.dtype == np.float64
                    and np.isfinite(teacher_nodes).all(),
                    "B13a loaded teacher nodes",
                )
                np.testing.assert_allclose(teacher_nodes[:, -1], target.mc, atol=1e-8, rtol=0)
                teacher = e.previous(water_state(initial), target)
                plant = payload["plant"][i]
                first_result, single_time = one(p, dz, first_code, plant[0], initial, reset, linked)
                first_state, first = jax.device_get(first_result)
                if condition == "free":
                    result, timing = free(p, dz, code, plant, initial, reset, linked)
                else:
                    result, timing = day(p, dz, code, plant, teacher, initial.memory, reset, linked)
                pred, entry, memory = jax.device_get(result)
                del result
                recovered, check_time = profile_check(pred.mc, dz)
                reconstructed = np.asarray(jax.device_get(recovered))
                proof = validate_prediction(
                    pred,
                    entry,
                    memory,
                    first_state,
                    first,
                    reconstructed,
                    initial,
                    teacher,
                    plant,
                    reset,
                    linked,
                    condition,
                )
                raw = packet(target, teacher_nodes, pred, entry, memory, linked, base, base_target, base_nodes)
                receipt = e.save_payload(folder / (condition + "-" + arm + ".npz"), raw)
                if arm == "base":
                    base = dict(mc=pred.mc, diagnostic=pred.profile, direct=pred.direct)
                    base_target, base_nodes = target, teacher_nodes
                attempts[condition][arm] = dict(
                    status="ok",
                    raw=receipt,
                    checks=proof,
                    execution=timing,
                    single=single_time,
                    diagnostic=check_time,
                    cpu_s=process_time() - cpu,
                    wall_s=perf_counter() - wall,
                )
                del pred, raw, entry, memory, reconstructed, recovered
            except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
                attempts[condition][arm] = dict(
                    status="failed", reason=repr(exc), cpu_s=process_time() - cpu, wall_s=perf_counter() - wall
                )
                print("failed", folder.name, condition, arm, repr(exc), flush=True)
    return dict(conditions=attempts, encode=encode_time)


def source_files():
    from . import bridge_nodes_fit as fit

    return tuple(dict.fromkeys((*e.source_files(), *nodes.SOURCES, *fit.SOURCES, "bridge_nodes_eval")))


def sealed(folder):
    marker = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", marker["run"])
    require(r["protocol"] == b.PROTOCOL == sha(b.PLAN) and r["source"] == scripts(source_files()), "B13b source")
    require(
        r["mode"] in MODES
        and r["seed"] in SEEDS
        and tuple(r["arms"]) == b.ARMS
        and tuple(r["conditions"]) == CONDITIONS
        and r["sites"] == list(r["receipts"])
        and len(r["sites"]) == (1 if r["pilot"] else 58),
        "B13b evaluation identity",
    )
    require(
        marker
        == dict(
            run=marker["run"],
            sites=len(r["sites"]),
            attempts=len(r["sites"]) * len(CONDITIONS) * len(b.ARMS),
            successes=r["successes"],
            failures=r["failures"],
        )
        and r["successes"] + r["failures"] == marker["attempts"],
        "B13b attempt denominator",
    )
    return r, marker["run"]


def run(args):
    from . import bridge_nodes_fit as fit

    cpu, start = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B13b runtime")
    expected = args.root / b.BASE / ("trial" if args.pilot else "eval") / args.mode / str(args.seed)
    require(args.output.resolve() == expected.resolve(), "B13b output path")
    archive_path = args.root / archive.BASE / "archive"
    physical, digest = archive.sealed(archive_path)
    node_record, node_digest, records = nodes.sealed(args.root)
    require(
        node_record["archive"] == digest
        and node_record["runtime"] == physical["runtime"] == ident
        and node_record["sites"] == physical["sites"]
        and tuple(node_record["arms"]) == tuple(physical["arms"]) == b.ARMS
        and node_record["summary"]["entries"] == 290
        and node_record["summary"]["incompatible"] == 0,
        "B13b source node archive",
    )
    meta, fit_digest, p = fit.verified(args.root, args.mode, args.seed)
    require(
        meta["nodes"] == node_digest and meta["archive"] == digest and meta["runtime"] == ident,
        "B13b checkpoint ancestry",
    )
    dz = np.asarray(meta["dz"], dtype=np.float64)
    require(dz.shape == (11,) and dz[0] == 0 and (dz[1:] > 0).all(), "B13b trained grid")
    p, norm, dz = jax.device_put((p, b.day.normalization(physical), dz))
    maps = archive.arrays(archive_path, physical)
    for value in maps.values():
        archive.close_mapping(value)
    node_maps = nodes.arrays(args.root, node_record, records)
    stamps = {
        file: file.stat().st_mtime_ns
        for folder in (archive_path, args.root / b.BASE / "capture")
        for file in folder.rglob("*.npy")
    }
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
        nodes=node_digest,
        dz=meta["dz"],
        checkpoint=dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
        sites=sites,
        arms=list(b.ARMS),
        conditions=list(CONDITIONS),
        builds=builds,
        successes=0,
        failures=0,
        receipts={},
    )
    encoder = e.Kernel(b.net.encode, "weather", builds)
    free = e.Kernel(rollout_free, "free", builds)
    day = e.Kernel(rollout_day, "day", builds)
    one = e.Kernel(b.decode, "single", builds)
    check = e.Kernel(independent_profile, "independent_profile", builds)
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        for site in sites:
            c, t = process_time(), perf_counter()
            index = physical["sites"].index(site)
            folder = args.output / site
            folder.mkdir()
            ref = physical["receipts"][site]
            try:
                payload = e.read_site(archive_path, physical, index)
                result = site_run(
                    p,
                    norm,
                    dz,
                    payload,
                    node_maps,
                    index,
                    folder,
                    args.mode == "linked",
                    encoder,
                    free,
                    day,
                    one,
                    check,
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
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
            )
            for condition in CONDITIONS:
                require(tuple(ticket["conditions"][condition]) == b.ARMS, "B13b arm roster")
                for a in ticket["conditions"][condition].values():
                    record["successes" if a["status"] == "ok" else "failures"] += 1
            write(folder / "site.json", ticket)
            record["receipts"][site] = sha(folder / "site.json")
            memory = proc.memory_info()
            record.update(
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - start,
                peak_mib=memory.peak_wset / 2**20,
                peak_private_mib=memory.peak_pagefile / 2**20,
            )
            require(proc.cpu_affinity() == [args.cpu], "B13b CPU affinity")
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
        fit_path = args.root / b.BASE / "fit" / args.mode / str(args.seed)
        require(
            scripts(source_files()) == record["source"]
            and sha(fit_path / "run.json") == fit_digest
            and sha(archive_path / "run.json") == digest
            and sha(args.root / b.BASE / "archive" / "run.json") == node_digest
            and all(p.stat().st_mtime_ns == time for p, time in stamps.items()),
            "B13b source changed",
        )
        write(
            args.output / "complete.json",
            dict(
                run=sha(args.output / "run.json"),
                sites=len(sites),
                attempts=len(sites) * len(CONDITIONS) * len(b.ARMS),
                successes=record["successes"],
                failures=record["failures"],
            ),
        )
        print("complete", sealed(args.output)[1], record["cpu_s"], record["peak_private_mib"], flush=True)
    finally:
        for value in node_maps.values():
            archive.close_mapping(value)


if __name__ == "__main__":
    run(cli)
