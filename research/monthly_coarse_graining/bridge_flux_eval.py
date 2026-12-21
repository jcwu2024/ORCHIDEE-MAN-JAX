"""B14b conditional water trajectories with independent uptake and increment checks."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
MODES = ("aux", "coupled")
SEEDS = (43, 71)
CONDITIONS = ("day", "free")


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

from . import bridge_flux as b
from . import bridge_flux_archive as flux
from . import bridge_flux_cache as labels
from . import bridge_nodes_eval as parent
from .compact_audit import array_sha, read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

e, archive, nodes = parent.e, parent.archive, parent.nodes
require = e.require
WINDOWS = e.WINDOWS
ATOL = 1e-8
WILT, SATURATION = parent.b.day.WILT, parent.b.day.SATURATION
SCALE = np.array([0.015, 0.03, 0.04, 0.06, 0.08, 0.10, 0.10, 0.09, 0.08, 0.07, 0.04])
FLOW_NAMES = ("q_star", "q_actual", "n_star", "n_actual", "u", "u_total")
CORRECTION_NAMES = ("q_correction", "candidate_correction", "state_correction")
SIZES = {name: (1 if name in ("n_star", "n_actual", "u_total") else 11) for name in (*FLOW_NAMES, *CORRECTION_NAMES)}
STAT_FIELDS = (
    "physical_sum",
    "predicted_sum",
    "error_sum",
    "physical_abs",
    "predicted_abs",
    "error_abs",
    "error_square",
    "daily_physical_abs",
    "daily_predicted_abs",
    "daily_error_abs",
    "daily_error_square",
    "prefix_max_abs",
    "daily_prefix_max_abs",
    "physical_min",
    "physical_max",
    "predicted_min",
    "predicted_max",
)
GAIN_BINS = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
MODEL_LAYER_EVENTS = ("clip_low", "clip_high", "masked", "negative_u", "zero_u", "gain_low", "gain_high", "q_saturated")
MODEL_COLUMN_EVENTS = (
    "fallback",
    "anchor_low",
    "candidate_low",
    "actual_low",
    "no_supply",
    "negative_demand",
    "demand_saturated",
)
LAYER_EVENTS = (*MODEL_LAYER_EVENTS, "source_negative_u", "source_zero_u", "uptake_support_switch", "uptake_sign_flip")
COLUMN_EVENTS = (
    *MODEL_COLUMN_EVENTS,
    "source_no_take",
    "no_take",
    "source_negative_total",
    "negative_total",
    "take_support_switch",
    "take_sign_flip",
)


class Morning(NamedTuple):
    mc: object
    roots: object
    h: object
    us: object


def initial_state(payload, us):
    return b.State(*parent.initial_state(payload), us[0])


def teacher_state(initial, target, us):
    water = e.previous(parent.water_state(initial), target)
    compare(water.h, us.sum(-1), "authenticated teacher morning us")
    np.testing.assert_array_equal(water.h > flux.GATE, us.sum(-1) > flux.GATE)
    return Morning(*water, us)


def rollout_free(p, dz, code, plant, initial, reset, coupled):
    def daily(old, rows):
        new, pred = b.decode(p, dz, *rows, old, reset, coupled)
        return new, (pred, old, new.memory, new.us)

    return jax.lax.scan(daily, initial, (code, plant))[1]


def rollout_day(p, dz, code, plant, teacher, memory, reset, coupled):
    def daily(previous_memory, rows):
        code_day, plant_day, known = rows
        old = b.State(known.mc, known.roots, known.h, previous_memory, known.us)
        new, pred = b.decode(p, dz, code_day, plant_day, old, reset, coupled)
        return new.memory, (pred, old, new.memory, new.us)

    return jax.lax.scan(daily, memory, (code, plant, teacher))[1]


def independent_profile(mc, dz):
    """The diagnostic is applied in the single-row shape used by the daily flux scan."""
    return jax.lax.map(lambda row: parent.diagnostic.profile(row, dz), mc.reshape(-1, 11)).reshape(mc.shape)


def previous_steps(morning, after):
    """Step entries in either control; day zero and every daily seam are supplied explicitly."""
    values = np.empty_like(after)
    values[:, 0] = morning
    values[:, 1:] = after[:, :-1]
    return values


def thickness(dz):
    dz = np.asarray(dz)
    width = (dz + np.r_[dz[1:], 0.0]) / 2
    require(dz.shape == (11,) and dz[0] == 0 and (width > 0).all(), "B14b source grid")
    return width


def effective_q(width, nodes, morning, uptake):
    storage = nodes * width
    return storage - previous_steps(morning * width, storage) + uptake


def columns(q_star, q_actual, uptake):
    return dict(
        q_star=q_star,
        q_actual=q_actual,
        n_star=q_star.sum(-1, keepdims=True),
        n_actual=q_actual.sum(-1, keepdims=True),
        u=uptake,
        u_total=uptake.sum(-1, keepdims=True),
    )


def source_values(target, teacher_nodes, uptake, initial, width):
    require(teacher_nodes.shape == uptake.shape == (len(target.h), 48, 11), "B14b source labels")
    require(
        teacher_nodes.dtype == uptake.dtype == np.float64
        and np.isfinite(teacher_nodes).all()
        and np.isfinite(uptake).all(),
        "B14b label precision",
    )
    np.testing.assert_allclose(teacher_nodes[:, -1], target.mc, atol=ATOL, rtol=0)
    np.testing.assert_array_equal(uptake[..., 0], 0.0)
    h_old = previous_steps(e.previous(parent.water_state(initial), target).h, target.h)
    np.testing.assert_array_equal(uptake[h_old <= flux.GATE], 0.0)
    teacher_entry = np.vstack((initial.mc, teacher_nodes[:-1, -1]))
    q = effective_q(width, teacher_nodes, teacher_entry, uptake)
    return columns(q, q, uptake)


def compare(actual, reconstructed, name, *, atol=ATOL):
    maximum = flux.max_abs(actual, reconstructed)
    require(maximum <= atol, ("B14b", name, maximum))
    return dict(max_abs=maximum, elements=int(np.asarray(actual).size))


def replay_components(profile, entry_roots, reset, end_roots, annual):
    # root_steps accepts prior day endpoints, so shift the actual morning root
    # entries to that convention. This also works for teacher-forced mornings.
    prior = np.vstack((entry_roots[1:], end_roots[-1]))
    return flux.root_steps(profile, entry_roots[0], reset, prior, annual)


def flux_controls(pred, entry, end_us, initial, teacher, plant, reset, width, coupled, condition):
    water = pred.water
    n = len(plant)
    for name in b.Output._fields[1:]:
        value = getattr(pred, name)
        size = (n, 48) if name == "demand" else (n, 48, 11)
        require(value.shape == size and value.dtype == np.float64 and np.isfinite(value).all(), ("B14b", name))
    for value in (entry.us, end_us, teacher.us):
        require(
            value.shape == (n, 11)
            and value.dtype == np.float64
            and np.isfinite(value).all()
            and (value >= 0).all()
            and (value <= 1).all(),
            "B14b us state",
        )
        np.testing.assert_array_equal(value[:, 0], 0.0)
    expected = teacher.us if condition == "day" else np.vstack((initial.us, end_us[:-1]))
    np.testing.assert_array_equal(entry.us, expected)
    np.testing.assert_array_equal(entry.us[0], initial.us)
    annual = plant[:, -1] > 0
    roots, us, h, growth = replay_components(water.profile, entry.roots, reset, water.roots, annual)
    proof = {
        "roots": compare(water.roots, roots, "flux root replay"),
        "h": compare(water.h, h, "flux supply replay"),
        "growth": compare(water.growth, growth, "flux growth replay"),
        "end_us": compare(end_us, us[:, -1], "end us"),
        "entry_h": compare(entry.h, entry.us.sum(-1), "entry us sum"),
    }
    np.testing.assert_array_equal(roots > 0, water.roots > 0)
    np.testing.assert_array_equal(us[:, -1] > 0, end_us > 0)
    np.testing.assert_array_equal(growth > 0, water.growth > 0)
    np.testing.assert_array_equal(h > flux.GATE, water.h > flux.GATE)
    previous_us = previous_steps(entry.us, us)
    h_old = previous_us.sum(-1)
    gate = h_old > flux.GATE
    np.testing.assert_array_equal(gate, previous_steps(entry.h, water.h) > flux.GATE)
    expected_u = np.where(
        gate[..., None], pred.demand[..., None] * (previous_us / np.where(gate, h_old, 1)[..., None]), 0.0
    )
    proof["uptake"] = compare(pred.uptake, expected_u, "signed root uptake")
    proof["day_first_u"] = compare(pred.uptake[:, 0], expected_u[:, 0], "daily first-step uptake")
    proof["year_first_u"] = compare(pred.uptake[annual, 0], expected_u[annual, 0], "annual first-step uptake")
    np.testing.assert_array_equal(pred.uptake > 0, expected_u > 0)
    np.testing.assert_array_equal(pred.uptake < 0, expected_u < 0)
    np.testing.assert_array_equal(pred.uptake[..., 0], 0.0)
    np.testing.assert_array_equal(pred.uptake[~gate], 0.0)
    proof["uptake_total"] = compare(pred.uptake.sum(-1), np.where(gate, pred.demand, 0.0), "uptake distribution total")
    require(
        (abs(pred.q) <= SCALE * np.sinh(6) + ATOL).all()
        and (abs(pred.demand) <= 0.8).all()
        and (pred.gain >= 0).all()
        and (pred.gain <= 1).all(),
        "B14b proposal ranges",
    )
    old_mc = previous_steps(entry.mc, water.mc)
    proposed = (1 - pred.gain) * pred.anchor + pred.gain * (old_mc + (pred.q - expected_u) / width)
    positive = water.node_wet > 0
    any_positive = positive.any(-1, keepdims=True)
    candidate = np.where(any_positive, np.where(positive, np.clip(proposed, WILT, SATURATION), WILT), pred.anchor)
    proof["candidate"] = compare(pred.candidate, candidate, "independent flux mixture")
    np.testing.assert_array_equal(parent.node_class(pred.candidate), parent.node_class(candidate))
    np.testing.assert_array_equal(water.mc, pred.candidate if coupled else pred.anchor)
    np.testing.assert_array_equal(pred.candidate[~any_positive[..., 0]], pred.anchor[~any_positive[..., 0]])
    q_actual = effective_q(width, water.mc, entry.mc, pred.uptake)
    # The telescoping law is checked in daily amount coordinates, also when the
    # morning is teacher-forced and does not equal the prior forecast endpoint.
    daily_q = q_actual.sum(1)
    proof["daily_increment"] = compare(
        daily_q, (water.mc[:, -1] - entry.mc) * width + pred.uptake.sum(1), "daily effective water update"
    )
    proof["us_seams"] = dict(
        days=n,
        transitions=n - 1,
        year_resets=int(annual.sum()),
        entry_sha=array_sha(entry.us),
        end_sha=array_sha(end_us),
        first_sha=array_sha(initial.us),
        gates=int(gate.sum()),
        no_supply=int((~gate).sum()),
        support_mismatch=0,
    )
    fields = columns(pred.q, q_actual, pred.uptake)
    fields.update(
        q_correction=q_actual - pred.q,
        candidate_correction=(pred.candidate - pred.anchor) * width,
        state_correction=(water.mc - pred.anchor) * width,
    )
    layer_flags = (
        any_positive & positive & (proposed < WILT),
        any_positive & positive & (proposed > SATURATION),
        any_positive & ~positive,
        pred.uptake < 0,
        pred.uptake == 0,
        pred.gain <= 0.01,
        pred.gain >= 0.99,
        abs(pred.q) >= 0.99 * SCALE * np.sinh(6),
    )
    col_flags = (
        ~any_positive[..., 0],
        (pred.anchor < WILT).all(-1),
        (pred.candidate < WILT).all(-1),
        (water.mc < WILT).all(-1),
        ~gate,
        pred.demand < 0,
        abs(pred.demand) >= 0.99 * 0.8,
    )
    diagnostic = dict(
        layer_events=np.stack([np.stack([v[cut].sum((0, 1)) for v in layer_flags], -1) for cut in WINDOWS.values()]),
        column_events=np.array([[v[cut].sum() for v in col_flags] for cut in WINDOWS.values()], dtype=np.int64),
        gain_hist=np.stack(
            [
                np.stack([np.histogram(pred.gain[cut, :, j], GAIN_BINS)[0] for j in range(11)])
                for cut in WINDOWS.values()
            ]
        ),
        gain_stats=np.stack(
            [
                np.stack((pred.gain[cut].sum((0, 1)), pred.gain[cut].min((0, 1)), pred.gain[cut].max((0, 1))), -1)
                for cut in WINDOWS.values()
            ]
        ),
    )
    return proof, fields, diagnostic


def validate_prediction(
    pred,
    entry,
    memory,
    end_us,
    first_state,
    first,
    reconstructed,
    initial,
    teacher,
    plant,
    reset,
    width,
    coupled,
    condition,
):
    proof = parent.validate_prediction(
        pred.water,
        entry,
        memory,
        first_state,
        first.water,
        reconstructed,
        initial,
        parent.water_state(teacher),
        plant,
        reset,
        True,
        condition,
    )
    controls, fields, diagnostic = flux_controls(
        pred, entry, end_us, initial, teacher, plant, reset, width, coupled, condition
    )
    controls["first_us"] = compare(end_us[0], first_state.us, "first single day us")
    np.testing.assert_array_equal(end_us[0] > 0, first_state.us > 0)
    first_controls = {}
    for name in b.Output._fields[1:]:
        current, single = getattr(pred, name)[0], getattr(first, name)
        first_controls[name] = compare(current, single, "first single day " + name)
        if name in ("candidate", "anchor"):
            np.testing.assert_array_equal(parent.node_class(current), parent.node_class(single))
        if name == "uptake":
            np.testing.assert_array_equal(np.sign(current), np.sign(single))
    proof["flux"] = dict(**controls, first=first_controls)
    return proof, fields, diagnostic


def statistics(physical, predicted):
    """Signed, absolute, daily, and within-window cumulative errors in mm."""
    result = []
    for cut in WINDOWS.values():
        a, v = physical[cut], predicted[cut]
        error = v - a
        da, dv, de = a.sum(1), v.sum(1), error.sum(1)
        cumulative = error.reshape(-1, error.shape[-1]).cumsum(0)
        result.append(
            np.stack(
                (
                    a.sum((0, 1)),
                    v.sum((0, 1)),
                    error.sum((0, 1)),
                    abs(a).sum((0, 1)),
                    abs(v).sum((0, 1)),
                    abs(error).sum((0, 1)),
                    np.square(error).sum((0, 1)),
                    abs(da).sum(0),
                    abs(dv).sum(0),
                    abs(de).sum(0),
                    np.square(de).sum(0),
                    abs(cumulative).max(0),
                    abs(de.cumsum(0)).max(0),
                    a.min((0, 1)),
                    a.max((0, 1)),
                    v.min((0, 1)),
                    v.max((0, 1)),
                ),
                -1,
            )
        )
    return np.stack(result)


def flux_packet(physical, predicted, entry, end_us, diagnostic, base_physical=None, base_predicted=None):
    raw = dict(entry_us=entry.us, end_us=end_us, **diagnostic)
    a, v = physical["u"], predicted["u"]
    at, vt = physical["u_total"][..., 0], predicted["u_total"][..., 0]
    layer_flags = (a < 0, a == 0, (a != 0) != (v != 0), ((a < 0) & (v > 0)) | ((a > 0) & (v < 0)))
    column_flags = (
        at == 0,
        vt == 0,
        at < 0,
        vt < 0,
        (at != 0) != (vt != 0),
        ((at < 0) & (vt > 0)) | ((at > 0) & (vt < 0)),
    )
    raw["layer_events"] = np.concatenate(
        (
            raw["layer_events"],
            np.stack([np.stack([flag[cut].sum((0, 1)) for flag in layer_flags], -1) for cut in WINDOWS.values()]),
        ),
        axis=-1,
    )
    raw["column_events"] = np.concatenate(
        (
            raw["column_events"],
            np.array([[flag[cut].sum() for flag in column_flags] for cut in WINDOWS.values()], dtype=np.int64),
        ),
        axis=-1,
    )
    for name in FLOW_NAMES:
        raw[name] = statistics(physical[name], predicted[name])
        if base_physical is not None:
            raw[name + "_response"] = statistics(
                physical[name] - base_physical[name], predicted[name] - base_predicted[name]
            )
    for name in CORRECTION_NAMES:
        raw[name] = statistics(np.zeros_like(predicted[name]), predicted[name])
    for name in ("q_star", "q_actual", "u"):
        raw["daily_" + name] = predicted[name].sum(1)
    return raw


def source_files():
    from . import bridge_flux_fit as fit

    return tuple(dict.fromkeys((*parent.source_files(), *flux.SOURCES, *fit.SOURCES, "bridge_flux_eval")))


def sealed(folder):
    marker = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", marker["run"])
    require(
        r["protocol"] == b.PROTOCOL == sha(b.PLAN) and r["source"] == scripts(source_files()), "B14b evaluation source"
    )
    require(
        r["mode"] in MODES
        and r["seed"] in SEEDS
        and tuple(r["arms"]) == b.ARMS
        and tuple(r["conditions"]) == CONDITIONS
        and r["sites"] == list(r["receipts"])
        and len(r["sites"]) == (1 if r["pilot"] else 58),
        "B14b evaluation identity",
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
        "B14b attempt denominator",
    )
    return r, marker["run"]


def site_run(
    p, norm, dz, payload, node_maps, label_maps, index, folder, coupled, encoder, free, day, one, profile_check
):
    width = thickness(dz)
    code, encode_time = encoder(p, norm, payload["weather"])
    first_code = jax.tree.map(lambda v: v[0], code)
    reset = payload["reset"]
    restarts = label_maps["us"][index, :, 0]
    np.testing.assert_array_equal(restarts, np.broadcast_to(restarts[0], restarts.shape))
    attempts = {k: {} for k in CONDITIONS}
    for condition in CONDITIONS:
        base = base_target = base_nodes = base_physical = base_predicted = None
        for i, arm in enumerate(b.ARMS):
            cpu, wall = process_time(), perf_counter()
            try:
                target = e.site_target(payload, i)
                teacher_nodes = np.asarray(node_maps[index, i])
                teacher_u, teacher_us = (np.asarray(label_maps[k][index, i]) for k in ("u", "us"))
                initial = initial_state(payload, teacher_us)
                teacher = teacher_state(initial, target, teacher_us)
                physical = source_values(target, teacher_nodes, teacher_u, initial, width)
                plant = payload["plant"][i]
                first_result, single_time = one(p, dz, first_code, plant[0], initial, reset, coupled)
                first_state, first = jax.device_get(first_result)
                if condition == "free":
                    result, timing = free(p, dz, code, plant, initial, reset, coupled)
                else:
                    result, timing = day(p, dz, code, plant, teacher, initial.memory, reset, coupled)
                pred, entry, memory, end_us = jax.device_get(result)
                del result
                recovered, check_time = profile_check(pred.water.mc, dz)
                reconstructed = np.asarray(jax.device_get(recovered))
                proof, predicted, diagnostic = validate_prediction(
                    pred,
                    entry,
                    memory,
                    end_us,
                    first_state,
                    first,
                    reconstructed,
                    initial,
                    teacher,
                    plant,
                    reset,
                    width,
                    coupled,
                    condition,
                )
                raw = parent.packet(
                    target, teacher_nodes, pred.water, entry, memory, True, base, base_target, base_nodes
                )
                flux_raw = flux_packet(physical, predicted, entry, end_us, diagnostic, base_physical, base_predicted)
                receipt = e.save_payload(folder / (condition + "-" + arm + ".npz"), raw)
                flux_receipt = e.save_payload(folder / (condition + "-" + arm + "-flux.npz"), flux_raw)
                if arm == "base":
                    base = dict(mc=pred.water.mc, diagnostic=pred.water.profile, direct=pred.water.direct)
                    base_target, base_nodes, base_physical, base_predicted = (
                        target,
                        teacher_nodes,
                        physical,
                        {k: predicted[k] for k in FLOW_NAMES},
                    )
                attempts[condition][arm] = dict(
                    status="ok",
                    raw=receipt,
                    flux_raw=flux_receipt,
                    checks=proof,
                    execution=timing,
                    single=single_time,
                    diagnostic=check_time,
                    cpu_s=process_time() - cpu,
                    wall_s=perf_counter() - wall,
                )
                del pred, raw, flux_raw, entry, memory, end_us, reconstructed, recovered, physical, predicted
            except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
                attempts[condition][arm] = dict(
                    status="failed", reason=repr(exc), cpu_s=process_time() - cpu, wall_s=perf_counter() - wall
                )
                print("failed", folder.name, condition, arm, repr(exc), flush=True)
    return dict(conditions=attempts, encode=encode_time)


def sources(root, ident):
    archive_path = root / archive.BASE / "archive"
    physical, digest = archive.sealed(archive_path)
    node_record, node_digest, records = nodes.sealed(root)
    flux_record, flux_digest = flux.sealed(root)
    label_record, label_digest = labels.sealed(root)
    require(
        node_record["archive"] == digest
        and node_record["runtime"] == physical["runtime"] == ident
        and node_record["sites"] == physical["sites"]
        and tuple(node_record["arms"]) == tuple(physical["arms"]) == b.ARMS
        and node_record["summary"]["entries"] == 290
        and node_record["summary"]["incompatible"] == 0
        and flux_record["sources"]["soil"] == digest
        and flux_record["sources"]["nodes"] == node_digest
        and label_record["archive"] == flux_digest
        and label_record["sources"] == flux_record["sources"]
        and label_record["runtime"] == ident
        and label_record["sites"] == physical["sites"]
        and tuple(label_record["arms"]) == b.ARMS,
        "B14b physical source identity",
    )
    return archive_path, physical, digest, node_record, node_digest, records, flux_digest, label_record, label_digest


def run(args):
    from . import bridge_flux_fit as fit
    from . import bridge_nodes_fit as parent_fit

    cpu, start = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    parent.trace.batch_parents.check_runtime(args, ids)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B14b evaluation runtime")
    expected = args.root / b.BASE / ("trial" if args.pilot else "eval") / args.mode / str(args.seed)
    require(args.output.resolve() == expected.resolve(), "B14b evaluation output path")
    archive_path, physical, digest, node_record, node_digest, records, flux_digest, label_record, label_digest = (
        sources(args.root, ident)
    )
    meta, fit_digest, p = fit.verified(args.root, args.mode, args.seed)
    _, parent_digest = parent_fit.sealed(
        args.root / parent.b.BASE / "fit" / "linked" / str(args.seed), "linked", args.seed
    )
    require(
        meta["nodes"] == node_digest
        and meta["archive"] == digest
        and meta["runtime"] == ident
        and meta["labels"] == label_digest
        and meta["parent"] == parent_digest,
        "B14b checkpoint ancestry",
    )
    dz = np.asarray(meta["dz"], dtype=np.float64)
    thickness(dz)
    p, norm, dz = jax.device_put((p, parent.b.day.normalization(physical), dz))
    maps = archive.arrays(archive_path, physical)
    for value in maps.values():
        archive.close_mapping(value)
    node_maps = nodes.arrays(args.root, node_record, records)
    label_maps = labels.arrays(args.root, label_record)
    stamps = {
        file: file.stat().st_mtime_ns
        for folder in (archive_path, args.root / parent.b.BASE / "capture", args.root / b.BASE / "labels")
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
        flux=flux_digest,
        labels=label_digest,
        parent=parent_digest,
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
    encoder, free, day, one, check = (
        e.Kernel(fn, name, builds)
        for fn, name in (
            (b.encode, "weather"),
            (rollout_free, "free"),
            (rollout_day, "day"),
            (b.decode, "single"),
            (independent_profile, "independent_profile"),
        )
    )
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
                    label_maps,
                    index,
                    folder,
                    args.mode == "coupled",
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
                require(tuple(ticket["conditions"][condition]) == b.ARMS, "B14b arm roster")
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
            require(proc.cpu_affinity() == [args.cpu], "B14b CPU affinity")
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
            and sha(args.root / b.BASE / "fit" / args.mode / str(args.seed) / "run.json") == fit_digest
            and sha(archive_path / "run.json") == digest
            and sha(args.root / parent.b.BASE / "archive" / "run.json") == node_digest
            and sha(args.root / b.BASE / "archive" / "run.json") == flux_digest
            and sha(args.root / b.BASE / "labels" / "run.json") == label_digest
            and all(path.stat().st_mtime_ns == stamp for path, stamp in stamps.items()),
            "B14b source changed",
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
        for value in (*node_maps.values(), *label_maps.values()):
            archive.close_mapping(value)


if __name__ == "__main__":
    run(cli)
