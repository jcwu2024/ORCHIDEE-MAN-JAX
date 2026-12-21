"""B8b fixed-canopy rollouts, paired input controls and compact process traces."""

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
MODES = ("carry", "masked", "old")
CONDITIONS = {"day": (True, True), "water": (True, False), "root": (False, True), "free": (False, False)}
SEEDS = (43, 71)
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
DAYS = 2190
CUT = 1460
WINDOWS = {"early": slice(0, CUT), "late": slice(CUT, DAYS), "full": slice(0, DAYS)}
GATE = 1e-8
ATOL = 1e-10
PCENT = 0.8
PILOT_SITE = "021.0-111.0"
PROTOCOL = "ee0fe8058f9946644d3040fb1e15661c065e85fcbb6035670aa32e057f387d69"


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output", "cache"):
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
import jax.numpy as jnp
import numpy as np

from . import bridge_soil_day as day
from . import daily_boundary as net
from . import rooted_boundary


class State(NamedTuple):
    mc: object
    roots: object
    h: object


class Output(NamedTuple):
    h: object
    growth: object
    profile: object
    mc: object
    roots: object


class OldSample(NamedTuple):
    initial: object
    weather: object
    plant: object
    qair: object


def require(flag, message):
    if not flag:
        raise ValueError(message)


def select_output(pred):
    return Output(pred.h, pred.growth, pred.profile, pred.mc, pred.roots)


def previous(initial, output):
    """Align the previous physical or forecast end with this day's entry.

    Reset roots separately. Previous humidity and nodal water cross year
    boundaries through the same slots as every other day.
    """
    return State(
        np.vstack((initial.mc, output.mc[:-1])),
        np.vstack((initial.roots, output.roots[:-1])),
        np.r_[initial.h, output.h[:-1, -1]],
    )


def rollout(p, code, plant, initial, teacher, year, reset, carry, teacher_water, teacher_root):
    """All four modes execute the same daily map; only the two inputs switch."""

    def step(state, rows):
        met, canopy, truth, annual = rows
        mc = jnp.where(teacher_water, truth.mc, state.mc)
        roots = jnp.where(teacher_root, truth.roots, state.roots)
        h = jnp.where(teacher_root, truth.h, state.h)
        roots = jnp.where(annual, reset, roots)
        used = State(mc, roots, h)
        pred = select_output(day.decode(p, met, canopy, *used, carry))
        return State(pred.mc, pred.roots, pred.h[-1]), (pred, used)

    return jax.lax.scan(step, initial, (code, plant, teacher, year))[1]


def single(p, code, plant, initial, carry):
    return select_output(day.decode(p, code, plant, *initial, carry))


def old_rollout(p, norm, sample, reset, initial_h, year):
    y = rooted_boundary.prescribed(p, norm, sample, reset, initial_h, year)
    return Output(y.end.humrel, y.end.growth, y.end.shumdiag, y.moisture, y.roots)


def next_light(swdown):
    """Mask the emitting step if the following C3 interval receives shortwave."""
    swdown = np.asarray(swdown)
    require(
        swdown.ndim == 2 and swdown.shape[1] == 48 and np.isfinite(swdown).all() and (swdown >= 0).all(), "shortwave"
    )
    return np.r_[swdown.ravel()[1:] > GATE, False].reshape(swdown.shape)


def root_replay(roots, profile):
    """Independent, vectorized NumPy recurrence over 48 steps of each day."""
    roots = np.asarray(roots).copy()
    n = len(roots)
    require(roots.shape == (n, 11) and profile.shape == (n, 48, 11), "root replay operands")
    h, growth = np.empty((n, 48)), np.empty((n, 48))
    for i in range(48):
        moisture = profile[:, i]
        stress = np.clip(moisture / PCENT, 0, 1)
        stress[:, 0] = 0
        candidate = np.where(roots > 0, stress, 0)
        total = candidate.sum(axis=1, keepdims=True)
        roots = np.where(total > 0, candidate / np.where(total > 0, total, 1), roots)
        h[:, i] = (roots * stress).sum(axis=1)
        growth[:, i] = (roots * moisture).sum(axis=1)
    return roots, h, growth


def compare_output(a, b, *, exact=False):
    maximum, elements = 0.0, 0
    for name, x, y in zip(Output._fields, a, b, strict=True):
        require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), name)
        error = float(abs(x - y).max(initial=0))
        maximum = max(error, maximum)
        elements += x.size
        require(error <= (0 if exact else ATOL), (name, "output control", error))
        if name in ("roots", "profile", "growth"):
            require(np.array_equal(x > 0, y > 0), (name, "zero support disagreement"))
        if name == "h":
            require(np.array_equal(x > GATE, y > GATE), (name, "C3 gate disagreement"))
    return dict(elements=elements, max_abs=maximum)


def expected_entering(initial, teacher, pred, year, reset, water, roots):
    self_ = previous(initial, pred)
    return State(
        teacher.mc if water else self_.mc,
        np.where(year[:, None], reset, teacher.roots if roots else self_.roots),
        teacher.h if roots else self_.h,
    )


def validate_pred(pred, n, *, old=False):
    for name, values, shape in zip(
        Output._fields, pred, ((n, 48), (n, 48), (n, 48, 11), (n, 11), (n, 11)), strict=True
    ):
        require(
            values.shape == shape and values.dtype == np.float64 and np.isfinite(values).all(),
            (name, "shape or finite"),
        )
        max_allowed = 1 if name != "mc" or old else day.SATURATION
        require(values.min() >= -1e-12 and values.max() <= max_allowed + ATOL, (name, "range"))
        if name in ("roots", "profile"):
            require(values.min() >= 0, (name, "negative support"))
    np.testing.assert_allclose(pred.roots.sum(axis=1), 1, rtol=0, atol=ATOL)
    np.testing.assert_array_equal(pred.roots[:, 0], 0)


def verify_rollout(pred, entered, first, initial, teacher, year, reset, water, root, *, old=False):
    n = len(year)
    validate_pred(pred, n, old=old)
    expected = expected_entering(initial, teacher, pred, year, reset, water, root)
    if entered is not None:
        for name, a, b in zip(State._fields, entered, expected, strict=True):
            np.testing.assert_array_equal(a, b, err_msg=name + " entry selection")
    require(
        np.array_equal(expected.roots[year], np.broadcast_to(reset, expected.roots[year].shape)), "annual root reset"
    )
    for name in State._fields:
        np.testing.assert_array_equal(getattr(expected, name)[0], getattr(initial, name) if name != "roots" else reset)
    np.testing.assert_array_equal((pred.roots > 0) & ~(expected.roots > 0), False)
    ret, h, g = root_replay(expected.roots, pred.profile)
    controls = {}
    for name, value, replay, threshold in (
        ("roots", pred.roots, ret, 0),
        ("h", pred.h, h, GATE),
        ("growth", pred.growth, g, 0),
    ):
        diff = float(abs(value - replay).max())
        require(diff <= ATOL and np.array_equal(value > threshold, replay > threshold), (name, "root replay", diff))
        controls[name] = dict(max_abs=diff, elements=value.size)
    return dict(
        first=compare_output(Output(*(a[0] for a in pred)), first),
        replay=controls,
        days=n,
        h_entry_seams=n - 1,
        year_resets=int(year.sum()),
        clock_first=35040 + 48,
        clock_last=35040 + 48 * n,
        root_support_reactivation=0,
        entering_checked=entered is not None,
    )


def error_moments(error, axis):
    return np.stack((error.sum(axis), np.abs(error).sum(axis), np.square(error).sum(axis)), axis=-1)


def packet(target, pred):
    """Retain step-end supply, node and root trajectories and profile/growth moments.

    Layer wetness is already observed separately from water content. Keep its
    zero counts and absolute errors on each window and each diagnostic layer.
    """
    growth = pred.growth - target.growth
    profile = pred.profile - target.profile
    dry = pred.profile == 0
    ref_dry = target.profile == 0
    return dict(
        h=np.asarray(pred.h),
        mc=np.asarray(pred.mc),
        roots=np.asarray(pred.roots),
        growth=np.stack([error_moments(growth[s], (0, 1)) for s in WINDOWS.values()]),
        profile=np.stack([error_moments(profile[s], (0, 1)) for s in WINDOWS.values()]),
        profile_zero=np.stack([dry[s].sum(axis=(0, 1)) for s in WINDOWS.values()]),
        profile_switch=np.stack([(dry[s] != ref_dry[s]).sum(axis=(0, 1)) for s in WINDOWS.values()]),
    )


def moment_row(moments, count):
    if not count:
        return dict(bias=None, mae=None, rmse=None)
    return dict(bias=float(moments[0] / count), mae=float(moments[1] / count), rmse=float(np.sqrt(moments[2] / count)))


def metric_row(err, mask=None):
    values = err if mask is None else err[mask]
    return moment_row(error_moments(values, None), values.size)


def ratio(n, total):
    return float(n / total) if total else None


def level_rows(key, target, p, light):
    """Compute aligned per-arm scalar and per-layer metrics from retained arrays."""
    levels, layers = [], []
    for w, (name, cut) in enumerate(WINDOWS.items()):
        start = dict(**key, window=name)
        shape = target.h[cut].shape
        steps, days = int(np.prod(shape)), shape[0]
        h = p["h"][cut]
        h_err = h - target.h[cut]
        truth_wet, wet = target.h[cut] > GATE, h > GATE
        masks = {"all": np.ones(shape, bool), "lit": light[cut]}
        for region, use in masks.items():
            n = int(use.sum())
            levels.append(
                dict(
                    **start,
                    variable="h",
                    period=region,
                    count=n,
                    **metric_row(h_err, use),
                    target_zero=ratio((~truth_wet & use).sum(), n),
                    predicted_zero=ratio((~wet & use).sum(), n),
                    zero_switch=ratio(((truth_wet != wet) & use).sum(), n),
                )
            )
        levels.append(dict(**start, variable="growth", period="all", count=steps, **moment_row(p["growth"][w], steps)))
        ref_zero = (target.profile[cut] == 0).sum(axis=(0, 1))
        profile = p["profile"][w]
        levels.append(
            dict(
                **start,
                variable="profile",
                period="all",
                count=steps * 11,
                **moment_row(profile.sum(axis=0), steps * 11),
                target_zero=ratio(ref_zero.sum(), steps * 11),
                predicted_zero=ratio(p["profile_zero"][w].sum(), steps * 11),
                zero_switch=ratio(p["profile_switch"][w].sum(), steps * 11),
            )
        )
        for variable, actual in (("mc", target.mc[cut]), ("roots", target.roots[cut])):
            y = p[variable][cut]
            err = y - actual
            mask = (y > 0) != (actual > 0) if variable == "roots" else (y < day.WILT) != (actual < day.WILT)
            additional = {}
            if variable == "roots":
                additional = dict(
                    root_support_miss=float(mask.any(axis=1).mean()),
                    root_missing=float(((actual > 0) & (y == 0)).sum(axis=1).mean()),
                    root_extra=float(((actual == 0) & (y > 0)).sum(axis=1).mean()),
                    root_tv=float(abs(err).sum(axis=1).mean() / 2),
                )
            else:
                additional = dict(
                    target_below_wilt=float((actual < day.WILT).mean()),
                    predicted_below_wilt=float((y < day.WILT).mean()),
                    wilt_node_switch=float(mask.mean()),
                    predicted_outside_saturation=float((y > day.SATURATION + ATOL).mean()),
                )
            levels.append(
                dict(**start, variable=variable, period="all", count=days * 11, **metric_row(err), **additional)
            )
            for i in range(11):
                layer = dict(**start, variable=variable, layer=i + 1, count=days, **metric_row(err[:, i]))
                if variable == "roots":
                    layer.update(
                        target_zero=float((actual[:, i] == 0).mean()),
                        predicted_zero=float((y[:, i] == 0).mean()),
                        zero_switch=float(mask[:, i].mean()),
                    )
                else:
                    layer.update(
                        target_below_wilt=float((actual[:, i] < day.WILT).mean()),
                        predicted_below_wilt=float((y[:, i] < day.WILT).mean()),
                        wilt_node_switch=float(mask[:, i].mean()),
                    )
                layers.append(layer)
        for i in range(11):
            layers.append(
                dict(
                    **start,
                    variable="profile",
                    layer=i + 1,
                    count=steps,
                    **moment_row(profile[i], steps),
                    target_zero=ratio(ref_zero[i], steps),
                    predicted_zero=ratio(p["profile_zero"][w, i], steps),
                    zero_switch=ratio(p["profile_switch"][w, i], steps),
                )
            )
    return levels, layers


def change_rows(key, target, pred, target_base, pred_base, light):
    rows = []
    for name, cut in WINDOWS.items():
        actual = target[cut] - target_base[cut]
        simulated = pred[cut] - pred_base[cut]
        diff = simulated - actual
        for period, mask in (("all", np.ones_like(actual, bool)), ("lit", light[cut])):
            n = int(mask.sum())
            fields = dict(
                physical=actual,
                predicted=simulated,
                error=diff,
                physical_abs=abs(actual),
                predicted_abs=abs(simulated),
                error_abs=abs(diff),
            )
            rows.append(
                dict(
                    **key,
                    window=name,
                    period=period,
                    count=n,
                    **{k: float(v[mask].mean()) if n else None for k, v in fields.items()},
                )
            )
    return rows


class Kernel:
    """Compile once per trajectory shape; separately account for warm calls."""

    def __init__(self, fn, name, builds):
        self.fn = jax.jit(fn)
        self.exe = None
        self.name = name
        self.builds = builds

    def __call__(self, *args):
        if self.exe is None:
            cpu, wall = process_time(), perf_counter()
            self.exe = self.fn.lower(*args).compile()
            self.builds[self.name] = dict(
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                temp_bytes=self.exe.memory_analysis().temp_size_in_bytes,
            )
        cpu, wall = process_time(), perf_counter()
        result = jax.block_until_ready(self.exe(*args))
        return result, dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)


def read_site(path, record, index):
    """Copy one site's slices, then close the mappings to bound mapped resident pages."""
    payload = {}
    for key, proof in record["files"].items():
        value = np.load(path / proof["file"], mmap_mode="r", allow_pickle=False)
        try:
            require(
                tuple(value.shape) == tuple(proof["shape"]) and value.dtype == np.float64 and not value.flags.writeable,
                (key, "site cache schema"),
            )
            payload[key] = np.array(value[index], copy=True)
        finally:
            value._mmap.close()
    return payload


def site_target(payload, arm):
    return Output(*(payload[k][arm] for k in Output._fields))


def save_payload(path, values):
    from .compact_audit import sha

    with path.open("xb") as out:
        np.savez(out, **values)
    return dict(file=path.name, sha=sha(path), bytes=path.stat().st_size)


def save_arm(folder, condition, arm, target, result):
    record = result["record"]
    if record["status"] == "ok":
        packed = packet(target, result["pred"])
        record["raw"] = save_payload(folder / (condition + "-" + arm + ".npz"), packed)
    return record


def _failure(reason):
    return dict(record=dict(status="failed", reason=repr(reason)))


def new_site(p, norm, payload, folder, carry, encoder, model, one):
    initial = State(payload["initial_mc"], payload["reset"], payload["initial_h"])
    annual = np.arange(DAYS) % 365 == 0
    initial_dev, year_dev = jax.device_put((initial, annual))
    code, encode_time = encoder(p, norm, jax.device_put(payload["weather"]))
    first_code = jax.tree.map(lambda x: x[0], code)
    reset_dev = initial_dev.roots
    result = {condition: {} for condition in CONDITIONS}
    pairs = []
    for i, arm in enumerate(ARMS):
        target = site_target(payload, i)
        truth = previous(initial, target)
        plant_dev, truth_dev = jax.device_put((payload["plant"][i], truth))
        np.testing.assert_array_equal(payload["plant"][i, :, -1], annual)
        try:
            first, single_time = one(p, first_code, plant_dev[0], initial_dev, carry)
            first = jax.device_get(first)
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            for condition in CONDITIONS:
                result[condition][arm] = dict(status="failed", reason=repr(exc))
            if not carry:
                pairs.extend(
                    dict(arm=arm, first=a, second=b, status="incomplete")
                    for a, b in (("day", "root"), ("water", "free"))
                )
            print("failed single", folder.name, arm, repr(exc), flush=True)
            continue
        attempt = {}
        for condition, (water, root) in CONDITIONS.items():
            c, t = process_time(), perf_counter()
            try:
                output, timing = model(
                    p, code, plant_dev, initial_dev, truth_dev, year_dev, reset_dev, carry, water, root
                )
                pred, entered = jax.device_get(output)
                checks = verify_rollout(pred, entered, first, initial, truth, annual, payload["reset"], water, root)
                attempt[condition] = dict(
                    pred=pred,
                    record=dict(
                        status="ok",
                        execution=timing,
                        checks=checks,
                        cpu_s=process_time() - c,
                        wall_s=perf_counter() - t,
                    ),
                )
            except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
                attempt[condition] = _failure(exc)
                print("failed", folder.name, arm, condition, repr(exc), flush=True)
        if not carry:
            for a, b in (("day", "root"), ("water", "free")):
                if attempt[a]["record"]["status"] == "ok" and attempt[b]["record"]["status"] == "ok":
                    try:
                        check = compare_output(attempt[a]["pred"], attempt[b]["pred"], exact=True)
                        pairs.append(dict(arm=arm, first=a, second=b, status="ok", **check))
                    except (ValueError, AssertionError) as exc:
                        pairs.append(dict(arm=arm, first=a, second=b, status="failed", reason=repr(exc)))
                        for condition in (a, b):
                            attempt[condition] = _failure(exc)
                else:
                    pairs.append(dict(arm=arm, first=a, second=b, status="incomplete"))
        for condition in CONDITIONS:
            result[condition][arm] = save_arm(folder, condition, arm, target, attempt[condition])
        for condition in CONDITIONS:
            result[condition][arm]["single"] = single_time
    return dict(conditions=result, pairs=pairs, encode=encode_time)


def old_site(p, norm, payload, folder, case, archived, model, one):
    require(case.origin["case"] == archived["case"] and int(case.state.clock) == 35040, "old M48 physical case")
    weather = np.asarray(net.atmosphere(case.days))
    qair = np.asarray(case.days.air.qair)
    annual = np.asarray(case.days.new_year)
    np.testing.assert_array_equal(weather, payload["weather"])
    np.testing.assert_array_equal(np.asarray(case.days.air.swdown), payload["swdown"])
    np.testing.assert_array_equal(annual, np.arange(DAYS) % 365 == 0)
    np.testing.assert_array_equal(np.asarray(case.days.end_clock), 35040 + 48 * np.arange(1, DAYS + 1))
    initial = State(payload["initial_mc"], payload["reset"], payload["initial_h"])
    np.testing.assert_array_equal(case.state.fast.soil.soil.mc, initial.mc)
    np.testing.assert_array_equal(case.site.initial_roots, initial.roots)
    np.testing.assert_array_equal(case.state.fast.humrel, initial.h)
    init_vector, weather_dev, qair_dev, initial_dev, year_dev = jax.device_put(
        (net.initial_vector(case.state), weather, qair, initial, annual)
    )
    result = {}
    for i, arm in enumerate(ARMS):
        target = site_target(payload, i)
        truth = previous(initial, target)
        plant_dev = jax.device_put(payload["plant"][i])
        np.testing.assert_array_equal(payload["plant"][i, :, -1], annual)
        sample = OldSample(init_vector, weather_dev, plant_dev, qair_dev)
        sample_one = OldSample(init_vector, weather_dev[:1], plant_dev[:1], qair_dev[:1])
        c, t = process_time(), perf_counter()
        try:
            first, single_time = one(p, norm, sample_one, initial_dev.roots, initial_dev.h, year_dev[:1])
            first = jax.device_get(jax.tree.map(lambda x: x[0], first))
            prediction, timing = model(p, norm, sample, initial_dev.roots, initial_dev.h, year_dev)
            pred = jax.device_get(prediction)
            checks = verify_rollout(pred, None, first, initial, truth, annual, payload["reset"], False, False, old=True)
            attempted = dict(
                pred=pred,
                record=dict(
                    status="ok",
                    execution=timing,
                    checks=checks,
                    single=single_time,
                    cpu_s=process_time() - c,
                    wall_s=perf_counter() - t,
                ),
            )
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            attempted = _failure(exc)
            print("failed", folder.name, arm, "free", repr(exc), flush=True)
        result[arm] = save_arm(folder, "free", arm, target, attempted)
    return dict(conditions={"free": result}, pairs=[])


def source_files():
    from . import bridge_soil_archive as archive

    return tuple(
        dict.fromkeys(
            (
                *archive.SOURCES,
                "bridge_soil_day",
                "bridge_soil_fit",
                "bridge_soil_eval",
                "root_replay",
                "rooted_boundary",
            )
        )
    )


def sealed(folder):
    """Read a completed evaluation job, including all recorded failures."""
    from .compact_audit import read_json, sha
    from .fit_water import scripts

    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(r["protocol"] == PROTOCOL == sha(day.PLAN) and r["source"] == scripts(source_files()), "evaluation source")
    modes = ("free",) if r["mode"] == "old" else tuple(CONDITIONS)
    require(
        r["mode"] in MODES and r["seed"] in SEEDS and tuple(r["conditions"]) == modes and tuple(r["arms"]) == ARMS,
        "evaluation identity",
    )
    require(
        r["sites"] == list(r["receipts"]) and len(r["sites"]) == (1 if r["pilot"] else 58), "sealed evaluation roster"
    )
    require(
        seal
        == dict(
            run=seal["run"],
            sites=len(r["sites"]),
            attempts=len(r["sites"]) * len(modes) * len(ARMS),
            successes=r["successes"],
            failures=r["failures"],
        ),
        "evaluation completion",
    )
    require(r["successes"] + r["failures"] == seal["attempts"], "unreported evaluation attempt")
    return r, seal["run"]


def run(args):
    from . import bridge_soil_archive as archive
    from . import bridge_soil_fit as fit
    from . import bridge_trace as trace
    from . import root_replay as replay
    from .compact_audit import sha
    from .fit_horizon import write
    from .fit_water import identity, scripts
    from .memory_inputs import runtime

    start, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    require(
        all(os.getenv(k) == v for k, v in ENV.items()) and float(replay.PCENT) == PCENT and sha(day.PLAN) == PROTOCOL,
        "B8b runtime/domain",
    )
    require(
        args.output.resolve().is_relative_to((args.root / archive.BASE).resolve()), "output inside B8 soil directory"
    )
    archive_record, archive_sha = archive.sealed(args.archive)
    require(archive_record["runtime"] == ident and tuple(archive_record["arms"]) == ARMS, "archive identity")
    mapped = archive.arrays(args.archive, archive_record)
    for value in mapped.values():
        value._mmap.close()
    del mapped
    archive_time = process_time() - start
    state = {k: (args.archive / v["file"]).stat().st_mtime_ns for k, v in archive_record["files"].items()}
    data = None
    if args.mode == "old":
        data = trace.inputs(args.root, ident)
        p, norm, checkpoint = trace.weights(args.root, ident, data, "extended", args.seed)
        require(
            tuple(sorted(data.rows)) == tuple(archive_record["sites"]) and data.evidence == archive_record["selection"],
            "old roster",
        )
    else:
        path = args.root / archive.BASE / "fit" / args.mode / str(args.seed)
        meta, digest = fit.sealed(path, args.mode, args.seed)
        require(
            meta["archive"] == archive_sha
            and meta["runtime"] == ident
            and meta["sites"] == archive_record["sites"]
            and meta["arms"] == archive_record["arms"],
            "fit/archive identity",
        )
        checkpoint = dict(report=digest, **meta["epochs"][-1]["checkpoint"])
        p, norm = fit.restore(path, meta), day.normalization(archive_record)
    p, norm = jax.device_put((p, norm))
    sites = [PILOT_SITE] if args.pilot else archive_record["sites"]
    conditions = ("free",) if args.mode == "old" else tuple(CONDITIONS)
    builds = {}
    record = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=scripts(source_files()),
        protocol=PROTOCOL,
        mode=args.mode,
        seed=args.seed,
        pilot=args.pilot,
        archive=archive_sha,
        archive_folder=args.archive.relative_to(args.root).as_posix()
        if args.archive.is_relative_to(args.root)
        else str(args.archive),
        checkpoint=checkpoint,
        sites=sites,
        arms=list(ARMS),
        conditions=list(conditions),
        builds=builds,
        archive_check_cpu_s=archive_time,
        receipts={},
        successes=0,
        failures=0,
    )
    if args.mode == "old":
        old_model, old_one = Kernel(old_rollout, "old_rollout", builds), Kernel(old_rollout, "old_single", builds)
    else:
        encoder, model, one = (
            Kernel(net.encode, "weather", builds),
            Kernel(rollout, "daily_scan", builds),
            Kernel(single, "single_day", builds),
        )
    args.output.mkdir(parents=True, exist_ok=False)
    for site in sites:
        c, wall = process_time(), perf_counter()
        folder = args.output / site
        folder.mkdir()
        ref = archive_record["receipts"][site]
        try:
            payload = read_site(args.archive, archive_record, archive_record["sites"].index(site))
            if args.mode == "old":
                case = data.case(site, 6)
                result = old_site(p, norm, payload, folder, case, ref, old_model, old_one)
            else:
                result = new_site(p, norm, payload, folder, args.mode == "carry", encoder, model, one)
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            # This includes input/compilation errors that precede per-arm
            # checks; retain a complete attempt denominator at this site.
            pairs = (
                [
                    dict(arm=arm, first=a, second=b, status="incomplete")
                    for arm in ARMS
                    for a, b in (("day", "root"), ("water", "free"))
                ]
                if args.mode == "masked"
                else []
            )
            result = dict(
                conditions={k: {arm: dict(status="failed", reason=repr(exc)) for arm in ARMS} for k in conditions},
                pairs=pairs,
            )
            print("failed site", site, repr(exc), flush=True)
        ticket = dict(
            site=site,
            case=ref["case"],
            teacher=ref["report"],
            reference=ref["reference"],
            **result,
            cpu_s=process_time() - c,
            wall_s=perf_counter() - wall,
        )
        for condition in conditions:
            require(tuple(ticket["conditions"][condition]) == ARMS, "arm attempts")
            for attempt in ticket["conditions"][condition].values():
                record["successes" if attempt["status"] == "ok" else "failures"] += 1
        write(folder / "site.json", ticket)
        record["receipts"][site] = sha(folder / "site.json")
        record.update(
            cpu_s=process_time() - start, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        require(proc.cpu_affinity() == [args.cpu], "CPU affinity")
        write(args.output / "run.json", record)
        print(
            args.mode,
            args.seed,
            len(record["receipts"]),
            site,
            record["successes"],
            record["failures"],
            round(ticket["cpu_s"], 2),
            round(record["cpu_s"], 2),
            flush=True,
        )
    require(
        scripts(source_files()) == record["source"]
        and sha(args.archive / "run.json") == archive_sha
        and all((args.archive / archive_record["files"][k]["file"]).stat().st_mtime_ns == d for k, d in state.items()),
        "archive/source changed during evaluation",
    )
    write(
        args.output / "complete.json",
        dict(
            run=sha(args.output / "run.json"),
            sites=len(sites),
            attempts=len(sites) * len(conditions) * len(ARMS),
            successes=record["successes"],
            failures=record["failures"],
        ),
    )
    print("complete", sealed(args.output)[1], record["cpu_s"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
