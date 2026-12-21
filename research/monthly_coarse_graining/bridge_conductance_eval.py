"""B11c fixed-canopy correction rollouts with independent root and archive controls."""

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
MODES = ("plain", "signal", "response", "joint")
SEEDS = (43, 71)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "proposal", "output", "cache"):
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

from . import bridge_conductance as b
from . import bridge_soil_archive as archive
from . import bridge_soil_day as day
from . import bridge_soil_eval as e
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = e.require
WINDOWS = e.WINDOWS
ATOL = 1e-10
GATE = 1e-8


def take_arm(x, y, arm):
    def single(v):
        return np.ascontiguousarray(v[:, arm : arm + 1])

    return b.Inputs(x.weather, single(x.plant), b.First(*(single(v) for v in x.first)), x.reset), b.Target(
        *(single(v)[:, 0] for v in y)
    )


def first_day(x, *, masked_control=False):
    first = b.First(*(v[:1] for v in x.first))
    if masked_control:
        first = first._replace(gs=np.full_like(first.gs, 13.0))
    return b.Inputs(x.weather[:1], x.plant[:1], first, x.reset)


def unpack(output):
    return b.Output(*(np.asarray(v)[:, 0] for v in jax.device_get(output)))


def entering_roots(reset, end, annual):
    roots = np.vstack((reset, end[:-1]))
    return np.where(annual[:, None], reset, roots)


def validate_prediction(pred, reset, annual, first, masked=None):
    n = len(annual)
    shapes = dict(
        h=(n, 48),
        growth=(n, 48),
        profile=(n, 48, 11),
        roots=(n, 11),
        dq=(n, 48),
        transpir=(n, 48),
        wet=(n, 48, 11),
        amount=(n, 48, 11),
        gate=(n, 48),
    )
    for key, shape in shapes.items():
        value = getattr(pred, key)
        require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(), key)
        if key in ("h", "growth", "profile", "roots", "amount"):
            require(value.min() >= -ATOL and value.max() <= 1 + ATOL, (key, "range"))
    require(pred.dq.min() >= 0 and pred.roots.min() >= 0 and pred.profile.min() >= 0, "nonnegative outputs")
    np.testing.assert_allclose(pred.roots.sum(axis=1), 1.0, rtol=0, atol=ATOL)
    np.testing.assert_array_equal(pred.roots[:, 0], 0.0)
    np.testing.assert_array_equal(pred.profile, np.where(pred.wet > 0, pred.amount, 0.0))
    entering = entering_roots(reset, pred.roots, annual)
    require(not ((pred.roots > 0) & ~(entering > 0)).any(), "root support reappearance")
    roots, h, growth = e.root_replay(entering, pred.profile)
    replay = {}
    for key, actual, expected in (("roots", pred.roots, roots), ("h", pred.h, h), ("growth", pred.growth, growth)):
        maximum = float(abs(actual - expected).max())
        differ = int(((actual > (GATE if key == "h" else 0)) != (expected > (GATE if key == "h" else 0))).sum())
        require(maximum <= ATOL and differ == 0, ("independent physical recurrence", key))
        replay[key] = dict(elements=int(actual.size), max_abs=maximum, gate_mismatch=differ)

    def compare_one(reference, expected, exact):
        maximum, elements = 0.0, 0
        for key, actual, other in zip(b.Output._fields, reference, expected, strict=True):
            require(other.shape == actual[:1].shape, "first-day shape")
            delta = float(abs(actual[:1] - other).max())
            require(delta <= (0 if exact else ATOL), ("first day", key, delta))
            if key in ("h", "roots", "profile", "growth"):
                threshold = GATE if key == "h" else 0
                np.testing.assert_array_equal(actual[:1] > threshold, other > threshold)
            maximum = max(maximum, delta)
            elements += other.size
        return dict(elements=elements, max_abs=maximum)

    return dict(
        days=n,
        year_resets=int(annual.sum()),
        root_support_reactivation=0,
        first=compare_one(pred, first, False),
        masked=compare_one(first, masked, True) if masked is not None else None,
        replay=replay,
        gate_logit_disagreement=int(((pred.gate > 0) != (pred.h > GATE)).sum()),
    )


def profile_response(target, pred, target_base, pred_base):
    actual = target - target_base
    modeled = pred - pred_base
    delta = modeled - actual
    fields = (actual, modeled, delta, abs(actual), abs(modeled), abs(delta))
    return np.stack([np.stack([v[cut].sum(axis=(0, 1)) for v in fields], axis=-1) for cut in WINDOWS.values()])


def packet(target, pred, target_base=None, pred_base=None):
    profile = pred.profile - target.profile
    growth = pred.growth - target.growth
    dry, actual_dry = pred.profile == 0, target.profile == 0
    out = dict(
        h=pred.h,
        dq=pred.dq,
        transpir=pred.transpir,
        roots=pred.roots,
        growth=np.stack([e.error_moments(growth[cut], (0, 1)) for cut in WINDOWS.values()]),
        profile=np.stack([e.error_moments(profile[cut], (0, 1)) for cut in WINDOWS.values()]),
        profile_zero=np.stack([dry[cut].sum(axis=(0, 1)) for cut in WINDOWS.values()]),
        profile_switch=np.stack([(dry[cut] != actual_dry[cut]).sum(axis=(0, 1)) for cut in WINDOWS.values()]),
    )
    if target_base is not None:
        out["profile_response"] = profile_response(target.profile, pred.profile, target_base, pred_base)
    return out


def source_files():
    from . import bridge_conductance_fit as fit

    return tuple(
        dict.fromkeys(
            (
                *archive.SOURCES,
                *e.source_files(),
                *fit.SOURCES,
                "bridge_conductance",
                "bridge_conductance_cache",
                "bridge_conductance_eval",
            )
        )
    )


def sealed(folder):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(
        r["protocol"] == b.PROTOCOL == sha(b.PLAN) and r["source"] == scripts(source_files()), "B11 evaluation source"
    )
    require(
        r["mode"] in MODES
        and r["seed"] in SEEDS
        and tuple(r["arms"]) == b.ARMS
        and r["sites"] == list(r["receipts"])
        and len(r["sites"]) == (1 if r["pilot"] else b.N_SITES),
        "B11 evaluation roster",
    )
    require(
        seal
        == dict(
            run=seal["run"],
            sites=len(r["sites"]),
            attempts=len(r["sites"]) * len(b.ARMS),
            successes=r["successes"],
            failures=r["failures"],
        )
        and r["successes"] + r["failures"] == seal["attempts"],
        "B11 attempt denominator",
    )
    return r, seal["run"]


def input_stamps(*folders):
    return {p: p.stat().st_mtime_ns for folder in folders for p in folder.rglob("*.npy")}


def close_maps(mapped):
    for v in mapped.values():
        archive.close_mapping(v)


def site_run(p, norm, x, y, folder, use_gs, model, single):
    attempts, base_profile = {}, None
    annual = np.arange(b.N_DAYS) % 365 == 0
    for i, arm in enumerate(b.ARMS):
        cpu, wall = process_time(), perf_counter()
        try:
            inputs, target = take_arm(x, y, i)
            output, measure = model(p, norm, inputs, use_gs)
            pred = unpack(output)
            del output
            first = unpack(single(p, norm, first_day(inputs), use_gs)[0])
            masked = None if use_gs else unpack(single(p, norm, first_day(inputs, masked_control=True), use_gs)[0])
            checks = validate_prediction(pred, x.reset, annual, first, masked)
            packed = packet(
                target, pred, y.profile[:, 0] if i and base_profile is not None else None, base_profile if i else None
            )
            raw = e.save_payload(folder / (arm + ".npz"), packed)
            if arm == "base":
                base_profile = pred.profile
            attempts[arm] = dict(
                status="ok",
                raw=raw,
                checks=checks,
                inference=measure,
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
            )
            del pred, packed, inputs, target
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            attempts[arm] = dict(
                status="failed", reason=repr(exc), cpu_s=process_time() - cpu, wall_s=perf_counter() - wall
            )
            print("failed", folder.name, arm, repr(exc), flush=True)
    return attempts


def run(args):
    from . import bridge_conductance_cache as cache
    from . import bridge_conductance_fit as fit

    start, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B11 runtime/domain")
    require(args.output.resolve().is_relative_to((args.root / fit.BASE).resolve()), "B11 output")
    physical, archive_digest = archive.sealed(args.archive)
    proposal, proposal_digest = cache.sealed(args.proposal)
    require(
        physical["runtime"] == proposal["runtime"] == ident
        and proposal["archive"] == archive_digest
        and physical["sites"] == proposal["sites"]
        and tuple(physical["arms"]) == tuple(proposal["arms"]) == b.ARMS,
        "B11 proposal/soil roster",
    )
    path = args.root / fit.BASE / "fit" / args.mode / str(args.seed)
    meta, fit_digest = fit.verified(args.root, args.mode, args.seed)
    require(
        meta["archive"] == archive_digest and meta["proposal"] == proposal_digest and meta["runtime"] == ident,
        "B11 weights ancestry",
    )
    p, norm = jax.device_put((fit.restore(path, meta), day.normalization(physical)))
    soil = archive.arrays(args.archive, physical)
    try:
        mapped = cache.arrays(args.proposal, proposal, args.seed)
    except BaseException:
        close_maps(soil)
        raise
    stamps = input_stamps(args.archive, args.proposal)
    sites = [e.PILOT_SITE] if args.pilot else physical["sites"]
    builds = {}
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=scripts(source_files()),
        protocol=b.PROTOCOL,
        archive=archive_digest,
        proposal=proposal_digest,
        checkpoint=dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
        mode=args.mode,
        seed=args.seed,
        pilot=args.pilot,
        sites=sites,
        arms=list(b.ARMS),
        builds=builds,
        receipts={},
        successes=0,
        failures=0,
    )
    model = e.Kernel(b.predict, "one_arm_six_year", builds)
    single = e.Kernel(b.predict, "one_arm_first_day", builds)
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        for site in sites:
            cpu, wall = process_time(), perf_counter()
            folder = args.output / site
            folder.mkdir()
            source = physical["receipts"][site]
            try:
                x, y = b.extract(soil, mapped, physical["sites"].index(site), 0, b.N_DAYS)
                attempts = site_run(p, norm, x, y, folder, b.MODES[args.mode][0], model, single)
                del x, y
            except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
                attempts = {arm: dict(status="failed", reason=repr(exc)) for arm in b.ARMS}
                print("failed site", site, repr(exc), flush=True)
            require(tuple(attempts) == b.ARMS, "B11 arm attempts")
            ticket = dict(
                site=site,
                case=source["case"],
                teacher=source["report"],
                reference=source["reference"],
                arms=attempts,
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
            )
            for a in attempts.values():
                result["successes" if a["status"] == "ok" else "failures"] += 1
            write(folder / "site.json", ticket)
            result["receipts"][site] = sha(folder / "site.json")
            memory = proc.memory_info()
            result.update(
                cpu_s=process_time() - start,
                wall_s=perf_counter() - t,
                peak_mib=memory.peak_wset / 2**20,
                peak_private_mib=memory.peak_pagefile / 2**20,
            )
            require(proc.cpu_affinity() == [args.cpu], "B11 CPU affinity")
            write(args.output / "run.json", result)
            print(
                args.mode,
                args.seed,
                len(result["receipts"]),
                site,
                result["successes"],
                result["failures"],
                round(result["cpu_s"], 2),
                flush=True,
            )
    finally:
        close_maps(mapped)
        close_maps(soil)
    require(
        scripts(source_files()) == result["source"]
        and sha(path / "run.json") == fit_digest
        and sha(args.archive / "run.json") == archive_digest
        and sha(args.proposal / "run.json") == proposal_digest
        and all(p.stat().st_mtime_ns == value for p, value in stamps.items()),
        "B11 input/source changed",
    )
    write(
        args.output / "complete.json",
        dict(
            run=sha(args.output / "run.json"),
            sites=len(sites),
            attempts=len(sites) * len(b.ARMS),
            successes=result["successes"],
            failures=result["failures"],
        ),
    )
    print("complete", sealed(args.output)[1], result["cpu_s"], result["peak_private_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
