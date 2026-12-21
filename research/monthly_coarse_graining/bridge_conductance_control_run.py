"""B11d controls against unchanged trajectories, the first pass and fixed-canopy outputs."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--gate-sha", required=True)
    p.add_argument("--seed", type=int, choices=(43, 71), required=True)
    p.add_argument("--cpu", type=int, required=True)
    return p.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    psutil.Process().cpu_affinity([cli.cpu])
    os.environ.update(
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="1",
        PJRT_NPROC="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_assess as assess
from . import bridge_conductance as b
from . import bridge_conductance_cache as cache
from . import bridge_conductance_eval as ev
from . import bridge_conductance_guard as guard
from . import bridge_conductance_predict as model
from . import bridge_conductance_report as report
from . import bridge_excess_transfer as prior
from . import bridge_trace as trace
from . import compact_package, daily_boundary, seed_assess, signed_audit, weak_directions
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def fixed(site, column, days, plants, tides, p, norm, head):
    """Use identical network and first-C3 calls but prescribe dawn plants here only."""
    old = model.begin(p, column)
    encoded = model.rooted_model.encode(p, norm, days)

    def once(carry, values):
        day, w, plant, tide = values
        dawn = daily_boundary.dawn(site, plant, tide, day.new_year)
        f, r, _, out, first = model.boundary(site, plant, tide, day, w, dawn, *carry, p, norm, head)
        return (f, r), (first, out)

    return jax.lax.scan(once, model.unpack(old.memory), (encoded, daily_boundary.atmosphere(days), plants, tides))[1]


def delta(a, b_, cut=None):
    a, b_ = np.asarray(a), np.asarray(b_)
    verify(a.shape == b_.shape and a.dtype == b_.dtype and a.size, "comparison shape or dtype")
    if a.dtype.kind == "f":
        maximum = float(abs(a - b_).max())
        verify(maximum <= 1.0e-8, ("B11d continuous tolerance", maximum))
        if cut is not None:
            np.testing.assert_array_equal(a > cut, b_ > cut)
        return maximum
    np.testing.assert_array_equal(a, b_)
    return 0.0


def fixed_controls(args, case, z, data, head, compiler):
    site = trace.REFERENCE
    physical, a, proposal, c = guard.fit.inputs(args.root)
    index = physical["sites"].index(site)
    verify(physical["receipts"][site]["case"] == case.origin["case"], "B11d training case")
    root = args.root / guard.BASE
    soil = ev.archive.arrays(args.root / ev.archive.BASE / "archive", physical)
    try:
        maps = cache.arrays(root / "cache", proposal, args.seed)
        try:
            inputs, target = b.extract(soil, maps, index, 0, b.N_DAYS)
        finally:
            ev.close_maps(maps)
    finally:
        ev.close_maps(soil)
    x, y = ev.take_arm(inputs, target, 0)
    np.testing.assert_array_equal(x.reset, case.site.initial_roots)
    np.testing.assert_array_equal(x.weather, daily_boundary.atmosphere(case.days))
    plants = cache.Plant(*(z[k] for k in cache.Plant._fields))
    (raw, out), cost = compiler.run(
        "b11_fixed", fixed, case.site, case.state, case.days, plants, z["inundation"], *data, head
    )
    raw, out = jax.device_get((raw, out))
    first = {
        k: delta(v, expected[:, 0], {"h": 1.0e-8, "growth": 0, "wet": 0}.get(k))
        for k, v, expected in zip(b.First._fields, raw, x.first, strict=True)
    }
    bound = delta(np.arctan(raw.gs / 0.25), np.arctan(x.first.gs[:, 0] / 0.25))
    location = root / "eval/joint" / str(args.seed)
    evaluation, proof = ev.sealed(location)
    verify(evaluation["archive"] == a and evaluation["proposal"] == c, "B11d matched controls")
    ticket = read_json(location / site / "site.json", evaluation["receipts"][site])
    packet = ticket["arms"]["base"]["raw"]
    ref = report.checked_packet(location / site, packet, y, x.reset, False)
    current = ev.packet(y, out)
    verify(current.keys() == ref.keys(), "B11d fixed prediction shape")
    diffs = {k: delta(current[k], v, {"roots": 0, "h": 1.0e-8}.get(k)) for k, v in ref.items()}
    # The same six years include all five cross-year edges, together with
    # the original restart. Verify first/last clocks independently.
    np.testing.assert_array_equal(case.days.new_year, np.arange(b.N_DAYS) % 365 == 0)
    np.testing.assert_array_equal(case.days.end_clock, int(case.state.clock) + 48 * np.arange(1, b.N_DAYS + 1))
    return dict(
        cache=c,
        evaluation=proof,
        packet=packet,
        first=first,
        bounded=bound,
        second=diffs,
        timing=cost,
        days=b.N_DAYS,
        year_edges=5,
    )


def project(attempt):
    fields, end, status = attempt
    verify(status["status"] == "ok", status)
    memory = end["column.memory"]
    first, _ = model.unpack(memory)
    for k, v in (("humrel", first.h), ("qsurf", first.q), ("roots", first.roots)):
        np.testing.assert_array_equal(end["column." + k], v)
    return fields, dict(end, **{"column.memory": first.memory}), status


def compare_trace(traced, attempt, disabled=False):
    state, daily, y, roots, gpp, active, gs1, gs2 = jax.device_get(traced)
    if disabled:
        state = model.base_state(state)
    fields, final, status = attempt
    verify(status["status"] == "ok", status)
    diffs = signed_audit.compare_fields(fields, compact_package.flatten(daily))
    endpoint = signed_audit.compare_fields(final, compact_package.flatten(dict(column=state)))
    np.testing.assert_array_equal(roots[-1], state.roots)
    np.testing.assert_array_equal(y.humrel[-1, -1], state.humrel)
    np.testing.assert_array_equal(y.qsurf[-1, -1], state.qsurf)
    np.testing.assert_array_equal(active.sum(1), daily.active)
    np.testing.assert_array_equal(gpp[~active], 0.0)
    np.testing.assert_allclose(gpp.sum(1), daily.obs[:, 0], atol=1.0e-12, rtol=1.0e-13)
    delta(gs2.sum(1), daily.gs_sum)
    verify(max(*diffs.values(), *endpoint.values()) <= 1.0e-8, "B11d trace discrepancy")
    return dict(
        daily=diffs,
        terminal=endpoint,
        first_range=[float(gs1.min()), float(gs1.max())],
        actual_range=[float(gs2.min()), float(gs2.max())],
    )


def autonomous(args, case, ck, p, norm, head, r, compiler):
    path = assess.historical_path(args.root, "fit", args.seed)
    meta, _, baseline = assess.verified_fit(args.root, path, "validation", "control")
    verify(
        dict(**baseline, folder=path.relative_to(args.root).as_posix(), start=meta["starting"]) == ck, "historical fit"
    )
    old = seed_assess.predictors(path, meta, baseline, r["builds"].setdefault("original", {}))
    predictors = model.predictors(p, norm, head, r["builds"].setdefault("candidate", {}))
    off = head._replace(supply=np.bool_(False), humidity=np.bool_(False))
    result = {}
    for variant, using in (("old", None), ("disabled", off), ("enabled", head)):
        pairs = result[variant] = {}
        r["attempts"][variant] = {}
        for name in ("strict", "signed"):
            if using is None:
                caller = old[name]
            else:
                caller = predictors[name]
                caller.values = (p, norm, using)
            attempt = pairs[name] = weak_directions.attempt(caller, case, case.params)
            dest = args.output / variant / name
            dest.mkdir(parents=True)
            weak_directions.persist(dest, "base", *attempt)
            r["attempts"][variant][name] = attempt[2]
            print(args.seed, variant, name, attempt[2]["status"], flush=True)
            verify(attempt[2]["status"] == "ok", ("B11d 021 control", attempt[2]))
    same = {
        key: prior.compare_attempts(result["old"][key], project(result["disabled"][key]))
        for key in ("strict", "signed")
    }
    overlap = prior.dev.compare(result["enabled"]["strict"], result["enabled"]["signed"])
    verify(
        all(r["passed"] for r in same.values()) and overlap["status"] == "overlap" and overlap["passed"],
        "B11d agreement",
    )
    r["entry_comparison"] = dict(disabled=same, enabled=overlap)
    args0 = (case.site, case.state, case.params, case.days, p, norm)
    original, t0 = compiler.run("old_trace", trace.trace, *args0)
    disabled, t1 = compiler.run("b11_trace", model.traced, *args0, off)
    check = trace.replay.compare_tree(
        jax.device_get(original), (model.base_state(jax.device_get(disabled[0])), *jax.device_get(disabled[1:6]))
    )
    verify(check["pass_all"], ("disabled interval values", check))
    inactive = compare_trace(disabled, result["old"]["signed"], True)
    del original, disabled
    enabled, t2 = compiler.run("b11_trace", model.traced, *args0, head)
    r["trace_comparison"] = dict(
        disabled=inactive,
        interval_control=check,
        enabled=compare_trace(enabled, result["enabled"]["signed"]),
        cost=[t0, t1, t2],
    )


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == (args.root / guard.BASE / "control" / str(args.seed)).resolve(), "B11d control path"
    )
    p, norm, head, info = guard.candidate(args.root, args.seed, ident, args.gate_sha)
    dataset = trace.inputs(args.root, ident)
    site = trace.REFERENCE
    case = dataset.case(site, 6)
    _, _, folder, row = dataset.paths[(site, 6)]
    actual, z = trace.shared_data.reference(folder, row, case, "base")
    np.testing.assert_array_equal(actual, case.params)
    r = dict(
        **ids,
        runtime=ident,
        source=scripts(guard.SOURCES),
        protocol=guard.PROTOCOL,
        binding=info,
        case=row["case"],
        reference=row["arms"]["base"],
        site=site,
        attempts={},
        builds={},
        passed=False,
    )
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        r.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", r)

    try:
        compiler = signed_audit.Compiler(r["builds"])
        r["fixed"] = fixed_controls(args, case, z, (p, norm), head, compiler)
        persist()
        del z
        print("fixed", args.seed, r["fixed"]["first"], r["fixed"]["second"], flush=True)
        autonomous(args, case, info["checkpoint"], p, norm, head, r, compiler)
        verify(
            proc.cpu_affinity() == [args.cpu]
            and scripts(guard.SOURCES) == r["source"]
            and sha(guard.PLAN) == guard.PROTOCOL
            and sha(args.root / guard.BASE / "report/run.json") == args.gate_sha,
            "B11d control provenance",
        )
        r["passed"] = True
        persist()
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), seed=args.seed))
        print("complete", args.seed, r["cpu_s"], r["peak_mib"], flush=True)
    except Exception as exc:
        persist()
        write(args.output / "failure.json", dict(reason=repr(exc), report=sha(args.output / "run.json")))
        raise


if __name__ == "__main__":
    run(cli)
