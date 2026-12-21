"""Training-only autonomous water/heat traces of four registered rooted M48 fits.

Save the actual inlet sequence, not merely daily counts. Profile error
sufficient statistics replace 3-D archive copies. Teacher operands cannot
enter either of the two forward functions.
"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--mode", choices=("short", "extended"), required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--control", action="store_true", help="Run one station with all five training arms only")
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import (
    batch_fit,
    batch_parents,
    daily_run,
    seed_fit,
    seed_summary,
    shared_assess,
    shared_data,
    signed_audit,
    training_catalog,
    window_long,
)
from . import compact_package as package
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_PROTOCOL.md")
PLAN_SHA = "c0fe2c64217fb3377dde751a412d6e1c0c258f5097c8488ae6fdee7244140fd0"
SOURCES = tuple(dict.fromkeys(batch_fit.SOURCES + signed_audit.SOURCES + ("bridge_trace",)))
REPORTS = {
    ("short", 43): "16ad4a9530970416bae5fe428d5787849d23b39505a3abd49d6923bbd6bf9d9b",
    ("short", 71): "85dd191fd4e42680a2d02bcb40ffa2803722b49dc876767c4e6172e24b20cba4",
    ("extended", 43): "bc824e2b74ff0529ed069f368dbf63999b3672dc969afe566d7fd5789251f27d",
    ("extended", 71): "ae82226fda7f4cd790febd5946709401436450433282265b58ba9c1b713d5619",
}
DAYS = 6 * 365
PROFILES = ("shumdiag", "stempdiag")
REFERENCE = "021.0-111.0"


def inputs(root, ident):
    index = training_catalog.index(root, root / window_long.NEW_LONG)
    data = training_catalog.TrainingWindows("expanded", index, ident)
    verify(len(data.rows) == 58 and set(data.extended) == set(window_long.MAIN), "B3 training domain")
    return data


def weights(root, ident, data, mode, seed):
    if mode == "extended":
        path = root / batch_fit.BASE / "fit/extended/expanded/m48" / str(seed)
        meta = batch_fit.verify_fit(root, path)
    else:
        path = seed_summary.locations(root, "m48", "expanded", seed)["fit"]
        meta = seed_fit.verify_fit(root, path)
    ck = shared_assess.provenance(path, 1450, meta["roster"])
    verify(
        ck["report"] == REPORTS[mode, seed]
        and meta["runtime"] == ident
        and meta["physics"] == replay.PHYSICS
        and ck["network"] == seed_fit.configuration("expanded", "short", "m48", seed)
        and meta["completed"] == 1450
        and meta["mode"] == mode
        and meta["contract"]["years"] == {s: 24 if s in data.extended and mode == "extended" else 6 for s in data.rows},
        "B3 checkpoint, runtime or assignment",
    )
    p, norm, _ = batch_parents.restore(path, meta, ck["step"])
    return p, norm, dict(**ck, folder=path.relative_to(root).as_posix(), start=meta["starting"])


def trace(site, column, params, days, p, norm):
    from . import signed_rooted

    final, (d, y, x) = signed_rooted.integrate(site, column, params, days, p, norm, trace=True, remat=True)
    return final, d, y.end, y.roots, x.gpp, x.assimilate


def inlet(first, ends):
    """The prior half-hour crosses both day and year boundaries without a reset."""
    ends = np.asarray(ends)
    verify(ends.ndim == 2 and ends.shape[1] == 48 and np.ndim(first) == 0, "step-end series")
    out = np.empty_like(ends)
    out[:, 1:] = ends[:, :-1]
    out[1:, 0] = ends[:-1, -1]
    out[0, 0] = first
    return out


def controls(compiler, values, observed):
    import jax

    ref, timing = compiler.run("original", signed_audit.autonomous, *values)
    result = replay.compare_tree(jax.device_get(ref), observed)
    verify(result["pass_all"], ("unchanged public signed prediction", result))
    return dict(**result, timing=timing)


def autonomous(compiler, case, params, p, norm, check):
    import jax

    from . import rooted_model

    args = (case.site, case.state, params, case.days, p, norm)
    out, timing = compiler.run("trace", trace, *args)
    final, daily, y, roots, gpp, active = jax.device_get(out)
    initial = jax.device_get(rooted_model.begin(p, case.state))
    fields = package.flatten(daily)
    terminal = package.flatten(dict(column=final))
    audit = daily_run.audit(fields, initial, final)
    audit.update(timing=timing, negative_days=int((daily.obs[:, 0] < 0).sum()))
    if check:
        audit["control"] = controls(compiler, args, (final, daily, y))
    np.testing.assert_array_equal(daily.clock, case.days.end_clock)
    np.testing.assert_allclose(gpp.sum(1), daily.obs[:, 0], atol=1e-12, rtol=1e-13)
    np.testing.assert_array_equal(active.sum(1), daily.active)
    np.testing.assert_array_equal(gpp[~active], 0)
    np.testing.assert_array_equal(roots[-1], final.roots)
    np.testing.assert_array_equal(y.humrel[-1, -1], final.humrel)
    np.testing.assert_array_equal(y.qsurf[-1, -1], final.qsurf)
    h, q = inlet(initial.humrel, y.humrel), inlet(initial.qsurf, y.qsurf)
    np.testing.assert_allclose(h.mean(1), daily.h_mean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(q.min(1), daily.min_q, atol=1e-12, rtol=0)
    supplied = (h > 1e-8) & (np.asarray(case.days.air.swdown) > 1e-8)
    np.testing.assert_array_equal(supplied.sum(1), daily.supplied)
    values = dict(
        clock=daily.clock,
        obs=daily.obs,
        humrel=h,
        qsurf=q,
        growth=y.growth,
        roots=roots,
        gpp=gpp,
        active=active,
        shumdiag=y.shumdiag,
        stempdiag=y.stempdiag,
    )
    verify(all(np.isfinite(x).all() for x in values.values()), "finite prediction")
    return values, terminal, audit


def layer_sums(err):
    """Per day and layer sums retain the half-hour errors before daily averaging."""
    verify(err.ndim == 3 and err.shape[1:] == (48, 11) and np.isfinite(err).all(), "profile")
    return np.stack((err.sum(1), np.abs(err).sum(1), np.square(err).sum(1)), axis=2)


def archive(output, pred, final, z, arm, base_errors):
    payload = {k: v for k, v in pred.items() if k not in PROFILES}
    payload.update(final)
    for k in PROFILES:
        error = pred[k] - z[k]
        payload[k] = layer_sums(error)
        if arm == "base":
            base_errors[k] = error
        elif base_errors:
            payload[k + "_delta"] = layer_sums(error - base_errors[k])
    payload["profile_switch"] = ((pred["shumdiag"] > 0) != (z["shumdiag"] > 0)).sum(1).astype(np.uint8)
    # Uncompressed so the high-volume CPU diagnostics are I/O-bound only once.
    with output.open("xb") as stream:
        np.savez(stream, **payload)
    return replay.file_sha(output)


def site_trace(dataset, site, compiler, p, norm, output):
    from jax.experimental.checkify import JaxRuntimeError

    start, t = process_time(), perf_counter()
    case = dataset.case(site)
    _, _, folder, row = dataset.paths[(site, 6)]
    base_errors, arm_results = {}, {}
    output.mkdir(exist_ok=False)
    for arm in training_catalog.ARMS:
        params = case.params * np.array(shared_data.ARMS[arm])
        try:
            pred, terminal, audit = autonomous(compiler, case, params, p, norm, site == REFERENCE)
        except JaxRuntimeError as exc:
            if site == REFERENCE:
                raise
            arm_results[arm] = dict(status="failed", reason=str(exc))
            continue
        actual, z = shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(params, actual)
        np.testing.assert_array_equal(pred["clock"], z["clock"])
        verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < 1e-8, "teacher carbon")
        digest = archive(output / (arm + ".npz"), pred, terminal, z, arm, base_errors)
        arm_results[arm] = dict(status="ok", sha=digest, params=params.tolist(), **audit)
    result = dict(
        site=site,
        case=row["case"],
        reference=row["arms"],
        report=row["report"],
        arms=arm_results,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - t,
    )
    write(output / "site.json", result)
    return result


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    batch_parents.check_runtime(args, ids)
    verify(sha(PLAN.read_bytes()) == PLAN_SHA, "B3 protocol")
    data = inputs(args.root, ident)
    p, norm, ck = weights(args.root, ident, data, args.mode, args.seed)
    sites = [REFERENCE] + ([] if args.control else [s for s in data.rows if s != REFERENCE])
    record = dict(
        **ids,
        protocol=PLAN_SHA,
        source=scripts(SOURCES),
        runtime=ident,
        mode=args.mode,
        seed=args.seed,
        control=args.control,
        checkpoint=ck,
        selection=data.evidence,
        sites=sites,
        builds={},
        receipts={},
    )
    compiler = signed_audit.Compiler(record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)
    for i, site in enumerate(sites, start=1):
        report = site_trace(data, site, compiler, p, norm, args.output / site)
        record["receipts"][site] = replay.file_sha(args.output / site / "site.json")
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "resource bound")
        write(args.output / "run.json", record)
        print(args.mode, args.seed, i, site, round(report["cpu_s"], 2), round(record["cpu_s"], 2), flush=True)
    verify(scripts(SOURCES) == record["source"] and sha(PLAN.read_bytes()) == PLAN_SHA, "diagnostic code changed")
    write(args.output / "complete.json", dict(run=replay.file_sha(args.output / "run.json"), sites=len(sites)))


if __name__ == "__main__":
    run(cli)
