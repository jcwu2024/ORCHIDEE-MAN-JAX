"""B17 six-year autonomous signed forecasts, using the original B10 process readout."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
MODES = ("water", "canopy")
SEEDS = (43, 71)
UPDATES = 232
MEMORY = 96
PARAMETERS = 43267
PLAN = Path(__file__).with_name("BRIDGE_LAG_PROTOCOL.md")
PLAN_SHA = "ee335ef6b7740c4f0733e1ca397cf209584ed801349c1a82cf281720a86d1592"


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--mode", choices=MODES, required=True)
    cli.add_argument("--seed", choices=SEEDS, type=int, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_pair_process as pair
from . import bridge_read as read
from . import bridge_trace as trace
from .compact_audit import array_sha, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = pair.b5.fit.BASE / "lag"
TABLES = pair.TABLES
ATOL = 1e-8


def source_files():
    from . import bridge_lag_fit as fit

    return tuple(dict.fromkeys((*pair.SOURCES, *fit.SOURCES, "bridge_lag", "bridge_lag_predict", "bridge_lag_process")))


def network(mode, seed):
    return dict(seed=seed, width=24, memory=48, feedback=mode)


def check_fit(meta, mode, seed, ident, data, start):
    verify(
        mode in MODES
        and seed in SEEDS
        and meta["objective"] == "joint"
        and meta["feedback"] == mode
        and meta["contract"]["seed"] == seed
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["runtime"] == ident
        and meta["physics"] == trace.replay.PHYSICS
        and meta["completed"] == UPDATES
        and meta["rate"] == 0.0001
        and meta["parameters"] == PARAMETERS
        and meta["contract"]["protocol"] == PLAN_SHA
        and meta["contract"]["updates"] == UPDATES
        and meta["contract"]["total_years"] == 9840
        and meta["contract"]["coefficients"] == [1, 1]
        and meta["contract"]["years"] == {s: 24 if s in data.extended else 6 for s in data.rows}
        and meta["network"] == network(mode, seed)
        and meta["starting"] == start,
        "B17 forecast training scope or continuation",
    )


def checkpoint(root, meta, ck, mode, seed, ident, data):
    """Bind the forecast to the admitted continuation, including the exact original M48 starting point."""
    from . import bridge_lag_fit as fit

    folder = root / BASE / "fit" / mode / str(seed)
    start = pair.original_start(root, seed)
    check_fit(meta, mode, seed, ident, data, start)
    verify(
        fit.BASE == BASE
        and meta["source"] == scripts(fit.SOURCES)
        and meta["contract"]["joint"] == fit.JOINT[seed]
        and meta["contract"]["joint_protocol"] == pair.PLAN_SHA
        and ck == trace.shared_assess.provenance(folder, UPDATES, meta["roster"])
        and ck["network"] == network(mode, seed),
        "B17 checkpoint provenance",
    )
    marker = meta["checkpoints"][str(UPDATES)]
    verify(sha(folder / marker["file"]) == ck["weights"], "B17 trained weights fingerprint")
    return dict(**ck, folder=folder.relative_to(root).as_posix(), start=start)


def unchanged_checkpoint(root, ck):
    folder = root / ck["folder"]
    meta = read_json(folder / "run.json", ck["report"])
    entry = meta["checkpoints"][str(ck["step"])]
    verify(sha(folder / entry["file"]) == ck["weights"], "changed process weights")


def weights(args, ident, data):
    from . import bridge_lag_fit as fit

    meta, ck, p, norm = fit.load(args.root, args.mode, args.seed)
    return p, norm, checkpoint(args.root, meta, ck, args.mode, args.seed, ident, data)


def traced(site, column, params, days, p, norm, use_canopy):
    from . import bridge_lag as lag

    final, (daily, pred, x) = lag.integrate(site, column, params, days, p, norm, use_canopy, trace=True, signed=True)
    return final, daily, pred.end, pred.roots, x.gpp, x.assimilate


def validate_terminal(fields, clock):
    """The additional 48-value feedback history is part of the carried restart state."""
    memory = fields["column.memory"]
    roots = fields["column.roots"]
    h, q = fields["column.humrel"], fields["column.qsurf"]
    verify(
        memory.shape == (MEMORY,)
        and memory.dtype == np.float64
        and np.isfinite(memory).all()
        and int(fields["column.clock"]) == int(clock),
        "B17 complete carried memory and clock",
    )
    verify(
        roots.shape == (11,)
        and roots.dtype == np.float64
        and np.isfinite(roots).all()
        and roots[0] == 0
        and (roots >= 0).all()
        and abs(roots.sum() - 1) < 1e-10,
        "B17 carried root support",
    )
    verify(np.ndim(h) == np.ndim(q) == 0 and np.isfinite(h) and np.isfinite(q) and q >= 0, "B17 carried fast state")
    return dict(elements=memory.size, end=array_sha(memory))


def validate_initial(initial, case):
    state = case.state
    fields = trace.package.flatten(dict(column=initial))
    memory = validate_terminal(fields, state.clock)
    np.testing.assert_array_equal(initial.memory[48:], 0.0)
    np.testing.assert_array_equal(initial.humrel, state.fast.humrel)
    np.testing.assert_array_equal(initial.qsurf, state.fast.qsurf)
    np.testing.assert_array_equal(initial.roots, state.fast.soil.soil.roots)
    return dict(elements=memory["elements"], initial=memory["end"], extra_zero=True)


def signed_control(standard, case, params, final, fields):
    """Compare the actual B17 diagnostic trace with the public signed predictor, not the old M48."""
    end, observed, timing = standard(case, params)
    result = trace.replay.compare_tree((end, observed), (final, fields))
    verify(result["pass_all"], ("B17 unchanged public signed prediction", result))
    np.testing.assert_array_equal(end.roots > 0, final.roots > 0)
    np.testing.assert_array_equal(end.humrel > 1e-8, final.humrel > 1e-8)
    return dict(**result, standard="signed", timing=timing)


def audit_trace(out, initial, case):
    """Match the B3/B10 emitting clock and readout, with B17's full 96-value state."""
    final, daily, y, roots, gpp, active = out
    memory = validate_initial(initial, case)
    fields = trace.package.flatten(daily)
    terminal = trace.package.flatten(dict(column=final))
    audit = trace.daily_run.audit(fields, initial, final)
    end_memory = validate_terminal(terminal, audit["last_clock"])
    audit.update(memory=dict(**memory, end=end_memory["end"]), negative_days=int((daily.obs[:, 0] < 0).sum()))
    np.testing.assert_array_equal(daily.clock, case.days.end_clock)
    np.testing.assert_allclose(gpp.sum(1), daily.obs[:, 0], atol=1e-12, rtol=1e-13)
    np.testing.assert_array_equal(active.sum(1), daily.active)
    np.testing.assert_array_equal(gpp[~active], 0)
    np.testing.assert_array_equal(roots[-1], final.roots)
    np.testing.assert_array_equal(y.humrel[-1, -1], final.humrel)
    np.testing.assert_array_equal(y.qsurf[-1, -1], final.qsurf)
    annual = np.asarray(case.days.new_year)
    np.testing.assert_array_equal(annual, np.arange(len(annual)) % 365 == 0)
    entering = np.vstack((initial.roots, roots[:-1]))
    entering[annual] = case.site.initial_roots
    np.testing.assert_array_equal((roots > 0) & ~(entering > 0), False)
    np.testing.assert_array_equal(roots[:, 0], 0.0)
    h, q = trace.inlet(initial.humrel, y.humrel), trace.inlet(initial.qsurf, y.qsurf)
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
    verify(all(np.isfinite(x).all() for x in values.values()), "finite B17 prediction")
    return values, terminal, audit, fields


def autonomous(compiler, case, params, p, norm, use_canopy, standard=None):
    import jax

    from . import bridge_lag as lag

    out, timing = compiler.run("lag_trace", traced, case.site, case.state, params, case.days, p, norm, use_canopy)
    out = jax.device_get(out)
    initial = jax.device_get(lag.begin(p, case.state))
    values, terminal, audit, fields = audit_trace(out, initial, case)
    audit["timing"] = timing
    if standard is not None:
        audit["control"] = signed_control(standard, case, params, out[0], fields)
    return values, terminal, audit


def site_trace(dataset, site, compiler, p, norm, use_canopy, standard, output):
    from jax.experimental.checkify import JaxRuntimeError

    start, wall = process_time(), perf_counter()
    case = dataset.case(site)
    _, _, folder, row = dataset.paths[(site, 6)]
    base_errors, arms = {}, {}
    output.mkdir(exist_ok=False)
    for arm in read.ARMS:
        cpu, t = process_time(), perf_counter()
        params = case.params * np.asarray(trace.shared_data.ARMS[arm])
        attempt = dict(params=params.tolist())
        try:
            pred, final, audit = autonomous(
                compiler, case, params, p, norm, use_canopy, standard if site == trace.REFERENCE else None
            )
        except (JaxRuntimeError, ValueError, AssertionError, FloatingPointError) as exc:
            attempt.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            print("failed", site, arm, attempt["reason"], flush=True)
        else:
            # Teacher values are read exclusively after the autonomous forecast.
            actual, z = trace.shared_data.reference(folder, row, case, arm)
            np.testing.assert_array_equal(params, actual)
            np.testing.assert_array_equal(pred["clock"], z["clock"])
            verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < ATOL, "teacher carbon")
            digest = trace.archive(output / (arm + ".npz"), pred, final, z, arm, base_errors)
            attempt.update(status="ok", sha=digest, **audit)
            del pred, final, z
        attempt.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - t)
        arms[arm] = attempt
    result = dict(
        site=site,
        case=row["case"],
        reference=row["arms"],
        report=row["report"],
        arms=arms,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
    )
    write(output / "site.json", result)
    return result


def sealed(folder, mode, seed):
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", seal["run"])
    verify(
        mode in MODES
        and seed in SEEDS
        and (record["mode"], record["seed"]) == (mode, seed)
        and record["protocol"] == sha(PLAN) == PLAN_SHA
        and record["physics"] == trace.replay.PHYSICS
        and record["source"] == scripts(source_files())
        and record["environment"] == ENV
        and record["checkpoint"]["step"] == UPDATES
        and record["checkpoint"]["network"] == network(mode, seed)
        and record["checkpoint"]["start"]["report"] == trace.REPORTS["extended", seed]
        and record["sites"] == list(record["receipts"])
        and len(set(record["sites"])) == seal["sites"] == 58
        and record["files"]["supply"]["count"] + record["files"]["failures"]["count"] == 58 * len(read.ARMS)
        and set(record["files"]) == set(TABLES)
        and not (folder / "failure.json").exists(),
        "B17 signed forecast evidence",
    )
    verify(
        seal
        == dict(
            run=seal["run"],
            sites=58,
            attempts=58 * len(read.ARMS),
            successes=record["files"]["supply"]["count"],
            failures=record["files"]["failures"]["count"],
        ),
        "B17 attempt denominator",
    )
    for name, proof in record["files"].items():
        verify(sha(folder / (name + ".tsv")) == proof["sha"], "changed B17 process metrics")
    return record, seal["run"]


def check_registration(args):
    verify(
        args.mode in MODES
        and args.seed in SEEDS
        and sha(PLAN) == PLAN_SHA
        and sha(trace.PLAN) == trace.PLAN_SHA
        and args.output.resolve() == (args.root / BASE / "process" / args.mode / str(args.seed)).resolve(),
        "registered B17 process output",
    )


def run(args):
    from . import bridge_lag_predict as predict

    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    check_registration(args)
    data = trace.inputs(args.root, ident)
    data.cache_size = 1
    p, norm, ck = weights(args, ident, data)
    sites = [trace.REFERENCE] + [s for s in data.rows if s != trace.REFERENCE]
    record = dict(
        **ids,
        protocol=PLAN_SHA,
        source=scripts(source_files()),
        runtime=ident,
        environment=ENV,
        mode=args.mode,
        seed=args.seed,
        checkpoint=ck,
        selection=data.evidence,
        sites=sites,
        builds={},
        receipts={},
    )
    compiler = trace.signed_audit.Compiler(record["builds"])
    standard = predict.predictors(p, norm, args.mode, record["builds"])["signed"]
    tables = {name: [] for name in TABLES}
    args.output.mkdir(parents=True, exist_ok=False)
    current = None
    try:
        for i, site in enumerate(sites, start=1):
            current = site
            target = args.output / site
            site_trace(data, site, compiler, p, norm, np.bool_(args.mode == "canopy"), standard, target)
            record["receipts"][site] = sha(target / "site.json")
            read.site_rows(site, data, {(args.mode, args.seed): (args.output, record)}, tables)
            memory = proc.memory_info()
            record.update(
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                peak_mib=memory.peak_wset / 2**20,
                peak_private_mib=memory.peak_pagefile / 2**20,
            )
            verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "local B17 process resource bound")
            write(args.output / "run.json", record)
            if i % 5 == 0 or i == len(sites):
                print(args.mode, args.seed, i, round(record["cpu_s"], 2), flush=True)
        current = None
        verify(
            len(tables["supply"]) + len(tables["failures"]) == len(read.ARMS) * len(sites),
            "missing B17 forecast attempts",
        )
        record["files"] = {k: read.save(args.output / (k + ".tsv"), v) for k, v in tables.items()}
        unchanged_checkpoint(args.root, ck)
        verify(
            scripts(source_files()) == record["source"] and sha(PLAN) == PLAN_SHA,
            "B17 forecast source or weights changed",
        )
        memory = proc.memory_info()
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=memory.peak_wset / 2**20,
            peak_private_mib=memory.peak_pagefile / 2**20,
        )
        write(args.output / "run.json", record)
        write(
            args.output / "complete.json",
            dict(
                run=sha(args.output / "run.json"),
                sites=len(sites),
                attempts=len(sites) * len(read.ARMS),
                successes=len(tables["supply"]),
                failures=len(tables["failures"]),
            ),
        )
        print("complete", sealed(args.output, args.mode, args.seed)[1], flush=True)
    except Exception as exc:
        write(
            args.output / "failure.json",
            dict(
                current=current,
                reason=repr(exc),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                receipts=record["receipts"],
            ),
        )
        raise


if __name__ == "__main__":
    run(cli)
