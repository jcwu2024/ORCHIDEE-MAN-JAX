"""B20 six-year autonomous signed forecasts with the original B10 process readout."""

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
MODES = ("today", "weather", "living")
FLAGS = {"today": (False, False), "weather": (True, False), "living": (True, True)}
SEEDS = (43, 71)
UPDATES = 232
MEMORY = 60
RAIN = 12
PARAMETERS = 37704
PLAN = Path(__file__).with_name("BRIDGE_RAIN_PROTOCOL.md")
PLAN_SHA = "04c1e691f0c055cf53db4d9cde8c10ee16eee0c28c3118e5570b58c39c67f6ad"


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

from . import bridge_lag_process as lag
from .compact_audit import array_sha, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

pair, trace, read = lag.pair, lag.trace, lag.read
BASE = pair.b5.fit.BASE / "rain"
TABLES = pair.TABLES
ATOL = 1e-8
network, unchanged_checkpoint, signed_control = lag.network, lag.unchanged_checkpoint, lag.signed_control


def source_files():
    from . import bridge_rain_fit as fit

    return tuple(
        dict.fromkeys(
            (
                *pair.SOURCES,
                *fit.SOURCES,
                "bridge_lag_process",
                "bridge_rain",
                "bridge_rain_predict",
                "bridge_rain_process",
            )
        )
    )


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
        "B20 forecast training scope or continuation",
    )


def checkpoint(root, meta, ck, mode, seed, ident, data):
    from . import bridge_rain_fit as fit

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
        "B20 checkpoint provenance",
    )
    marker = meta["checkpoints"][str(UPDATES)]
    verify(sha(folder / marker["file"]) == ck["weights"], "B20 trained weights fingerprint")
    return dict(**ck, folder=folder.relative_to(root).as_posix(), start=start)


def weights(args, ident, data):
    import jax

    from . import bridge_rain_fit as fit

    meta, ck, p, norm = fit.load(args.root, args.mode, args.seed)
    verify(sum(v.size for v in jax.tree.leaves(p)) == PARAMETERS, "B20 restored parameter count")
    return p, norm, checkpoint(args.root, meta, ck, args.mode, args.seed, ident, data)


def traced(site, column, params, days, p, norm, flags):
    from . import bridge_rain as rain

    final, (daily, pred, x) = rain.integrate(site, column, params, days, p, norm, flags, trace=True, signed=True)
    return final, daily, pred.end, pred.roots, x.gpp, x.assimilate


def validate_terminal(fields, clock, mode=None):
    """Check the physical carried state and the complete finite, nonnegative rainfall memory."""
    memory = fields["column.memory"]
    roots = fields["column.roots"]
    h, q = fields["column.humrel"], fields["column.qsurf"]
    verify(
        memory.shape == (MEMORY,)
        and memory.dtype == np.float64
        and np.isfinite(memory).all()
        and int(fields["column.clock"]) == int(clock),
        "B20 complete carried memory and clock",
    )
    verify(
        roots.shape == (11,)
        and roots.dtype == np.float64
        and np.isfinite(roots).all()
        and roots[0] == 0
        and (roots >= 0).all()
        and abs(roots.sum() - 1) < 1e-10,
        "B20 carried root support",
    )
    verify(np.ndim(h) == np.ndim(q) == 0 and np.isfinite(h) and np.isfinite(q) and q >= 0, "B20 carried fast state")
    tail = memory[-RAIN:]
    verify((tail >= 0).all() and (mode is None or mode in MODES), "B20 nonnegative rainfall memory")
    if mode == "today":
        np.testing.assert_array_equal(tail, 0.0)
    return dict(elements=memory.size, end=array_sha(memory), rain_sha=array_sha(tail), rain_elements=RAIN)


def validate_initial(initial, case):
    state = case.state
    fields = trace.package.flatten(dict(column=initial))
    memory = validate_terminal(fields, state.clock)
    np.testing.assert_array_equal(initial.memory[-RAIN:], 0.0)
    np.testing.assert_array_equal(initial.humrel, state.fast.humrel)
    np.testing.assert_array_equal(initial.qsurf, state.fast.qsurf)
    np.testing.assert_array_equal(initial.roots, state.fast.soil.soil.roots)
    return dict(elements=memory["elements"], initial=memory["end"], extra_zero=True)


def audit_trace(out, initial, case, mode):
    """Use the original B10 emitting clock and state controls with B20's 60-value memory."""
    final, daily, y, roots, gpp, active = out
    memory = validate_initial(initial, case)
    fields = trace.package.flatten(daily)
    terminal = trace.package.flatten(dict(column=final))
    audit = trace.daily_run.audit(fields, initial, final)
    end = validate_terminal(terminal, audit["last_clock"], mode)
    audit.update(
        memory=dict(**memory, end=end["end"], rain_sha=end["rain_sha"], rain_elements=RAIN),
        negative_days=int((daily.obs[:, 0] < 0).sum()),
    )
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
    verify(all(np.isfinite(v).all() for v in values.values()), "finite B20 prediction")
    return values, terminal, audit, fields


def weather_consistency(mode, tail, reference):
    """Only weather must share an identical final rainfall memory across the station's arms."""
    if mode == "weather" and reference is not None:
        verify(np.array_equal(tail, reference), ("B20 weather arm dependence", float(abs(tail - reference).max())))


def autonomous(compiler, case, params, p, norm, flags, mode, standard=None):
    import jax

    from . import bridge_rain as rain

    out, timing = compiler.run("rain_trace", traced, case.site, case.state, params, case.days, p, norm, flags)
    out = jax.device_get(out)
    initial = jax.device_get(rain.begin(p, case.state))
    values, terminal, audit, fields = audit_trace(out, initial, case, mode)
    audit["timing"] = timing
    if standard is not None:
        audit["control"] = signed_control(standard, case, params, out[0], fields)
    return values, terminal, audit


def site_trace(dataset, site, compiler, p, norm, flags, mode, standard, output):
    from jax.experimental.checkify import JaxRuntimeError

    start, wall = process_time(), perf_counter()
    case = dataset.case(site)
    _, _, folder, row = dataset.paths[(site, 6)]
    base_errors, arms, reference = {}, {}, None
    output.mkdir(exist_ok=False)
    for arm in read.ARMS:
        cpu, t = process_time(), perf_counter()
        params = case.params * np.asarray(trace.shared_data.ARMS[arm])
        attempt = dict(params=params.tolist())
        try:
            pred, final, audit = autonomous(
                compiler, case, params, p, norm, flags, mode, standard if site == trace.REFERENCE else None
            )
            tail = final["column.memory"][-RAIN:]
            weather_consistency(mode, tail, reference)
        except (JaxRuntimeError, ValueError, AssertionError, FloatingPointError) as exc:
            attempt.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            print("failed", site, arm, attempt["reason"], flush=True)
        else:
            # Forecasts never receive teacher operands. The source is read for scoring here.
            actual, z = trace.shared_data.reference(folder, row, case, arm)
            np.testing.assert_array_equal(params, actual)
            np.testing.assert_array_equal(pred["clock"], z["clock"])
            verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < ATOL, "teacher carbon")
            digest = trace.archive(output / (arm + ".npz"), pred, final, z, arm, base_errors)
            attempt.update(status="ok", sha=digest, **audit)
            if reference is None:
                reference = tail.copy()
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
    marker = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", marker["run"])
    verify(
        mode in MODES
        and seed in SEEDS
        and (record["mode"], record["seed"]) == (mode, seed)
        and record["flags"] == list(FLAGS[mode])
        and record["protocol"] == sha(PLAN) == PLAN_SHA
        and record["physics"] == trace.replay.PHYSICS
        and record["source"] == scripts(source_files())
        and record["environment"] == ENV
        and record["checkpoint"]["step"] == UPDATES
        and record["checkpoint"]["network"] == network(mode, seed)
        and record["checkpoint"]["start"]["report"] == trace.REPORTS["extended", seed]
        and record["sites"] == list(record["receipts"])
        and len(set(record["sites"])) == marker["sites"] == 58
        and set(record["files"]) == set(TABLES)
        and not (folder / "failure.json").exists(),
        "B20 signed forecast evidence",
    )
    successes, failures = (record["files"][k]["count"] for k in ("supply", "failures"))
    verify(
        marker
        == dict(run=marker["run"], sites=58, attempts=58 * len(read.ARMS), successes=successes, failures=failures)
        and successes + failures == marker["attempts"],
        "B20 complete attempt denominator",
    )
    for name, proof in record["files"].items():
        verify(sha(folder / (name + ".tsv")) == proof["sha"], "changed B20 process metric")
    return record, marker["run"]


def check_registration(args):
    verify(
        args.mode in MODES
        and args.seed in SEEDS
        and sha(PLAN) == PLAN_SHA
        and sha(trace.PLAN) == trace.PLAN_SHA
        and args.output.resolve() == (args.root / BASE / "process" / args.mode / str(args.seed)).resolve(),
        "registered B20 process output",
    )


def run(args):
    from . import bridge_rain as rain
    from . import bridge_rain_predict as predict

    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    check_registration(args)
    data = trace.inputs(args.root, ident)
    data.cache_size = 1
    p, norm, ck = weights(args, ident, data)
    flags = np.asarray(rain.flags(args.mode))
    verify(flags.shape == (2,) and flags.dtype == np.bool_, "B20 feedback flags")
    np.testing.assert_array_equal(flags, FLAGS[args.mode])
    sites = [trace.REFERENCE] + [s for s in data.rows if s != trace.REFERENCE]
    record = dict(
        **ids,
        protocol=PLAN_SHA,
        source=scripts(source_files()),
        runtime=ident,
        environment=ENV,
        mode=args.mode,
        seed=args.seed,
        flags=flags.tolist(),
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
            site_trace(data, site, compiler, p, norm, flags, args.mode, standard, target)
            record["receipts"][site] = sha(target / "site.json")
            read.site_rows(site, data, {(args.mode, args.seed): (args.output, record)}, tables)
            memory = proc.memory_info()
            record.update(
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                peak_mib=memory.peak_wset / 2**20,
                peak_private_mib=memory.peak_pagefile / 2**20,
            )
            verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "local B20 process resource bound")
            write(args.output / "run.json", record)
            if i % 5 == 0 or i == len(sites):
                print(args.mode, args.seed, i, round(record["cpu_s"], 2), flush=True)
        current = None
        verify(
            len(tables["supply"]) + len(tables["failures"]) == len(read.ARMS) * len(sites),
            "missing B20 forecast attempts",
        )
        record["files"] = {k: read.save(args.output / (k + ".tsv"), v) for k, v in tables.items()}
        unchanged_checkpoint(args.root, ck)
        verify(
            scripts(source_files()) == record["source"] and sha(PLAN) == PLAN_SHA,
            "B20 forecast source or weights changed",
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
