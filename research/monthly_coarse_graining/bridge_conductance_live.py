"""Eligible B11d six-year autonomous signed forecasts on the original training roster."""

import argparse
import os
import re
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


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--gate-sha", required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import numpy as np
from jax.experimental import checkify

from . import bridge_conductance_guard as guard
from . import bridge_conductance_predict as predict
from . import bridge_floor as floor
from . import bridge_read as read
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = guard.BASE
PLAN = guard.PLAN
PROTOCOL = guard.PROTOCOL
SOURCES = tuple(
    dict.fromkeys(
        (*guard.SOURCES, *trace.SOURCES, "bridge_floor", "bridge_read", "bridge_swap", "bridge_conductance_live")
    )
)
SEEDS = (43, 71)
ARMS = read.ARMS
N_SITES = 58
DAYS = trace.DAYS
ATOL = 1e-8
MEMORY = 104
MODE = "joint"


def digest_valid(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def selection(binding, head=None):
    selected = binding["gate"]["selected"]
    verify(selected in (["h"], ["dq"], ["h", "dq"]), "B11d eligible process selection")
    supply, humidity = "h" in selected, "dq" in selected
    if head is not None:
        verify(bool(head.supply) == supply and bool(head.humidity) == humidity, "selected output binding")
    return supply, humidity


def conductance_packet(first, actual, assimilate, daily_sum):
    """Retain exact daily extrema/counts for the two half-hour C3 sequences."""
    first, actual, assimilate, daily_sum = map(np.asarray, (first, actual, assimilate, daily_sum))
    verify(
        first.ndim == 2
        and first.shape[1] == 48
        and first.shape == actual.shape == assimilate.shape
        and first.dtype == actual.dtype == daily_sum.dtype == np.float64
        and assimilate.dtype == bool
        and daily_sum.shape == (len(first),)
        and all(np.isfinite(v).all() for v in (first, actual, daily_sum)),
        "B11 conductance coordinates",
    )
    np.testing.assert_array_equal(actual[~assimilate], 0.0)
    packet = {}
    for name, values in (("first", first), ("actual", actual)):
        packet[f"gs_{name}_range"] = np.column_stack((values.min(1), values.max(1)))
        magnitude = np.abs(values)
        packet[f"gs_{name}_counts"] = np.column_stack(((magnitude > 1).sum(1), (magnitude > 1e6).sum(1))).astype(
            np.uint8
        )
    packet["gs_actual_sum"] = actual.sum(1)
    packet["gs_daily_sum"] = daily_sum
    return packet


def conductance_summary(packet, n):
    """Recompute the extrema and raw diagnostic sum discrepancy without a forecast."""
    verify(n > 0, "empty C3 diagnostic")
    result = {}
    for name in ("first", "actual"):
        ext = packet[f"gs_{name}_range"]
        counts = packet[f"gs_{name}_counts"]
        verify(
            ext.shape == counts.shape == (n, 2)
            and ext.dtype == np.float64
            and counts.dtype == np.uint8
            and np.isfinite(ext).all()
            and (ext[:, 0] <= ext[:, 1]).all()
            and (counts <= 48).all()
            and (counts[:, 1] <= counts[:, 0]).all(),
            (name, "C3 diagnostic range or counts"),
        )
        maximum = np.abs(ext).max(1)
        for i, bound in enumerate((1, 1e6)):
            np.testing.assert_array_equal(counts[:, i] > 0, maximum > bound)
            forced = (ext[:, 0] > bound) | (ext[:, 1] < -bound)
            np.testing.assert_array_equal(counts[forced, i], 48)
        result[name] = dict(
            steps=n * 48,
            minimum=float(ext[:, 0].min()),
            maximum=float(ext[:, 1].max()),
            abs_gt_1=int(counts[:, 0].sum()),
            abs_gt_1e6=int(counts[:, 1].sum()),
        )
    a, b = (np.asarray(packet[k]) for k in ("gs_actual_sum", "gs_daily_sum"))
    verify(
        a.shape == b.shape == (n,)
        and a.dtype == b.dtype == np.float64
        and np.isfinite(a).all()
        and np.isfinite(b).all(),
        "daily original gs sum",
    )
    delta = np.abs(a - b)
    # This is a raw diagnostic reduction difference. Keep its over-tolerance
    # count, independently of the already required daily carbon controls.
    result["daily_sum"] = dict(days=n, max_abs=float(delta.max()), over_atol=int((delta > ATOL).sum()))
    return result


class Compiler(trace.signed_audit.Compiler):
    """Keep B3's checked public readout and separately retain conductance evidence."""

    def __init__(self, record, head):
        super().__init__(record)
        self.head = head
        self.packet = None

    def run(self, name, fn, *values):
        if name != "trace":
            return super().run(name, fn, *values)
        verify(fn is trace.trace, "unexpected B3 trace entry")
        self.packet = None
        result, timing = super().run("b11_live", predict.traced, *values, self.head)
        verify(len(result) == 8, "B11 detail tuple")
        first, actual, active, daily_sum = jax.device_get((result[6], result[7], result[5], result[1].gs_sum))
        self.packet = conductance_packet(first, actual, active, daily_sum)
        return result[:6], timing


def validate_terminal(packet, last_clock, supply, humidity):
    verify(
        predict.PACKED == MEMORY
        and packet["column.memory"].shape == (MEMORY,)
        and packet["column.memory"].dtype == np.float64
        and np.isfinite(packet["column.memory"]).all()
        and int(packet["column.clock"]) == last_clock,
        "complete 104-value B11 state",
    )
    first, correction = predict.unpack(packet["column.memory"])
    for roots in (first.roots, correction.roots, packet["column.roots"]):
        verify(
            roots.shape == (11,)
            and np.isfinite(roots).all()
            and roots[0] == 0
            and (roots >= 0).all()
            and abs(roots.sum() - 1) < 1e-10,
            "terminal root support",
        )
    verify(first.q >= 0, "first terminal specific humidity")
    np.testing.assert_array_equal(packet["column.roots"], correction.roots if supply else first.roots)
    if not supply:
        np.testing.assert_array_equal(packet["column.humrel"], first.h)
    if not humidity:
        np.testing.assert_array_equal(packet["column.qsurf"], first.q)


def humidity_check(packet, case, enabled):
    proof = floor.floor_check(packet["qsurf"], packet["column.qsurf"], case.days.air.qair, case.state.fast.qsurf)
    if enabled:
        verify(proof["negative"] == 0 and proof["max_deficit"] == 0, "enabled B11 humidity lower bound")
    return proof


def raw_prediction(path, receipt, case, supply, humidity):
    """Use B3's established daily readback and the extra B11 state/diagnostic gates."""
    y = read.load_forecast(path, receipt, case)
    validate_terminal(y, receipt["last_clock"], supply, humidity)
    verify(humidity_check(y, case, humidity) == receipt["lower"], "humidity diagnostic readback")
    verify(conductance_summary(y, DAYS) == receipt["conductance"], "conductance diagnostic readback")
    return y


def evaluate_site(site, data, origin, history, compiler, p, norm, output, supply, humidity):
    case, folder, row, ticket = floor.b3_site(data, site, origin, history)
    output.mkdir(exist_ok=False)
    arms, base, carbon, baseline, candidate = {}, {}, {}, {}, {}
    for arm in ARMS:
        before, wall = process_time(), perf_counter()
        params = case.params * np.asarray(trace.shared_data.ARMS[arm])
        attempt = dict(params=params.tolist())
        forecast = None
        try:
            pred, final, checks = trace.autonomous(compiler, case, params, p, norm, False)
            validate_terminal(final, checks["last_clock"], supply, humidity)
            lower = humidity_check(dict(pred, **final), case, humidity)
            conductance = conductance_summary(compiler.packet, DAYS)
            forecast = pred, final
            attempt.update(status="ok", lower=lower, conductance=conductance, **checks)
        except (checkify.JaxRuntimeError, ValueError, AssertionError, FloatingPointError) as exc:
            attempt.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        # For evaluation only. No physical target is loaded into the forecast.
        actual, z = trace.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(actual, params)
        np.testing.assert_array_equal(z["clock"], case.days.end_clock)
        verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < ATOL, "teacher carbon")
        carbon[arm] = z["obs"]
        parent = ticket["arms"][arm]
        attempt["parent_status"] = parent["status"]
        if parent["status"] == "ok":
            np.testing.assert_array_equal(parent["params"], params)
            ref = read.load_forecast(origin / site / f"{arm}.npz", parent, case)
            baseline[arm] = ref["obs"]
            attempt["parent"] = parent["sha"]
        else:
            verify(parent["status"] == "failed" and parent["reason"], "B3 failure receipt")
            attempt["parent_reason"] = parent["reason"]
        if forecast is not None:
            pred, final = forecast
            np.testing.assert_array_equal(pred["clock"], z["clock"])
            pred.update(compiler.packet)
            attempt["sha"] = trace.archive(output / f"{arm}.npz", pred, final, z, arm, base)
            candidate[arm] = pred["obs"]
        attempt.update(cpu_s=process_time() - before, wall_s=perf_counter() - wall)
        arms[arm] = attempt
    scores = {
        label: floor.b.error_channels(carbon, model)["metrics"]
        for label, model in (("old", baseline), (MODE, candidate))
        if tuple(model) == ARMS
    }
    write(
        output / "site.json",
        dict(site=site, case=row["case"], reference=row["arms"], report=row["report"], arms=arms, scores=scores),
    )
    return sha(output / "site.json"), arms


def sealed(folder, seed, gate_sha):
    marker = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", marker["run"])
    verify(
        r["seed"] == seed
        and r["mode"] == MODE
        and r["protocol"] == sha(PLAN) == PROTOCOL
        and r["source"] == scripts(SOURCES)
        and r["physics"] == trace.replay.PHYSICS
        and r["environment"] == ENV
        and r["gate_sha"] == r["binding"]["gate"]["report"] == gate_sha
        and r["binding"]["seed"] == seed
        and r["checkpoint"] == r["binding"]["checkpoint"]
        and set(r["binding"]["control"]) == set(map(str, SEEDS))
        and r["sites"] == list(r["receipts"])
        and len(r["sites"]) == len(set(r["sites"])) == N_SITES
        and r["successes"] + r["failures"] == N_SITES * len(ARMS)
        and not (folder / "failure.json").exists(),
        "B11d training forecast receipt",
    )
    selection(r["binding"])
    verify(
        marker
        == dict(
            run=marker["run"],
            sites=N_SITES,
            attempts=N_SITES * len(ARMS),
            successes=r["successes"],
            failures=r["failures"],
        ),
        "B11d completion",
    )
    return r, marker["run"]


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.seed in SEEDS
        and digest_valid(args.gate_sha)
        and args.output.resolve() == (args.root / BASE / "live" / str(args.seed)).resolve()
        and all(os.getenv(k) == v for k, v in ENV.items())
        and sha(PLAN) == PROTOCOL,
        "registered B11d scope",
    )
    # No real trajectory or output directory is touched if the gate and both
    # seeds' independent controls do not qualify.
    p, norm, head, binding = guard.ready(args.root, args.seed, ident, args.gate_sha)
    supply, humidity = selection(binding, head)
    data = trace.inputs(args.root, ident)
    origin = args.root / BASE.parent / "trace/extended" / str(args.seed)
    history, proof = read.trace_receipt(origin, ident, data, "extended", args.seed, False)
    verify(history["checkpoint"] == binding["checkpoint"] and len(history["sites"]) == N_SITES, "B3 backbone identity")
    r = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=scripts(SOURCES),
        protocol=PROTOCOL,
        mode=MODE,
        seed=args.seed,
        gate_sha=args.gate_sha,
        binding=binding,
        checkpoint=binding["checkpoint"],
        selection=data.evidence,
        trace=proof,
        sites=history["sites"],
        receipts={},
        builds={},
        successes=0,
        failures=0,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    compiler = Compiler(r["builds"], head)
    current = None
    try:
        for index, site in enumerate(r["sites"]):
            current = site
            digest, arms = evaluate_site(
                site, data, origin, history, compiler, p, norm, args.output / site, supply, humidity
            )
            verify(tuple(arms) == ARMS, "five planned arms")
            r["receipts"][site] = digest
            r["successes"] += sum(a["status"] == "ok" for a in arms.values())
            r["failures"] += sum(a["status"] == "failed" for a in arms.values())
            r.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
            verify(proc.cpu_affinity() == [args.cpu], "CPU affinity")
            write(args.output / "run.json", r)
            if (index + 1) % 5 == 0 or index + 1 == N_SITES:
                print(args.seed, index + 1, r["successes"], r["failures"], round(r["cpu_s"], 2), flush=True)
        verify(
            r["source"] == scripts(SOURCES)
            and sha(origin / "run.json") == proof
            and sha(args.root / BASE / "report/run.json") == args.gate_sha,
            "changed B11d source or parent",
        )
        verify(
            all(sha(args.root / BASE / "control" / seed / "run.json") == d for seed, d in binding["control"].items()),
            "changed B11d prerequisite control",
        )
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), current=current, **r))
        raise
    write(
        args.output / "complete.json",
        dict(
            run=sha(args.output / "run.json"),
            sites=N_SITES,
            attempts=N_SITES * len(ARMS),
            successes=r["successes"],
            failures=r["failures"],
        ),
    )
    print("complete", sealed(args.output, args.seed, args.gate_sha)[1], flush=True)


if __name__ == "__main__":
    run(cli)
