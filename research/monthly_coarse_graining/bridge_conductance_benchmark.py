"""Matched three-year timings, JVP/VJP and branch-sensitive checks for an eligible B11d forecast."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--gate-sha", required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_conductance_live as live
from . import bridge_excess_benchmark as bench
from .compact_audit import read_json, sha
from .compact_run import PARAMS, interval, measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys((*bench.SOURCES, *live.SOURCES, "bridge_conductance_benchmark")))
MODES = ("old", "joint")
SITE = bench.SITE
N = bench.N


def advance(logs, site, column, params, days, p, norm, head):
    return live.predict.forecast(site, column, params * jnp.exp(logs), days, p, norm, head)


def forward(logs, *args):
    return bench.obs.observe(advance(logs, *args)[1].obs)


def matrix(logs, *args):
    return bench.four_jvps(forward, logs, *args)


def reverse(logs, weights, *args):
    return jax.value_and_grad(lambda x: jnp.vdot(weights, forward(x, *args)))(logs)


KERNELS = {
    "forward": (bench.forward, forward),
    "jvp": (bench.matrix, matrix),
    "vjp": (bench.reverse, reverse),
    "diagnostic": (bench.advance, advance),
}


def kernel(key, fn, head):
    """Reuse the B7c timing and verification loop, supplying only the candidate computation."""
    mode, kind = key.split(".")
    verify(mode in MODES and kind in KERNELS, "unsupported B11d benchmark")
    original, candidate = KERNELS[kind]
    verify(fn is original, "changed benchmark function")
    if mode == "old":
        verify(head is None, "original M48 must not receive a correction")
        return original
    verify(
        isinstance(head, live.predict.Correction) and (bool(head.supply) or bool(head.humidity)),
        "expected the selected B11d correction",
    )
    return candidate


class PairedCache(bench.grad.Cache):
    def build(self, key, fn, *args):
        return super().build(key, kernel(key, fn, args[-1]), *args)


def prepare(args, ident, data, seed):
    p, norm, head, proof = live.guard.ready(args.root, seed, ident, args.gate_sha)
    live.selection(proof, head)
    pr = args.root / live.BASE.parent / "trace/extended" / str(seed)
    scan, old = live.read.trace_receipt(pr, ident, data, "extended", seed, False)
    case, folder, row, ticket = live.floor.b3_site(data, SITE, pr, scan)
    current = args.root / live.BASE / "live" / str(seed)
    new, digest = live.sealed(current, seed, args.gate_sha)
    entry = read_json(current / SITE / "site.json", new["receipts"][SITE])
    verify(
        new["binding"] == proof
        and new["runtime"] == ident
        and new["trace"] == old
        and new["checkpoint"] == proof["checkpoint"] == scan["checkpoint"]
        and entry["site"] == SITE
        and entry["case"] == ticket["case"]
        and entry["reference"] == ticket["reference"]
        and entry["report"] == ticket["report"]
        and entry["arms"]["base"]["parent"] == ticket["arms"]["base"]["sha"],
        "B11d forecast references",
    )
    archives, parents = {}, {}
    for mode, path, r in (("old", pr, ticket), ("joint", current, entry)):
        arm = r["arms"]["base"]
        verify(arm["status"] == "ok", "B11d benchmark base unavailable")
        np.testing.assert_array_equal(arm["params"], case.params)
        archives[mode] = live.read.load_forecast(path / SITE / "base.npz", arm, case)
        parents[mode] = arm["sha"]
    actual, physical = live.trace.shared_data.reference(folder, row, case, "base")
    np.testing.assert_array_equal(actual, case.params)
    verify(actual.shape == (4,) and (actual > 0).all() and physical["carbon.valid"].all(), "B11d parameter domain")
    days = interval(case.days, int(case.state.clock), 0, N)
    values = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, days, p, norm, head)))
    sigma = bench.obs.normalize(bench.obs.observe(physical["obs"][:N]))
    weights = np.linspace(0.5, 1.5, 78) / (78 * sigma)
    record = dict(
        seed=seed,
        case=row["case"],
        reference=row["arms"]["base"],
        params=actual.tolist(),
        inputs=dict(old=old, joint=digest),
        binding=proof,
        forecasts=parents,
        models={m: dict(builds={}, timings={}) for m in MODES},
    )
    return case, {"old": (*values[:-1], None), "joint": values}, archives, physical, sigma, weights, record


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    live.trace.batch_parents.check_runtime(args, ids)
    verify(
        sha(live.PLAN) == live.PROTOCOL
        and live.digest_valid(args.gate_sha)
        and args.output.resolve().is_relative_to((args.root / live.BASE).resolve())
        and all(os.getenv(k) == v for k, v in live.ENV.items()),
        "B11d benchmark scope",
    )
    # This is conditional only on the registered process and numerical controls.
    # The carbon scores are not used to admit or reject the timing comparison.
    live.guard.ready(args.root, 43, ident, args.gate_sha)
    data, loading = measured(live.trace.inputs, args.root, ident)
    record = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=live.PROTOCOL,
        gate_sha=args.gate_sha,
        site=SITE,
        days=N,
        coordinates="delta_log",
        axes=PARAMS,
        steps=bench.grad.STEPS,
        repeats=bench.REPEATS,
        loading=loading,
        seeds={},
    )
    store = PairedCache(proc)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        for seed, order in zip(live.SEEDS, (MODES, MODES[::-1]), strict=True):
            pack, prep = measured(prepare, args, ident, data, seed)
            case, values, archives, physical, sigma, weights, group = pack
            record["seeds"][str(seed)] = group
            group.update(preparation=prep, order=order)
            results = bench.measure(store, group["models"], order, values, weights)
            for mode in order:
                model = group["models"][mode]
                agree, model["verification"] = measured(
                    bench.check,
                    store,
                    mode,
                    values[mode],
                    case,
                    archives[mode],
                    physical,
                    results[mode],
                    model,
                    args.output / str(seed) / mode,
                    sigma,
                    weights,
                )
                print(seed, mode, agree, flush=True)
            write(args.output / "run.json", record)
        rows = bench.tables(args.output, record)
        files = {k: bench.audit.save(args.output / f"BRIDGE_CONDUCTANCE_CPU_{k}.tsv", v) for k, v in rows.items()}
        for seed, r in record["seeds"].items():
            base = args.root / live.BASE
            verify(
                sha(base / "live" / seed / "run.json") == r["inputs"]["joint"]
                and sha(base.parent / "trace/extended" / seed / "run.json") == r["inputs"]["old"],
                "changed reference",
            )
        verify(
            proc.cpu_affinity() == [args.cpu]
            and record["source"] == scripts(SOURCES)
            and sha(args.root / live.BASE / "report/run.json") == args.gate_sha,
            "B11d timing source",
        )
        record.update(files=files, peak_mib=store.check_memory(), cpu_s=process_time() - c, wall_s=perf_counter() - t)
        write(args.output / "run.json", record)
        verify(bench.tables(args.output, read_json(args.output / "run.json")) == rows, "B11d derivative disk readback")
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
        print(record["cpu_s"], record["peak_mib"], files, flush=True)
    except Exception as err:
        write(args.output / "failure.json", dict(reason=repr(err), history=record, cost=process_time() - c))
        raise


if __name__ == "__main__":
    run(cli)
