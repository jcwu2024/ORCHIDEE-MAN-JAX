"""Process-local CPU timing and thread accounting for the 91-day update.

Run each configuration in a new process. The ordinary optimizer is timed
from fixed arguments or along an actual chained trajectory. A separate,
untimed evaluation records the initial raw objective gradient for
cross-configuration comparison.
"""

import argparse
import ctypes
import hashlib
import json
import os
import re
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .horizon_probe import SOURCES
from .paired_cost import pin


def thread_names(ids):
    """Windows thread descriptions, when set by the owning runtime."""
    if os.name != "nt":
        return {}
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenThread.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenThread.restype = ctypes.c_void_p
    kernel.GetThreadDescription.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    kernel.GetThreadDescription.restype = ctypes.c_long
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    result = {}
    for ident in ids:
        handle = kernel.OpenThread(0x0800, False, ident)
        if not handle:
            continue
        try:
            description = ctypes.c_void_p()
            if kernel.GetThreadDescription(handle, ctypes.byref(description)) == 0:
                if description:
                    result[ident] = ctypes.wstring_at(description)
                    kernel.LocalFree(description)
        finally:
            kernel.CloseHandle(handle)
    return result


def thread_snapshot(proc):
    return {row.id: (row.user_time, row.system_time) for row in proc.threads()}


def thread_delta(before, after, names):
    """Nonnegative time deltas and names for persistent process threads."""
    rows = []
    for ident, times in after.items():
        previous = before.get(ident, (0.0, 0.0))
        user, kernel = (max(0.0, x - y) for x, y in zip(times, previous, strict=True))
        rows.append(dict(id=ident, name=names.get(ident, ""), user_s=user, kernel_s=kernel, cpu_s=user + kernel))
    return sorted(rows, key=lambda row: row["cpu_s"], reverse=True)


def tree_arrays(tree):
    import jax
    import numpy as np

    return [np.asarray(x) for x in jax.tree.leaves(jax.device_get(tree))]


def array_digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def compare_arrays(reference, alternative):
    import numpy as np

    verify(len(reference) == len(alternative), "result leaf count")
    peak, scale, unequal, discrete_unequal = 0.0, 0.0, 0, 0
    for a, b in zip(reference, alternative, strict=True):
        verify(a.dtype == b.dtype and a.shape == b.shape, "result leaf layout")
        count = int(np.count_nonzero(a != b))
        unequal += count
        if a.dtype.kind in "iub":
            discrete_unequal += count
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        if diff.size:
            peak = max(peak, float(diff.max()))
            scale = max(scale, float(np.abs(a.astype(np.float64)).max()))
    return dict(
        unequal_values=unequal,
        discrete_unequal_values=discrete_unequal,
        max_abs=peak,
        relative_to_peak=peak / max(scale, 1e-30),
    )


def read_arrays(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        return [z[f"arr_{i}"] for i in range(len(z.files))]


def hlo_summary(text):
    from collections import Counter

    return dict(
        custom_calls=dict(Counter(re.findall(r'custom_call_target="([^"]+)"', text))),
        dots=len(re.findall(r"\bdot\(", text)),
        fusions=len(re.findall(r"\bfusion\(", text)),
        while_loops=len(re.findall(r"\bwhile\(", text)),
        parallel_partitions=dict(Counter(re.findall(r'"outer_dimension_partitions":\s*\[([^]]+)\]', text))),
        text_bytes=len(text.encode()),
        text_sha256=sha(text.encode()),
    )


def timed_updates(executable, data, repeats, proc, *, chain=False, cap_mib=2048):
    import jax
    import numpy as np
    import psutil

    before = thread_snapshot(proc)
    psutil.cpu_percent(percpu=True)
    rows = []
    first = None
    for _ in range(repeats):
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        result = jax.block_until_ready(executable(*data))
        wall, cpu = time.perf_counter() - wall_start, time.process_time() - cpu_start
        stats = np.asarray(result[2])
        verify(np.isfinite(stats).all() and stats[1] > 0 and stats[5] < 1e-8 and stats[6] == 0, stats)
        rows.append(dict(wall_s=wall, cpu_s=cpu, stats=stats.tolist()))
        if first is None:
            first = result
        if chain:
            data = (result[0], result[1], *data[2:])
        verify(proc.memory_info().peak_wset < cap_mib * 2**20, "probe memory cap")
    after = thread_snapshot(proc)
    names = thread_names(after)
    utilization = psutil.cpu_percent(percpu=True)
    return rows, thread_delta(before, after, names), utilization, first, result


def run(args):
    started = time.perf_counter()
    proc = pin(args.cpu)
    verify(args.repeats >= 2 and args.memory_cap_mib > 0, "positive memory cap and at least two updates")
    # Configure before importing JAX and before making the CPU client.
    if args.inline:
        os.environ["JAX_CPU_ENABLE_ASYNC_DISPATCH"] = "false"
    else:
        os.environ.pop("JAX_CPU_ENABLE_ASYNC_DISPATCH", None)
    if args.pjrt_nproc is not None:
        verify(args.pjrt_nproc > 0, "positive PJRT worker count")
        os.environ["PJRT_NPROC"] = str(args.pjrt_nproc)
    else:
        os.environ.pop("PJRT_NPROC", None)
    if args.xla_flags:
        os.environ["XLA_FLAGS"] = args.xla_flags
    else:
        os.environ.pop("XLA_FLAGS", None)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(args.cache.resolve())
    args.cache.mkdir(parents=True, exist_ok=True)
    import jax
    import jaxlib
    import numpy as np

    from .decoder_learning import load_site
    from .fit_water import restore
    from .horizon_water import connections, objective, optimizer, prepare
    from .water_decoder import init

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    args.output.mkdir(parents=True, exist_ok=False)
    before = thread_snapshot(proc)
    records = [load_site(args.source, site) for site in ("109", "359")]
    _, norm, dz, blocks = prepare(records)
    p = init(17, args.arm == "feedback")
    if args.weights is not None:
        p, restored = restore(args.weights, args.weights_sha, 17, args.arm == "feedback", norm.network)
        jax.tree.map(np.testing.assert_array_equal, restored, norm.network)
    opt, update = optimizer(args.rate, remat=args.remat)
    params, state = jax.device_put((p, opt.init(p)))
    inputs = jax.device_put((norm, dz, blocks.samples, connections(blocks, "C")))
    data = (params, state, *inputs)
    jax.block_until_ready(data)
    input_sha = array_digest(tree_arrays(data))
    reference_report = None
    if args.reference is not None:
        reference_report = json.loads((args.reference.parent / "run.json").read_bytes())
        verify(input_sha == reference_report["input_tree_sha"], "exact reference input tree")
        verify(sha(args.reference.read_bytes()) == reference_report["result"], "reference result digest")
        verify(args.chain == reference_report.get("chain", False), "paired update trajectory mode")
        verify(not args.chain or args.repeats == len(reference_report["rows"]), "paired update count")
    start = time.perf_counter()
    executable = update.lower(*data).compile()
    compilation_s = time.perf_counter() - start
    verify(proc.memory_info().peak_wset < args.memory_cap_mib * 2**20, "compile memory cap")
    temp_bytes = executable.memory_analysis().temp_size_in_bytes
    hlo = hlo_summary(executable.as_text())
    print("compiled", args.output.name, round(compilation_s, 2), hlo, flush=True)
    warm = jax.block_until_ready(executable(*data))
    trained = np.asarray(warm[2])
    verify(np.isfinite(trained).all() and trained[1] > 0 and trained[5] < 1e-8 and trained[6] == 0, trained)
    idle0 = thread_snapshot(proc)
    time.sleep(0.25)
    idle1 = thread_snapshot(proc)
    rows, threads, utilization, first, result = timed_updates(
        executable, data, args.repeats, proc, chain=args.chain, cap_mib=args.memory_cap_mib
    )
    print("timed", args.output.name, rows, "top threads", threads[:8], flush=True)
    outputs = tree_arrays(result)
    for a, b in zip(tree_arrays(first), tree_arrays(warm), strict=True):
        np.testing.assert_array_equal(a, b)
    if not args.chain:
        for a, b in zip(outputs, tree_arrays(warm), strict=True):
            np.testing.assert_array_equal(a, b)
    # The exact optimizer step is timed independently from this extra gradient
    # check. Raw gradients and full trace include more than moments and norms.
    gradient = jax.jit(jax.value_and_grad(objective, has_aux=True), static_argnames=("remat",))
    raw = jax.block_until_ready(gradient(params, *inputs, remat=args.remat))
    grads = tree_arrays(raw)
    all_arrays = outputs + grads
    verify(all(np.isfinite(a).all() for a in all_arrays), "numerical result finite")
    result_path = args.output / "result.npz"
    np.savez_compressed(result_path, *all_arrays)
    checks = None
    if args.reference is not None:
        baseline = read_arrays(args.reference)
        checks = dict(
            update=compare_arrays(baseline[: len(outputs)], outputs),
            objective_and_gradient=compare_arrays(baseline[len(outputs) :], grads),
        )
        if all("stats" in row for row in reference_report["rows"]):
            if args.chain or reference_report.get("chain", False):
                ref_stats = np.asarray([row["stats"] for row in reference_report["rows"]])
                checks["trajectory_stats"] = compare_arrays([ref_stats], [np.asarray([row["stats"] for row in rows])])
    report = dict(
        **identity(args),
        scripts=scripts((*SOURCES, "active_profile")),
        arm=args.arm,
        remat=args.remat,
        inline=args.inline,
        chain=args.chain,
        jaxlib=jaxlib.__version__,
        jaxlib_git=jaxlib.version._git_hash,
        flags={
            k: os.environ.get(k)
            for k in (
                "XLA_FLAGS",
                "JAX_CPU_ENABLE_ASYNC_DISPATCH",
                "PJRT_NPROC",
                "NPROC",
                "TF_NUM_INTRAOP_THREADS",
                "TF_NUM_INTEROP_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "JAX_COMPILATION_CACHE_DIR",
            )
        },
        inputs=[r[3] for r in records],
        weights_sha=args.weights_sha,
        input_tree_sha=input_sha,
        compile_s=compilation_s,
        temp_bytes=temp_bytes,
        hlo=hlo,
        median_wall_s=float(np.median([r["wall_s"] for r in rows])),
        median_cpu_s=float(np.median([r["cpu_s"] for r in rows])),
        rows=rows,
        stats=trained.tolist(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        total_wall_s=time.perf_counter() - started,
        total_cpu_s=time.process_time(),
        threads_before=len(before),
        threads_after=len(threads),
        idle_threads=thread_delta(idle0, idle1, thread_names(idle1)),
        threads=threads,
        cpu_percent=utilization,
        result_leaves=len(outputs),
        gradient_trace_leaves=len(grads),
        result=sha(result_path.read_bytes()),
        numerical_digest=array_digest(all_arrays),
        comparisons=checks,
    )
    verify(report["peak_mib"] < args.memory_cap_mib, "probe memory cap")
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("done", args.output.name, report["median_wall_s"], report["median_cpu_s"], checks, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=14)
    p.add_argument("--arm", choices=("direct", "feedback"), default="feedback")
    p.add_argument("--rate", type=float, default=5e-4)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--chain", action="store_true", help="Advance the actual optimizer state on each timed call")
    p.add_argument("--memory-cap-mib", type=int, default=2048)
    p.add_argument("--remat", action="store_true")
    p.add_argument("--inline", action="store_true")
    p.add_argument("--pjrt-nproc", type=int)
    p.add_argument("--xla-flags", default="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    p.add_argument("--weights", type=Path)
    p.add_argument("--weights-sha")
    p.add_argument("--reference", type=Path)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
