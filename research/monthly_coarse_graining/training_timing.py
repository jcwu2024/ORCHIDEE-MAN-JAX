"""Measure complete, synchronized, disposable full-gradient steps. No fitted weights are exported."""

import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import training_data as data
from . import training_probe as core
from .compact_run import compile_checked, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

SOURCES = data.SOURCES + ("training_probe", "training_timing")
MIB = 2**20


def describe(records, years, batch):
    out = {}
    for k in ("wall_s", "cpu_s"):
        values = [r[k] for r in records]
        out[k] = dict(median=float(np.median(values)), minimum=min(values), maximum=max(values))
    t = out["wall_s"]["median"]
    return dict(**out, per_example_s=t / batch, simulated_years_s=years * batch / t)


def memory(proc, device=None):
    mem = proc.memory_info()
    if hasattr(mem, "peak_wset"):
        peak = mem.peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    device_stats = device.memory_stats() if device else None
    return dict(
        rss_mib=mem.rss / MIB,
        peak_mib=peak / MIB,
        system_free_mib=psutil.virtual_memory().available / MIB,
        device={k: int(v) for k, v in (device_stats or {}).items() if isinstance(v, int)},
    )


def gpu_state():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.free,utilization.gpu",
            "--format=csv",
        ],
        text=True,
        timeout=10,
    ).strip()


def validate(a):
    data.roster(a.years, a.batch)
    verify(a.repeat >= 1 and a.block >= 0 and (not a.block or (a.years * 365) % a.block == 0), "invalid measurement")
    verify(a.mode != "legacy" or (a.years == 6 and not a.block), "legacy shape")
    verify(
        a.mode != "threads" or (a.batch >= 2 and a.platform == "cpu" and len(a.cpus) == a.batch), "threaded CPU shape"
    )
    verify(len(a.cpus) == len(set(a.cpus)) and min(a.cpus) >= 0, "affinity")
    if a.oracle:
        verify(
            a.mode in ("legacy", "serial") and not a.block and a.platform == "cpu" and len(a.cpus) == 1,
            "only serialized CPU controls can supply references",
        )
        if a.years == 6 and a.batch <= 2:
            verify(a.mode == "legacy", "six-year oracle requires checked_control")
    verify("tmp" in a.scratch.resolve().parts, "comparison vectors are temporary only")


def oracle_key(a):
    return f"y{a.years}-b{a.batch}"


def control(a, record, snapshot):
    folder = a.scratch / oracle_key(a)
    meta = folder / "control.json"
    binary = folder / "vectors.npz"
    common = dict(
        years=a.years,
        batch=a.batch,
        inputs=record["inputs"],
        plan=record["plan"],
        physical=record["physics"],
        rate=core.RATE,
    )
    if a.oracle:
        folder.mkdir(parents=True, exist_ok=False)
        with binary.open("xb") as stream:
            np.savez(stream, **snapshot)
        write(meta, dict(binding=common, sha=sha(binary.read_bytes()), control=a.output.name, source=record["source"]))
    check = json.loads(meta.read_bytes())
    verify(check["binding"] == common and check["sha"] == sha(binary.read_bytes()), "wrong oracle")
    with np.load(binary, allow_pickle=False) as f:
        ref = dict(f)
    return dict(reference=check["control"], binding=sha(meta.read_bytes()), **core.compare(ref, snapshot))


def run(a, r, proc, save):
    import jax
    import jaxlib
    import optax

    import jax_orchidee

    verify(Path(jax_orchidee.__file__).resolve() == (Path.cwd() / "jax_orchidee/__init__.py").resolve(), "wrong module")
    dev = jax.devices()[0]
    verify(
        jax.default_backend() == dev.platform == a.platform and jax.config.jax_enable_x64,
        "unexpected platform or precision",
    )
    r.update(
        python=sys.executable,
        module=jax_orchidee.__file__,
        host=platform.platform(),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        optax=optax.__version__,
        numpy=np.__version__,
        device=dev.device_kind,
        backend=dev.platform,
        x64=True,
        cpus=proc.cpu_affinity(),
        physical_cpus=psutil.cpu_count(logical=False),
        logical_cpus=psutil.cpu_count(),
    )
    verify(sorted(a.cpus) == sorted(r["cpus"]), "affinity mismatch")
    r["mem"]["init"] = memory(proc, dev)
    legacy = a.mode == "legacy"
    vector = a.mode == "vmap"
    (initial, items, r["inputs"]), r["load"] = measured(lambda: data.load(a.inputs, a.years, a.batch, legacy=legacy))
    verify(sum(int(x.size) for x in jax.tree.leaves(initial[0])) == core.N_PARAM, "network identity")
    r["input_bytes"] = sum(int(x.nbytes) for x in jax.tree.leaves(items))
    batch, r["transfer"] = measured(core.batch_layout, items, vector)
    del items
    r["mem"]["loaded"] = memory(proc, dev)
    init, step = core.optimizer()
    moments = jax.block_until_ready(init(initial[0]))
    save("loaded")
    r["timing"] = {}
    pool = ThreadPoolExecutor(max_workers=a.batch) if a.mode == "threads" else nullcontext()
    with pool as workers:
        for gradient in (False, True):
            name = "step" if gradient else "forward"
            stage = r["timing"][name] = {}
            args = batch if gradient else tuple(item[:4] for item in batch)
            fn = core.kernel(gradient=gradient, legacy=legacy, block=a.block, vector=vector)
            save("compile_" + name)
            exe, stage["build"] = compile_checked(fn, *initial, *args[0])
            r["mem"]["compiled_" + name] = memory(proc, dev)
            print(name, "temp MiB", round(stage["build"]["temp_bytes"] / MIB, 2), flush=True)
            save("run_" + name)

            def once(exe=exe, args=args, gradient=gradient):
                out = core.call(exe, initial, args, vector, workers)
                if gradient:
                    return step(initial[0], moments, out)
                return jax.block_until_ready(out)

            out, stage["first"] = measured(once)
            stage["warm"] = []
            print(name, "first", stage["first"], flush=True)
            for i in range(a.repeat):
                out, timing = measured(once)
                stage["warm"].append(timing)
                print(name, "warm", i + 1, timing, flush=True)
            stage["stats"] = describe(stage["warm"], a.years, a.batch)
            r["mem"]["warm_" + name] = memory(proc, dev)
            if not gradient:
                forecasts = jax.device_get(out)
                del out, exe, once
                continue
            snap = core.snapshot(out, forecasts)
            r["size"] = dict(
                rows=len(snap["loss"]),
                per_gradient=int(snap["gradient"].shape[1]),
                daily=list(snap["obs"].shape),
                fields=len(snap),
            )
            r["max_live"] = float(np.max(snap["stats"][:, 7]))
            if a.invalid:
                from jax.experimental.checkify import JaxRuntimeError

                r["rejected"] = {}
                for late, text in ((False, "USDA2"), (True, "non-consecutive source clock")):
                    try:
                        core.call(exe, initial, core.corrupt(batch, vector, late=late), vector, workers)
                    except JaxRuntimeError as exc:
                        verify(text in str(exc), "incorrect rejection")
                        r["rejected"][text] = str(exc)
                    else:
                        raise ValueError("invalid batch passed checks")
            r["parity"] = control(a, r, snap)
            del snap, exe, out, once
            print("parity", r["parity"], flush=True)
            verify(r["parity"]["passed"], "control mismatch")
    r["mem"]["final"] = memory(proc, dev)
    verify(r["source"] == scripts(SOURCES) and r["plan"] == sha(data.PLAN.read_bytes()), "source changed during probe")


def main(a):
    start, cpu = perf_counter(), process_time()
    validate(a)
    proc = psutil.Process()
    proc.cpu_affinity(a.cpus)
    dest = a.output
    dest.mkdir(parents=True, exist_ok=False)
    r = dict(
        mode=a.mode,
        purpose=data.PURPOSE,
        years=a.years,
        batch=a.batch,
        block=a.block,
        repeat=a.repeat,
        platform=a.platform,
        oracle=a.oracle,
        invalid=a.invalid,
        command=sys.argv,
        git=os.getenv("ORCHIDEE_BENCH_GIT") or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        created=datetime.now(timezone.utc).isoformat(),
        source=scripts(SOURCES),
        physics=data.long_panel.PHYSICS,
        plan=sha(data.PLAN.read_bytes()),
        mem=dict(start=memory(proc)),
        environment={
            k: os.getenv(k)
            for k in (
                "JAX_PLATFORMS",
                "JAX_ENABLE_X64",
                "PJRT_NPROC",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "XLA_FLAGS",
                "JAX_COMPILATION_CACHE_DIR",
                "XLA_CLIENT_MEM_FRACTION",
            )
        },
    )

    def save(status):
        r.update(status=status, cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
        write(dest / "run.json", r)

    save("started")
    try:
        if a.platform == "gpu":
            r["initial_gpu"] = gpu_state()
        run(a, r, proc, save)
        if a.platform == "gpu":
            r["final_gpu"] = gpu_state()
    except Exception:
        r["failure"] = traceback.format_exc()
        r["failed_at"] = r["status"]
        r["mem"]["failure"] = memory(proc)
        save("failed")
        raise
    save("passed")
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "scratch", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("batch", "years"):
        parser.add_argument("--" + k, type=int, required=True)
    parser.add_argument("--mode", choices=("serial", "legacy", "threads", "vmap"), required=True)
    parser.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--invalid", action="store_true")
    main(parser.parse_args())
