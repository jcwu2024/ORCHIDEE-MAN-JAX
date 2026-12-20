"""Resource-only single-site test for explicitly streamed, full-horizon adjoints."""

import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import training_timing as bench
from .compact_run import measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

EXTRA = ("training_stream", "training_stream_bench")
NOTE = Path(__file__).with_name("SCALE2_STREAM.md")


def trial(a, r, proc, save):
    import jax
    import jaxlib
    import optax
    from jax.experimental.checkify import JaxRuntimeError

    import jax_orchidee

    from . import training_stream as stream

    dev = jax.devices()[0]
    module = Path(jax_orchidee.__file__).resolve()
    verify(
        module == (Path.cwd() / "jax_orchidee/__init__.py").resolve()
        and jax.default_backend() == dev.platform == a.platform
        and jax.config.jax_enable_x64
        and sorted(proc.cpu_affinity()) == sorted(a.cpus),
        "identity or precision",
    )
    r.update(
        python=sys.executable,
        module=str(module),
        host=platform.platform(),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        optax=optax.__version__,
        numpy=np.__version__,
        device=dev.device_kind,
        backend=dev.platform,
        x64=True,
        cpus=proc.cpu_affinity(),
    )
    r["mem"]["init"] = bench.memory(proc, dev)
    (initial, (item,), r["inputs"]), r["load"] = measured(bench.data.load, a.inputs, a.years, 1)
    r["input_bytes"] = sum(int(x.nbytes) for x in jax.tree.leaves(item))
    oracle = json.loads((a.scratch / bench.oracle_key(a) / "control.json").read_bytes())
    verify(oracle["source"] == scripts(bench.SOURCES), "stream reference code mismatch")
    r["mem"]["loaded"] = bench.memory(proc, dev)
    save("compile")
    runner, r["build"] = measured(stream.Stream, initial, item, a.block)
    r.update(blocks=runner.count, kernels=runner.build)
    print("blocks", runner.count, "build", runner.build, flush=True)
    init, apply = bench.core.optimizer()
    moments = jax.block_until_ready(init(initial[0]))
    r["mem"]["compiled"] = bench.memory(proc, dev)

    def step():
        return apply(initial[0], moments, (runner.differentiate(initial, item),))

    def forecast():
        return runner.predict(initial, item[:4])

    r["timing"] = {}
    result = {}
    for name, fn in (("forward", forecast), ("step", step)):
        save("run_" + name)
        tab = r["timing"][name] = dict(warm=[])
        result[name], tab["first"] = measured(fn)
        print(name, "first", tab["first"], flush=True)
        for i in range(a.repeat):
            result[name], tim = measured(fn)
            tab["warm"].append(tim)
            print(name, "warm", i + 1, tim, flush=True)
        tab["stats"] = bench.describe(tab["warm"], a.years, 1)
        r["mem"]["warm_" + name] = bench.memory(proc, dev)
    save("verify")
    snap = bench.core.snapshot(result["step"], (result["forward"],))
    r["size"] = dict(
        rows=1, per_gradient=int(snap["gradient"].shape[1]), daily=list(snap["obs"].shape), fields=len(snap)
    )
    r["max_live"] = float(snap["stats"][0, 7])
    r["parity"] = bench.control(a, r, snap)
    print("parity", r["parity"], flush=True)
    del snap
    if a.invalid:
        r["rejected"] = {}
        for late, word in ((False, "USDA2"), (True, "non-consecutive source clock")):
            site, column, params, days, target = item
            if late:
                clocks = days.end_clock.copy()
                clocks[-1] += 48
                days = days._replace(end_clock=clocks)
            else:
                site = site._replace(heat=site.heat._replace(njsc=np.zeros_like(site.heat.njsc)))
            try:
                runner.differentiate(initial, (site, column, params, days, target))
            except JaxRuntimeError as exc:
                verify(word in str(exc), "unexpected negative control")
                r["rejected"][word] = str(exc)
            else:
                raise ValueError("bad input reached optimizer boundary")
    r["mem"]["final"] = bench.memory(proc, dev)
    verify(
        r["parity"]["passed"]
        and r["source"] == scripts(bench.SOURCES + EXTRA)
        and r["extension"] == sha(NOTE.read_bytes()),
        "parity or provenance",
    )


def run(a):
    start, cpu = perf_counter(), process_time()
    a.oracle = False
    a.mode = "stream"
    a.batch = 1
    verify(a.block > 0, "positive block")
    bench.validate(a)
    proc = psutil.Process()
    proc.cpu_affinity(a.cpus)
    dest = a.output
    dest.mkdir(parents=True, exist_ok=False)
    r = dict(
        years=a.years,
        batch=1,
        mode=a.mode,
        platform=a.platform,
        repeat=a.repeat,
        block=a.block,
        invalid=a.invalid,
        oracle=False,
        purpose=bench.data.PURPOSE,
        command=sys.argv,
        created=datetime.now(timezone.utc).isoformat(),
        physics=bench.data.long_panel.PHYSICS,
        git=os.getenv("ORCHIDEE_BENCH_GIT") or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source=scripts(bench.SOURCES + EXTRA),
        plan=sha(bench.data.PLAN.read_bytes()),
        extension=sha(NOTE.read_bytes()),
        mem=dict(start=bench.memory(proc)),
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
                "XLA_CLIENT_MEM_FRACTION",
                "XLA_FLAGS",
                "JAX_COMPILATION_CACHE_DIR",
            )
        },
    )

    def save(stage):
        r.update(status=stage, cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
        write(dest / "run.json", r)

    save("start")
    try:
        if a.platform == "gpu":
            r["initial_gpu"] = bench.gpu_state()
        trial(a, r, proc, save)
        if a.platform == "gpu":
            r["final_gpu"] = bench.gpu_state()
    except Exception:
        r["failure"] = traceback.format_exc()
        r["failed_at"] = r["status"]
        r["mem"]["failure"] = bench.memory(proc)
        save("failed")
        raise
    save("passed")
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "output", "scratch"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--years", type=int, required=True)
    cli.add_argument("--block", type=int, default=365)
    cli.add_argument("--repeat", type=int, default=3)
    cli.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    cli.add_argument("--cpus", type=int, nargs="+", required=True)
    cli.add_argument("--invalid", action="store_true")
    run(cli.parse_args())
