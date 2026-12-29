"""D14 dedicated free-node entry. No Slurm submission, original campaign writes or public test access."""

import argparse
import os
import platform
import re
import socket
import sys
import time
import traceback
from pathlib import Path

START = time.time()
CPU_START = time.process_time()


def parse(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key")
    p.add_argument("task", choices=["prepare", "measure", "cycle"])
    p.add_argument("--arm", choices=["m96", "intraday", "wide", "wideatt"], default="intraday")
    p.add_argument("--origin", choices=["J", "random"], default="J")
    p.add_argument("--mapping", choices=["original", "single", "vmap"], default="single")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--sites", type=int, default=4)
    p.add_argument("--years", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--phase", choices=["P", "J", "A", "F", "eval"], default="F")
    p.add_argument("--growth", action="store_true")
    p.add_argument("--tail", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--prefetch", action="store_true")
    p.add_argument("--passage", action="store_true")
    a = p.parse_args(args)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,42}", a.key):
        p.error("unique probe name")
    if len(set(a.seeds)) != len(a.seeds) or not set(a.seeds) <= {17, 71, 43, 101}:
        p.error("independent initialization list")
    if a.task == "prepare":
        return a
    if len(a.seeds) > 1 and a.mapping != "vmap":
        p.error("one loss and Adam per model")
    if a.origin == "J" and (a.arm not in ("m96", "intraday") or not set(a.seeds) <= {17, 71}):
        p.error("only previously verified endpoints")
    if a.strict and a.phase != "eval":
        p.error("strict supplement is for evaluation")
    if a.growth and (a.mapping == "original" or (a.phase not in ("A", "F") and not a.passage) or a.years % 5):
        p.error("five-year endpoint")
    if not (1 <= a.sites <= 16 and 1 <= a.years <= 50 and a.sites * len(a.seeds) <= 32):
        p.error("small sample bounds")
    if a.task == "measure":
        if a.passage or a.prefetch:
            p.error("cycle options")
        if a.phase == "P" or not 1 <= a.repeat <= 4 or a.years > ({"J": 2, "A": 5, "F": 5, "eval": 5}[a.phase]):
            p.error("short repeated measurements only")
        if a.phase == "A" and a.mapping == "original":
            p.error("no old A")
    else:
        a.repeat = 0
        if a.mapping == "original" or a.phase == "eval" or a.sites * len(a.seeds) * a.years > 200:
            p.error("one bounded data batch")
        if a.phase == "P" and a.origin != "random":
            p.error("P starts at random weights")
        if a.passage:
            if a.phase != "P" or a.years not in (5, 10) or a.sites > 4 or len(a.seeds) > 2:
                p.error("short P, J, A, F passage")
        elif a.years not in {"P": (1, 2, 5), "J": (2,), "A": (5, 10, 50), "F": (50,)}[a.phase]:
            p.error("incomplete cycle")
    return a


def enter(a):
    host = socket.gethostname().split(".")[0]
    backend = os.environ["SAPLING_ENV"]
    ready = (backend in ("cpu", "d13") and re.fullmatch("ibtest0[1-4]", host)) or (
        backend == "gpu"
        and host in ("ibc13b02n04", "gln01")
        and os.getenv("CUDA_VISIBLE_DEVICES") in ("0", "1")
        and os.getenv("XLA_PYTHON_CLIENT_PREALLOCATE") == "false"
        and float(os.environ["XLA_CLIENT_MEM_FRACTION"]) <= 0.25
    )
    if not ready or os.getenv("SLURM_JOB_ID") or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("dedicated small-check launcher only")
    import jax

    shim = not hasattr(jax, "enable_x64")
    if shim:
        jax.enable_x64 = jax.experimental.enable_x64
    import jaxlib
    import numpy as np
    import optax

    import jax_orchidee
    from jax_orchidee.runners.run_identity import _source_digest

    from . import sapling_io as io
    from . import sapling_plan as plan
    from . import teacher50_store as store
    from .delivery_capture import verify

    verify(
        Path.cwd() == plan.WP == plan.pool.HERE.parents[1] == Path(jax_orchidee.__file__).resolve().parents[1]
        and _source_digest() == store.PACKAGE,
        "package mismatch",
    )
    verify(
        jax.config.jax_enable_x64
        and not jax.config.jax_disable_jit
        and len(jax.devices()) == 1
        and jax.default_backend() == ("gpu" if backend == "gpu" else "cpu"),
        "backend",
    )
    versions = (jax.__version__, jaxlib.__version__, optax.__version__)
    verify(
        versions == (("0.10.1", "0.10.1", "0.2.8") if backend == "d13" else ("0.4.38", "0.4.38", "0.2.5")),
        "JAX or optimizer",
    )
    dest = plan.OUT / a.key
    verify(dest.resolve() == dest and dest.parent.is_dir() and not dest.exists(), "output isolation")
    dest.mkdir()
    r = dict(
        config=vars(a),
        runtime=dict(
            host=host,
            core=sorted(os.sched_getaffinity(0)),
            env=backend,
            versions=versions,
            numpy=np.__version__,
            python=platform.python_version(),
            exe=sys.executable,
            jax_orchidee=jax_orchidee.__file__,
            start=START,
            argv=sys.argv,
            device=jax.devices()[0].device_kind,
            flags={
                k: v for k, v in os.environ.items() if k.startswith(("JAX_", "XLA_", "OMP_", "MKL_", "CUDA_VISIBLE"))
            },
            enable_x64_alias=shim,
            git=os.environ["ORCHIDEE_BENCH_GIT"],
            protocol=plan.PROTOCOL,
            sources={x.name: plan.pool.digest(x) for x in sorted(plan.pool.HERE.glob("sapling*")) if x.is_file()},
            physics=plan.pool.PHYSICS,
            shards=plan.d13.prior.d11.SHARDS,
        ),
    )
    print("started", backend, versions, jax.devices(), a, flush=True)
    try:
        import jax.numpy as jnp

        from . import sapling_bench as bench

        verify(jnp.ones((), dtype=jnp.float64).dtype == jnp.float64, "precision")
        r["setup_s"] = time.time() - START
        catalog, index = io.sources()
        r["dataset"] = index["dataset"]
        if a.task == "prepare":
            r["controls"] = {}
            for arm in (a.arm,):
                for seed in a.seeds:
                    path = plan.TP / "fixtures" / f"{arm}-{seed}"
                    _, meta = io.random_archive(arm, seed, write=not path.exists())
                    r["controls"][f"{arm}-{seed}"] = meta
                    if (arm, seed) in plan.PINS:
                        _, r["controls"][f"J-{arm}-{seed}"] = io.trained(arm, seed)
            r["catalog"] = list(
                zip([x.phase for x in plan.curriculum()], [x.opportunities for x in plan.curriculum()], strict=True)
            )
        else:
            weights, r["parents"] = io.inspect(a.arm, a.seeds, a.origin)
            r["weights_s"] = time.time() - START - r["setup_s"]
            r["parameters"] = plan.SIZES[a.arm][2]
            rows, r["batch"] = io.read_once(catalog, index, a.phase, a.sites, a.tail)
            print("loaded", r["batch"]["sites"], r["batch"]["read_s"], flush=True)
            if a.task == "cycle":
                from . import sapling_cycle

                sapling_cycle.run(a, dest, r, rows, weights, catalog, index)
            else:
                bench.measure(a, dest, r, rows, weights, catalog)
        r.update(wall_s=time.time() - START, cpu_s=time.process_time() - CPU_START)
        print("completed", a.key, store.seal(dest, r), r["wall_s"], flush=True)
    except BaseException as e:
        r.update(reason=str(e), traceback=traceback.format_exc(), wall_s=time.time() - START)
        from .fit_horizon import write

        write(dest / "failure.json", r)
        raise


if __name__ == "__main__":
    enter(parse())
