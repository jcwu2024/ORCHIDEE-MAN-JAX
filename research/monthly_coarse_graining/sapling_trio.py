"""One G2 update at the signed first real batch. Never writes into a live execution tree."""

import json
import os
import platform
import re
import socket
import sys
import time
import traceback
from pathlib import Path

START = time.time()
CPU = time.process_time()
BASE = "b95c57ea90cfd3a25f1c911770b70e5c7f540c06"
READY = "446a863ed2accde1f07733e5167db64f06b05b3ecde55c58087fbbd84a26c5aa"
CONTROL = {
    43: "b52687e7bfa10fb6b84b427561fe1f2037a42f3b90123bc6880a0a8ff36c76a6",
    17: "575294006b8a9d1a22c8d42aa6d7c4c9609dc336d8f6088be0989feeb37f15a7",
    71: "e33f37874685b072890095606c025db7af1592c0ba4acc0f8a1edfd592c954fd",
}


def lanes(backend, lane, host):
    if backend == "gpu" and lane == "all" and host in ("ibc13b02n04", "gln01"):
        return list(CONTROL)
    if backend == "cpu" and lane in ("43", "17", "71") and re.fullmatch("ibtest0[1-4]", host):
        return [int(lane)]
    raise ValueError("test nodes only")


def reserved(env, host, key, lane):
    """Only the separate one-card, fixed-size Slurm measurement; never used to dispatch."""
    if env.get("SAPLING_RESERVED") != "1":
        if env.get("SLURM_JOB_ID"):
            raise ValueError("test nodes only")
        return None
    if not (
        key == "trio-gpu-all-90"
        and lane == "all"
        and env.get("SAPLING_ENV") == "gpu"
        and env.get("SLURM_JOB_PARTITION") == "gnall"
        and re.fullmatch(r"ibc13b0[23]n[0-9]{2}", host)
        and host != "ibc13b02n04"
        and all(env.get(k, "").isdigit() for k in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
        and not env.get("SLURM_ARRAY_TASK_ID")
        and env.get("SLURM_JOB_NUM_NODES") == "1"
        and env.get("SLURM_NTASKS") == "1"
        and env.get("SLURM_CPUS_PER_TASK") == "2"
        and all(re.fullmatch("[0-7]", env.get(k, "")) for k in ("CUDA_VISIBLE_DEVICES", "SAPLING_GPU_INDEX"))
    ):
        raise ValueError("not the single D14 timing allocation")
    return {
        k: env[k]
        for k in (
            "SLURM_JOB_ID",
            "SLURM_JOB_PARTITION",
            "SAPLING_GPU_INDEX",
            "SLURM_CPUS_PER_TASK",
            "SLURM_STEP_ID",
            "CUDA_VISIBLE_DEVICES",
        )
    }


def run(key, lane):
    backend = os.environ["SAPLING_ENV"]
    host = socket.gethostname().split(".")[0]
    allocation = reserved(os.environ, host, key, lane)
    if allocation:
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {available[0]})
        allocation["affinity"] = available
    seeds = list(CONTROL) if allocation else lanes(backend, lane, host)
    parallel = backend == "gpu"
    if (
        len(os.sched_getaffinity(0)) != 1
        or (not allocation and key.endswith("-90"))
        or not re.fullmatch("trio-" + backend + "-" + lane + "-[0-9]{2}", key)
    ):
        raise ValueError("probe identity")
    if parallel and (
        (not allocation and os.getenv("CUDA_VISIBLE_DEVICES") not in ("0", "1"))
        or os.getenv("XLA_PYTHON_CLIENT_PREALLOCATE") != "false"
        or float(os.environ["XLA_CLIENT_MEM_FRACTION"]) > 0.25
    ):
        raise ValueError("GPU limits")
    import jax

    if not hasattr(jax, "enable_x64"):
        jax.enable_x64 = jax.experimental.enable_x64
    import jaxlib
    import numpy as np
    import optax

    import jax_orchidee
    from jax_orchidee.runners.run_identity import _source_digest
    from research.monthly_coarse_graining import canopy_data as data
    from research.monthly_coarse_graining import (
        sapling_io as io,
    )
    from research.monthly_coarse_graining import (
        sapling_plan as plan,
    )
    from research.monthly_coarse_graining import (
        sapling_training as training,
    )
    from research.monthly_coarse_graining import (
        teacher50_store as store,
    )
    from research.monthly_coarse_graining.delivery_capture import verify
    from research.monthly_coarse_graining.joint_common import fingerprint

    suffix = "-gn" if allocation else "-trio"
    work = plan.TP.with_name(plan.TAG + suffix)
    folder = plan.OUT.with_name(plan.TAG + suffix)
    dest = folder / key
    verify(
        Path.cwd() == plan.WP == plan.pool.HERE.parents[1] == Path(jax_orchidee.__file__).resolve().parents[1]
        and _source_digest() == store.PACKAGE,
        "execution source",
    )
    verify(
        os.environ["ORCHIDEE_BENCH_GIT"] == BASE
        and folder.resolve() == folder
        and Path(__file__).resolve().parent == work
        and dest.resolve() == dest
        and not dest.exists(),
        "isolated output",
    )
    verify(
        jax.config.jax_enable_x64
        and not jax.config.jax_disable_jit
        and len(jax.devices()) == 1
        and jax.default_backend() == backend,
        "backend",
    )
    version = (jax.__version__, jaxlib.__version__, optax.__version__)
    verify(version == ("0.4.38", "0.4.38", "0.2.5"), "paired package versions")
    dest.mkdir()
    r = dict(
        config=dict(
            key=key,
            arm="intraday",
            seeds=seeds,
            origin="F1",
            mapping="vmap" if parallel else "single",
            years=50,
            sites=4,
            growth=True,
            epoch=2,
            phase="F",
            prefetch=True,
        ),
        runtime=dict(
            host=host,
            core=sorted(os.sched_getaffinity(0)),
            start=START,
            pid=os.getpid(),
            env=backend,
            versions=version,
            numpy=np.__version__,
            python=platform.python_version(),
            exe=sys.executable,
            device=jax.devices()[0].device_kind,
            flags={
                k: v for k, v in os.environ.items() if k.startswith(("JAX_", "XLA_", "OMP_", "MKL_", "CUDA_VISIBLE"))
            },
            git=BASE,
            driver=os.environ["TRIO_COMMIT"],
            driver_sha256=plan.pool.digest(Path(__file__)),
            physics=plan.pool.PHYSICS,
            shards=plan.d13.prior.d11.SHARDS,
            protocol=plan.PROTOCOL,
            contract=training.CONTRACT,
            ready=READY,
        ),
    )
    if allocation:
        r["runtime"]["allocation"] = allocation
    print("starting", backend, r["runtime"]["pid"], seeds, r["runtime"]["device"], flush=True)
    try:
        from research.monthly_coarse_graining import (
            sapling_bench as bench,
        )
        from research.monthly_coarse_graining import (
            sapling_cycle as cycle,
        )
        from research.monthly_coarse_graining import (
            sapling_step as step,
        )

        class Timed(bench.Timers):
            def run(self, key, fn, args):
                before = time.time()
                if key.startswith("adam-"):
                    self.gradient = args[2]
                out, elapsed = super().run(key, fn, args)
                calls = r["raw"]
                calls.append(dict(key=key, start=before, stop=time.time(), kernel_s=elapsed))
                if len(calls) % 10 == 0:
                    print("years", len(calls), "elapsed", round(time.time() - START, 2), flush=True)
                return out, elapsed

        r["setup_s"] = time.time() - START
        ready = json.loads(data.checked(plan.OUT / "check-01/ready.json", READY).read_bytes())
        ident = ready["identity"]
        verify(
            ident["git"] == BASE and ident["method"] == plan.pool.source(*ident["method"]),
            "different training implementation",
        )
        catalog, index = io.sources()
        r["dataset"] = index["dataset"]
        spec = plan.stage("F", 2)
        schedule = training.schedule(2, False, 43)
        sites = schedule["order"][0]
        verify(
            spec.rate == 1e-4
            and spec.step_years == 50
            and spec.detach_days == 365
            and spec.shuffle == schedule["seed"]
            and len(sites) == 4,
            "original first batch",
        )
        norm = plan.pool.norm(catalog)
        params, moments = [], []
        r["parents"] = {}
        r["control"] = {}
        for seed in seeds:
            p, m, pin = training.origin(seed, "intraday")
            orig = ready["parents"][f"s{seed}-intraday"]
            verify(
                orig["weights"] == fingerprint(p) and orig["moments"] == fingerprint(m) and orig["pin"] == pin, "not F1"
            )
            r["parents"][str(seed)] = orig
            root = plan.OUT / "cpu-01" / training.name(seed, "intraday", 2) / "fit"
            actual = json.loads(data.checked(root / "batch-001.json", CONTROL[seed]).read_bytes())
            verify(
                actual["sites"] == sites
                and actual["step"] == orig["count"] + 1
                and actual["updates"] == 1
                and actual["job"] == "17784394",
                "not the production comparison",
            )
            r["control"][str(seed)] = CONTROL[seed]
            params.append(p)
            moments.append(m)
        r["parent_s"] = time.time() - START - r["setup_s"]
        now = time.perf_counter()
        rows, pins = io.read(catalog, index, sites, "F")
        r["batch"] = dict(sites=sites, shards=pins, read_s=time.perf_counter() - now, normalization=fingerprint(norm))
        verify(actual["inputs"] == pins, "different shards")
        now = time.perf_counter()
        p, m, norm = jax.block_until_ready(
            (step.joined(params, parallel), step.joined(moments, parallel), jax.device_put(norm))
        )
        r["prepare_s"] = time.perf_counter() - now
        timer = Timed(r)
        print("loaded", r["batch"], "wall", round(time.time() - START, 1), flush=True)
        q, v, end, b = cycle.advance(
            spec, 50, rows, p, m, norm, timer, parallel=parallel, n=len(seeds), hidden=96, growth=True, prefetch=True
        )
        r["update_done_s"] = time.time() - START
        r["batch_report"] = b
        counts = [r["parents"][str(seed)]["count"] for seed in seeds]
        verify(
            b["begin_count"] == counts
            and b["end_count"] == [i + 1 for i in counts]
            and b["step_count"] == [1] * len(seeds)
            and len(b["anchors"]) == 10
            and all(
                x["clock"] == i * 17520 and x["weight"] == float(i % 5 == 0) and all(x["alive"])
                for i, x in enumerate(b["segments"], 1)
            )
            and len(b["segments"]) == 50
            and len(r["raw"]) == 51,
            "not three independent valid 50-year updates",
        )
        (event,) = b["intervals"]
        verify(
            all(a[0] > 0 and g[0] > 0 for a, g in zip(event["step_norm"], event["grad_norm"], strict=True)),
            "zero update",
        )
        bench.capture(dest, r, "vectors", dict(weights=q, adam=v, grad=timer.gradient, carry=end), parallel, len(seeds))
        r["wall_s"] = time.time() - START
        r["cpu_s"] = time.process_time() - CPU
        print("completed", key, store.seal(dest, r), r["wall_s"], flush=True)
    except BaseException as ex:
        r.update(reason=str(ex), traceback=traceback.format_exc(), wall_s=time.time() - START)
        with (dest / "failure.json").open("xb") as f:
            f.write(data.encoded(r))
        raise


if __name__ == "__main__":
    run(*sys.argv[1:])
