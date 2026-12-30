"""Single real D15 optimizer interval. Separate free and authorized Slurm probes."""

import json
import os
import platform
import re
import socket
import sys
import time
import traceback
from pathlib import Path

START = time.perf_counter()


def environment(key):
    """Do not initialize JAX before checking host, identity and memory reservation."""
    host = socket.gethostname().split(".")[0]
    version, backend, mode, phase, width, origin, serial = key.split("-")
    job = os.getenv("SLURM_JOB_ID")
    reserved = bool(job) and os.getenv("D15_RESERVED") == job and backend == "gpu"
    if (
        (job and not reserved)
        or not re.fullmatch(r"r\d\d-(cpu|formal|gpu)-(prefix|base)-(P|A)-(3|8|16|32)-(pilot|P5)-\d\d", key)
        or not 1 <= len(os.sched_getaffinity(0)) <= (2 if reserved else 1)
        or (phase == "P" and origin != "pilot")
    ):
        raise ValueError("invalid isolated probe")
    if reserved:
        import d15_reserved

        d15_reserved.guard(host, version, origin, serial)
    elif backend == "gpu":
        if (
            host not in ("ibc13b02n04", "gln01")
            or os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1")
            or os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false"
            or float(os.environ["XLA_CLIENT_MEM_FRACTION"]) > 0.25
        ):
            raise ValueError("expected bounded gln01")
    elif not re.fullmatch("ibtest0[1-4]", host):
        raise ValueError("free CPU only")
    return dict(
        version=version,
        backend=backend,
        mode=mode,
        phase=phase,
        width=int(width),
        origin=origin,
        key=key,
        host=host,
        pid=os.getpid(),
        cpus=list(os.sched_getaffinity(0)),
        job=job,
    )


def parent(plan, train, ready, cfg):
    """Read the signed P only. Even an autonomous test may not import any J/F model."""
    from research.monthly_coarse_graining import teacher50_store as store
    from research.monthly_coarse_graining.delivery_capture import verify
    from research.monthly_coarse_graining.joint_common import fingerprint

    initial = train.template(plan.STAGES["P1"])
    verify(fingerprint(initial[0]) == ready["identity"]["random"], "different initialization")
    if cfg["phase"] == "P":
        return initial[0], dict(key="random", seed=plan.INIT)
    pilot = cfg["origin"] == "pilot"
    start = os.environ["D15_TRIAL"] if pilot else "train-01"
    key = "P1" if pilot else "P5"
    base = plan.OUT / start / key / "fit"
    record, pin = store.sealed(base / "release", ready["stages"]["P1"] if pilot else None)
    c = record["config"]
    _, order = plan.schedule(key, pilot)
    verify(
        c["identity"] == ready["identity"]
        and c["key"] == key
        and c["order"] == order
        and c["pilot"] == pilot
        and c["run"] == start,
        "parent identity",
    )
    path = train.ledger.batch_path(base, len(order))
    verify(plan.pool.digest(path) == record["last"], "last receipt")
    row = plan.jread(path)
    p, m = train.ledger.restore(base, row, initial)
    verify(fingerprint(p) == record["weights"] and row["step"] == record["adam"], "weights or step")
    return p, dict(key=key, source=start, pin=pin, state=row["state"], adam=row["step"])


def profile(interval, dest):
    """Capture part of a single warm annual segment. No profiling overhead enters timing."""
    import threading

    import jax

    log = dest / "trace"
    result = {}

    def stop():
        try:
            jax.profiler.stop_trace()
        except Exception as e:
            result["stop_error"] = str(e)

    try:
        jax.profiler.start_trace(str(log))
    except Exception as e:
        return dict(start_error=str(e))
    start = time.perf_counter()
    thread = threading.Timer(0.20, stop)
    thread.start()
    try:
        row = jax.block_until_ready(interval.built["warm"](*interval.hot_args))
        row[0].throw()
    finally:
        thread.join()
    result.update(
        elapsed_s=time.perf_counter() - start,
        target_s=0.20,
        files={str(f.relative_to(dest)): f.stat().st_size for f in log.rglob("*") if f.is_file()},
    )
    return result


def load_jax():
    """The existing GPU stack predates the top-level enable_x64 export."""
    import jax

    if not hasattr(jax, "enable_x64"):
        jax.enable_x64 = jax.experimental.enable_x64
    return jax


def run(key):
    cfg = environment(key)
    jax = load_jax()
    import d15_interval
    import d15_prefix
    import jaxlib
    import numpy as np
    import optax

    import jax_orchidee
    from jax_orchidee.runners.run_identity import _source_digest
    from research.monthly_coarse_graining import d15_plan as plan
    from research.monthly_coarse_graining import d15_train as train
    from research.monthly_coarse_graining import forge_bench
    from research.monthly_coarse_graining import sapling_bench as bench
    from research.monthly_coarse_graining import sapling_io as io
    from research.monthly_coarse_graining import sapling_step as step
    from research.monthly_coarse_graining import teacher50_store as store
    from research.monthly_coarse_graining.delivery_capture import verify
    from research.monthly_coarse_graining.joint_common import fingerprint

    src = plan.TP.with_name(plan.TAG + "-device") / cfg["version"]
    folder = plan.OUT.with_name(plan.TAG + "-device")
    dest = folder / key
    verify(
        Path.cwd() == plan.WP == plan.pool.HERE.parents[1] == Path(jax_orchidee.__file__).resolve().parents[1]
        and _source_digest() == store.PACKAGE
        and dest.resolve() == dest
        and not dest.exists()
        and src == src.resolve() == Path(__file__).resolve().parent
        and all(Path(m.__file__).resolve().parent == src for m in [d15_prefix, d15_interval]),
        "source or isolated path",
    )
    device = jax.devices()[0]
    versions = (jax.__version__, jaxlib.__version__, optax.__version__)
    expected = ("0.10.1", "0.10.1", "0.2.8") if cfg["backend"] == "formal" else ("0.4.38", "0.4.38", "0.2.5")
    verify(
        jax.config.jax_enable_x64
        and not jax.config.jax_disable_jit
        and len(jax.devices()) == 1
        and jax.default_backend() == ("gpu" if cfg["backend"] == "gpu" else "cpu")
        and versions == expected,
        "backend or stack",
    )
    if cfg["job"]:
        verify("V100" in device.device_kind, "not the approved accelerator")
    ready_path = plan.OUT / os.environ["D15_TRIAL"] / "ready.json"
    ready = plan.jread(plan.data.checked(ready_path, os.environ["D15_APPROVAL"]))
    ident = ready["identity"]
    verify(
        ident["source"] == plan.pool.source(*ident["source"])
        and ident["git"] == os.environ["ORCHIDEE_BENCH_GIT"]
        and plan.CONTRACT == ready["contract"] == plan.pool.digest(plan.pool.HERE / "D15_PROTOCOL.md"),
        "not the validated version",
    )
    dest.mkdir()
    r = dict(
        config=cfg,
        base=ident["git"],
        driver=os.environ["D15_PROBE"],
        proof=os.environ["D15_APPROVAL"],
        files=plan.pool.digest(src / "checks.sha256"),
        runtime=dict(
            versions=versions,
            device=device.device_kind,
            python=platform.python_version(),
            numpy=np.__version__,
            card=os.getenv("CUDA_VISIBLE_DEVICES"),
            proc=sys.executable,
        ),
        setup_s=time.perf_counter() - START,
    )
    print("started", cfg, r["runtime"], flush=True)
    try:
        catalog, index = io.sources()
        spec, order = plan.schedule(cfg["phase"] + "1")
        size = cfg["width"]
        sites = order[-1] if size == 3 else sum(order, [])[:size]
        verify(len(set(sites)) == size and set(sites) <= set(plan.pool.pool()), "training scope")
        p, context = parent(plan, train, ready, cfg)
        rate = train.rate(spec)
        opt = step.optimizer(rate).init(p)
        norm = jax.device_put(plan.pool.norm(catalog))
        verify(fingerprint(norm) == ident["norm"] and index["dataset"] == ident["dataset"], "normalization or roster")
        r.update(
            parent=context,
            dataset=index["dataset"],
            norm=fingerprint(norm),
            weights=fingerprint(p),
            initial=fingerprint(opt),
            stations=sites,
            lr=spec.rate,
            detach=spec.detach_days,
            seed=plan.INIT,
            interval=spec.step_years,
        )
        r["before_read_s"] = time.perf_counter() - START
        t = time.perf_counter()
        rows, pins = io.read(catalog, index, sites, cfg["phase"])
        r.update(read_s=time.perf_counter() - t, pins=pins)
        if cfg["version"] == "r05" and cfg["phase"] == "P":
            import d15_reserved

            t = time.perf_counter()
            r["rain"] = d15_reserved.align_rain(rows, dest, cfg, sites)
            r["paired_input_check_s"] = time.perf_counter() - t
        timer = d15_interval.Interval(spec, rate)
        blocks, r["input"] = timer.prepare(rows, 0)
        pipeline = (
            cfg["version"] in ("r03", "r05") and size == 8 and cfg["mode"] == "prefix" and cfg["origin"] == "pilot"
        )
        if not pipeline:
            del rows
        r["resident"] = bench.record_mem()
        r["build"] = timer.build
        r["replays"] = []
        # The unmodified runner and the prefix candidate each compile in a fresh interpreter.
        fast = cfg["mode"] == "prefix"
        with d15_prefix.lowering(fast):
            # At 32 stations keep a test-node CPU control to one cold real
            # update. There is no hot speed comparison for a control-only row.
            control_only = cfg["version"] == "r03" and size == 32 and cfg["backend"] == "cpu" and cfg["phase"] == "A"
            for idx in range(1 if control_only else 3):
                before = time.time()
                event, result = timer.run(blocks, p, opt, norm, width=size, defer=fast)
                event.update(start=before, stop=time.time(), replay=idx)
                r["replays"].append(event)
                print("step", event, flush=True)
                verify(
                    event["accepted"] and event["count"] == 1 and event["grad_norm"] > 0 and event["update_norm"] > 0,
                    "invalid update",
                )
                if idx == 0:
                    r["first_wall_s"] = time.perf_counter() - START
                    first = forge_bench.snapshot(result)
                    r["digest"] = store.saved(dest / "vectors.npz", first)
                else:
                    event["repeatability"] = forge_bench.compare(first, forge_bench.snapshot(result))
                    verify(event["repeatability"]["pass_1e8"], "identical input repeatability")
        r.update(memory=bench.record_mem(), input_pin=fingerprint(blocks))
        if "rain" in r:
            expected = r["rain"]["first"] if cfg["job"] else r["rain"]["first"][str(size)]
            verify(r["input_pin"] == expected, "paired P input still differs")
        if pipeline:
            import d15_reserved

            try:
                r["pipeline"] = d15_reserved.continuation(timer, rows, blocks, result, p, opt, norm, dest)
            except Exception:
                r["pipeline"] = dict(failure=traceback.format_exc())
            del rows
            r["pipeline_memory"] = bench.record_mem()
            if "rain" in r and "input" in r["pipeline"]:
                verify(r["rain"]["second"] == r["pipeline"]["input"], "P continuation mismatch")
        if fast:
            r["root_check"] = d15_prefix.exercise()
        if cfg["backend"] == "gpu" and size == 8 and cfg["phase"] == "A" and cfg["origin"] == "pilot":
            if cfg["version"] == "r05":
                # r03 completed the three measured intervals but stopped in a
                # separate CUPTI replay. Do not arm the tracer a second time.
                import gzip
                import hashlib

                r["profile"] = dict(skip="separate r03 replay failed in CUPTI-enabled execution")
                try:
                    text = timer.built["warm"].as_text().encode()
                    buf = gzip.compress(text, compresslevel=1, mtime=0)
                    with (dest / "warm.hlo.gz").open("xb") as f:
                        f.write(buf)
                    r["profile"].update(warm_hlo=hashlib.sha256(buf).hexdigest(), bytes=len(text))
                except Exception as exc:
                    r["profile"]["export_error"] = str(exc)
            else:
                r["profile"] = profile(timer, dest)
        r["wall_s"] = time.perf_counter() - START
        pin = store.seal(dest, r)
        store.sealed(dest, pin)
        print("signed", key, pin, r["wall_s"], flush=True)
    except BaseException:
        r.update(traceback=traceback.format_exc(), wall_s=time.perf_counter() - START)
        with (dest / "failure.json").open("xb") as f:
            f.write(json.dumps(r, indent=2).encode())
        raise


if __name__ == "__main__":
    run(*sys.argv[1:])
