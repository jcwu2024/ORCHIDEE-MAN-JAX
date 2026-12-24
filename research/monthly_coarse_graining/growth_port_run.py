"""Run one frozen D3 continuation from a portable P3 package, independently of Slurm."""

import argparse
import os
import re
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from .delivery_capture import verify
from .growth_port_format import (
    FORMAT,
    HERE,
    MEM_MIB,
    Teacher,
    configure,
    digest,
    locked,
    manifest,
    peak_mib,
    read_json,
    write_json,
)

STATE = "checkpoint.json"


def initial(folder, meta):
    import jax
    import numpy as np

    from . import large_boundary, large_check, large_data, shared_fit

    scale = large_data.restore(meta["norm"])
    template = large_boundary.initialize(meta["model"], seed=meta["seed"])
    verify(meta["rate"] == large_check.RATE["joint"], "learning rate changed")
    init, update = shared_fit.optimizer(meta["rate"])
    step = meta["checkpoint"]
    p, norm, moments = restore(folder, step, template, scale, init, step["step"])
    jax.tree.map(np.testing.assert_array_equal, norm, scale)
    verify(sum(a.size for a in jax.tree.leaves(p)) == meta["parameters"], "parameter count")
    return p, norm, moments, init, update


def restore(folder, stamp, p, norm, init, expected_count):
    from . import shared_fit

    p, restored = shared_fit.load_tree(folder / "network.npz", stamp["network"], (p, norm))
    moments = shared_fit.load_tree(folder / "adam.npz", stamp["adam"], init(p))
    verify(int(moments[1][0].count) == expected_count, "Adam count shifted")
    return p, restored, moments


def latest(folder):
    items = sorted(p for p in folder.iterdir() if re.fullmatch(r"step-[0-9]{5}", p.name))
    return items[-1] if items else None


def resume(folder, progress, binding, steps, p, norm, moments, init, origin):
    from . import large_checkpoint

    item = latest(folder)
    committed = []
    if item is not None:
        stamp = read_json(item / STATE)
        n = stamp["completed"]
        verify(
            0 < n <= len(steps) and item.name == f"step-{n:05d}" and stamp["binding"] == binding,
            "unmatched resume checkpoint",
        )
        with progress.open(encoding="ascii") as log:
            import json

            for i in range(n):
                row = json.loads(next(log))
                verify(row["completed"] == i + 1 and row["step"] == origin + i + 1 and row["key"] == steps[i], "history order")
                committed.append(row)
        verify(large_checkpoint.fingerprint(committed) == stamp["history"], "checkpoint history changed")
        p, norm, moments = restore(item, stamp, p, norm, init, origin + n)
    if progress.exists():
        # Rows following the last durable optimizer state are replayed from that state.
        # Keep the committed prefix intact even if a second interruption occurs here.
        import json
        from tempfile import NamedTemporaryFile

        if len(progress.read_bytes().splitlines()) > len(committed):
            with NamedTemporaryFile(dir=progress.parent, prefix=".history-", delete=False) as stream:
                temp = Path(stream.name)
            try:
                with temp.open("w", encoding="ascii", newline="\n") as stream:
                    for row in committed:
                        print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
                os.replace(temp, progress)
            finally:
                temp.unlink(missing_ok=True)
    return p, norm, moments, committed


def save(folder, binding, p, norm, moments, history, grad=None):
    from . import large_checkpoint, shared_fit

    n = len(history)
    name = f"step-{n:05d}"
    with TemporaryDirectory(dir=folder, prefix=".writing-") as tmp:
        item = Path(tmp) / name
        item.mkdir()
        stamp = dict(
            completed=n,
            absolute_step=history[-1]["step"],
            binding=binding,
            history=large_checkpoint.fingerprint(history),
            network=shared_fit.save_tree(item / "network.npz", (p, norm)),
            adam=shared_fit.save_tree(item / "adam.npz", moments),
        )
        if grad is not None:
            stamp["gradient"] = shared_fit.save_tree(item / "gradient.npz", grad)
        write_json(item / STATE, stamp)
        item.rename(folder / name)


def train(args, proc, runtime):
    import jax
    import psutil

    from . import compact_run, large_check, large_checkpoint, large_fit
    from .fit_water import scripts

    job = read_json(args.job)
    verify(set(job) == {"format", "model", "bundle", "steps", "capture_gradients"} and job["format"] == FORMAT, "job format")
    verify(type(job["capture_gradients"]) is bool, "gradient capture switch")
    teacher = Teacher(args.bundle, job["bundle"])
    model, _ = manifest(args.model, "model", job["model"])
    steps = job["steps"]
    target = len(steps)
    limit = target if args.max_updates is None else args.max_updates
    verify(
        0 < limit <= target and target <= 702 and steps == teacher.info["steps"][:target]
        and (not job["capture_gradients"] or target <= 4)
        and (model["release"], model["prepare"]) == (teacher.info["release"], teacher.info["prepare"])
        and model["source"] == scripts(tuple(model["source"]))
        and model["package"] == runtime["source_sha256"],
        "invalid schedule, source code or training inputs",
    )
    p, norm, moments, init, update = initial(args.model, model)
    origin = model["checkpoint"]["step"]
    loops = args.output / "steps"
    loops.mkdir(exist_ok=True)
    history_path = args.output / "history.jsonl"
    binding = large_checkpoint.fingerprint(
        dict(
            job=digest(args.job),
            frozen=model["checkpoint"],
            source=scripts(("growth_port_format", "growth_port_run")),
            backend=runtime["backend"],
            packages={k: runtime["packages"][k] for k in ("jax", "jaxlib", "numpy", "optax")},
            plan=os.getenv("GROWTH_PLAN_SHA256"),
            index=os.getenv("GROWTH_TASK_ID"),
            threads=args.threads,
        )
    )
    p, norm, moments, rows = resume(loops, history_path, binding, steps, p, norm, moments, init, origin)
    resumed = len(rows)
    verify(resumed <= limit, "requested stop already passed")
    durable = resumed
    t, c = perf_counter(), process_time()
    builds = {}
    devices = [device.device_kind for device in jax.devices()]
    summary = dict(
        target=target, origin=origin, resumed=resumed, job=digest(args.job), binding=binding,
        model=model["model"], devices=devices, runtime=runtime, affinity=proc.cpu_affinity(),
        threads=args.threads, slurm_job=os.getenv("SLURM_JOB_ID"), argv=sys.argv, builds=builds,
        commit=os.getenv("GROWTH_COMMIT"), plan=os.getenv("GROWTH_PLAN_SHA256"),
        task_index=os.getenv("GROWTH_TASK_ID"), started_utc=datetime.now(timezone.utc).isoformat(),
    )

    def status(state, error=None):
        n = len(rows)
        record = dict(
            **summary, status=state, completed=n, checkpoint=durable,
            loss=rows[-1]["loss"] if n else None,
            wall_s=perf_counter() - t, cpu_s=process_time() - c, peak_mib=peak_mib(proc),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        if error is not None:
            record.update(error=str(error), error_type=type(error).__name__)
        write_json(args.output / "status.json", record)

    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, stop)

    grad = None

    def capture(weights, state, g):
        nonlocal grad
        grad = g
        return update(weights, state, g)

    executables = {}
    objective = jax.value_and_grad(large_check.objective("joint"), has_aux=True)
    status("running")
    try:
        with history_path.open("a", encoding="ascii", newline="\n") as log:
            for i in range(resumed, limit):
                if stopping:
                    break
                start = perf_counter(), process_time()
                cycle, site, arm = steps[i]
                batch, read = compact_run.measured(
                    lambda: jax.block_until_ready(jax.device_put(teacher.inputs(site, arm)))
                )
                n = batch[-1].obs.shape[0]
                if n not in executables:
                    executables[n], builds[str(n)] = compact_run.compile_checked(objective, p, norm, *batch)
                    build = builds[str(n)]
                    print("compile", n, build, flush=True)
                    if args.backend == "cpu" and psutil.virtual_memory().available < build["temp_bytes"] + MEM_MIB * 1024:
                        raise MemoryError("insufficient RAM for compiled full-trajectory update")
                p, moments, stats = large_fit.advance(
                    "joint", capture if job["capture_gradients"] else update, executables[n], p, norm, moments, batch,
                )
                del batch
                verify(args.max_host_mib is None or peak_mib(proc) <= args.max_host_mib, "host memory ceiling passed")
                timing = dict(wall_s=perf_counter() - start[0], cpu_s=process_time() - start[1])
                row = dict(completed=i + 1, step=origin + i + 1, key=steps[i], days=n, read=read, **stats, **timing)
                large_checkpoint.append(log, row)
                rows.append(row)
                boundary = i + 1 == limit or steps[i + 1][0] != cycle
                if job["capture_gradients"] or boundary or stopping or i == 0 or (i + 1) % args.checkpoint_every == 0:
                    os.fsync(log.fileno())
                    save(loops, binding, p, norm, moments, rows, grad)
                    durable = i + 1
                status("running")
                print("update", i + 1, target, site, arm, row["loss"], row["grad_norm"], row["wall_s"], flush=True)
            if durable < len(rows):
                os.fsync(log.fileno())
                save(loops, binding, p, norm, moments, rows, grad)
                durable = len(rows)
        status("complete" if durable == target else "paused")
    except BaseException as exc:
        status("failed", exc)
        raise


def main(args):
    verify(args.checkpoint_every > 0, "invalid checkpoint interval")
    proc = configure(args.backend, args.cpu, args.threads, args.cache)
    import jax
    import optax

    from jax_orchidee.runners.run_identity import runtime_identity

    runtime = runtime_identity()
    runtime["packages"]["optax"] = optax.__version__
    if args.backend == "gpu" and jax.__version__ == "0.4.38" and not hasattr(jax, "enable_x64"):
        # The archived V100 environment exposes this context manager under experimental.
        # thermosoil imports it from the top level in current JAX. x64 must already be on.
        from jax.experimental import enable_x64

        verify(runtime["x64"], "GPU double precision required before imports")
        jax.enable_x64 = enable_x64
        runtime["enable_x64_import"] = "jax.experimental.enable_x64"
    verify(
        Path(sys.modules["jax_orchidee"].__file__).resolve().parents[1] == HERE.parents[1]
        and runtime["backend"] == args.backend and runtime["x64"] and not runtime["disable_jit"],
        "backend, precision or checkout",
    )
    verify(len(jax.devices()) >= 1, "no selected JAX device")
    with locked(args.output):
        train(args, proc, runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "model", "job", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--max-host-mib", type=int)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=24)
    main(parser.parse_args())
