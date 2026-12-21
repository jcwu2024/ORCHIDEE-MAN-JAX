"""Portable CPU check of one real two-trajectory update. Never continue training from the probe."""

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time, time

import numpy as np
import psutil

from . import batch_parents as parents
from . import compact_package, shared_fit, training_data, training_parallel, training_replay, training_timing
from . import training_probe as core
from .compact_run import compile_checked, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(parents.SOURCES + training_timing.SOURCES + ("batch_probe",)))
KEYS = [["331.0-067.0", "vc90"], ["309.0-089.0", "vc90"]]
PARENT = "9489392540be1c0a1c3ae4ae6175d784e5d36248c56bfe2d5014f3323cdad2f2"
WEIGHTS = "56c370a274dc31206d14011914b4cf0cb7efee1f13ed8c344ed2ca6b6b47acf5"
MOMENTS = "b835d944e72e3e89e3236e81ee9ba05463b985d532b260d4cc8bae9a52d43372"


def seal(folder, info):
    write(folder / "run.json", info)
    digest = sha((folder / "run.json").read_bytes())
    write(folder / "complete.json", dict(run=digest))
    return digest


def sealed(folder):
    raw = (folder / "run.json").read_bytes()
    digest = sha(raw)
    verify(json.loads((folder / "complete.json").read_bytes()) == dict(run=digest), "unfinished resource measurement")
    return json.loads(raw), digest


def binding():
    return dict(
        physics=training_replay.PHYSICS,
        protocol=parents.PLAN_SHA,
        source=scripts(SOURCES),
        seed=17,
        family="m48",
        task="expanded",
        step=1450,
        parent=PARENT,
        keys=KEYS,
        weights=WEIGHTS,
        optimizer=MOMENTS,
        rate=core.RATE,
    )


def pack(args):
    """Prepare only the next training batch and the unmodified joint checkpoint."""
    import jax

    from . import scale_base_fit

    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    parents.check_runtime(args, ids)
    root, dest = args.root, args.output
    paths, joint, report = parents.archived(root, "m48", "expanded", 17)
    spec, _, inputs = parents.definition(root, "expanded", "short")
    tasks = parents.schedule(list(spec["contract"]["years"]), 17, 15)
    verify(
        report == PARENT
        and spec["roster"] == joint["roster"]
        and joint["runtime"] == ident
        and parents.digest(tasks[:1450]) == joint["contract"]["schedule"]
        and tasks[1450][0] == 11
        and [list(k) for k in tasks[1450][1]] == KEYS,
        "unpaired next batch",
    )
    data = scale_base_fit.Subset(spec, inputs, ident)
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("weights-01450.npz", "optimizer-01450.npz"):
        shutil.copyfile(paths["fit"] / name, dest / name)
    rows = []
    for i, (site, arm) in enumerate(KEYS):
        original = jax.device_get(data.coupled(site, arm, 6))
        path = dest / f"example-{i}.npz"
        digest = compact_package.save_npz(path, training_data.pack(original))
        loaded = training_data.unpack(compact_package.read_npz(path, digest), 6)
        verify(training_replay.compare_tree(original, loaded)["max_abs"] == 0, "round trip changed a training example")
        rows.append(dict(key=[site, arm], sha=digest, bytes=path.stat().st_size))
    result = dict(
        **ids,
        binding=binding(),
        examples=rows,
        environment=ident,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    checkpoint(dest)
    print("package", seal(dest, result), rows, flush=True)


def checkpoint(folder):
    entry = dict(file="weights-01450.npz", sha=WEIGHTS, optimizer="optimizer-01450.npz", optimizer_sha=MOMENTS)
    r = dict(checkpoints={"1450": entry}, network=training_data.CONFIG, rate=core.RATE)
    return parents.restore(folder, r, 1450)


def load(folder):
    info, digest = sealed(folder)
    verify(
        info["binding"] == binding()
        and sha(parents.PLAN.read_bytes()) == parents.PLAN_SHA
        and [r["key"] for r in info["examples"]] == KEYS,
        "different code, parent or batch",
    )
    p, norm, adam = checkpoint(folder)
    items = []
    for i, row in enumerate(info["examples"]):
        path = folder / f"example-{i}.npz"
        verify(path.stat().st_size == row["bytes"], "example size")
        fields = compact_package.read_npz(path, row["sha"])
        items.append(training_data.unpack(fields, 6))
    return (p, norm), adam, core.batch_layout(items, False), digest


def reference(folder):
    r, digest = sealed(folder)
    verify(r["binding"] == binding() and r["status"] == "passed", "changed control")
    return r, digest, compact_package.read_npz(folder / "snapshot.npz", r["snapshot"])


def numerical_check(exe, initial, batch):
    from jax.experimental.checkify import JaxRuntimeError

    rejected = []
    for late, reason in ((False, "USDA2"), (True, "non-consecutive source clock")):
        try:
            core.call(exe, initial, core.corrupt(batch, False, late=late), False)
        except JaxRuntimeError as exc:
            verify(reason in str(exc), "different invalid-input failure")
            rejected.append(reason)
        else:
            raise ValueError("invalid example accepted")
    return rejected


def train_step(outputs, p, moments, update):
    """Match the scientific runner's per-example host transfer, ordered average, clip and Adam."""
    import jax

    host = jax.device_get(outputs)
    diagnostics = core.finite_rows(host)
    pair = tuple(({}, grad) for _, grad in host)
    new, adam, gn, dn, _, grads = training_parallel.apply_batch(p, moments, pair, update)
    return diagnostics, grads, new, adam, gn, dn


def run(args):
    start, cpu = perf_counter(), process_time()
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    import jax
    import jaxlib
    import optax

    import jax_orchidee

    verify(
        all(os.getenv(k) == v for k, v in training_replay.ENV.items())
        and jax.default_backend() == "cpu"
        and jax.config.jax_enable_x64
        and proc.cpu_affinity() == [args.cpu]
        and not jax.config.jax_disable_jit
        and Path(jax_orchidee.__file__).resolve() == Path("jax_orchidee/__init__.py").resolve(),
        "wrong device, thread count, checkout or precision",
    )

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], text=True).strip()

    verify(
        git("rev-parse", "HEAD:jax_orchidee") == training_replay.PHYSICS
        and not git("status", "--porcelain", "--", "jax_orchidee"),
        "different physical source",
    )
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    r = dict(
        command=sys.argv,
        python=sys.executable,
        version=platform.python_version(),
        host=socket.gethostname(),
        platform=platform.platform(),
        git=git("rev-parse", "HEAD"),
        binding=binding(),
        cpu=args.cpu,
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        optax=optax.__version__,
        numpy=np.__version__,
        psutil=psutil.__version__,
        threads={k: os.getenv(k) for k in training_replay.ENV},
        begin=time(),
        job=os.getenv("SLURM_JOB_ID"),
        cpus=proc.cpu_affinity(),
        pythonpath=os.getenv("PYTHONPATH"),
        allocated=os.getenv("SLURM_CPUS_ON_NODE"),
        timing={},
    )

    def save(stage):
        r.update(
            status=stage, cpu_s=process_time() - cpu, wall_s=perf_counter() - start, mem=training_timing.memory(proc)
        )
        write(dest / "run.json", r)

    save("started")
    try:
        (initial, moments, batch, r["inputs"]), r["load"] = measured(load, args.inputs)
        verify(proc.cpu_affinity() == [args.cpu] and len(batch) == 2, "probe affinity or training batch")
        _, update = shared_fit.optimizer(core.RATE)
        for gradient in (False, True):
            name = "step" if gradient else "forward"
            stage = r["timing"][name] = {}
            feed = batch if gradient else tuple(b[:4] for b in batch)
            fn = core.kernel(gradient=gradient, legacy=False, block=0, vector=False)
            save("compile_" + name)
            exe, stage["build"] = compile_checked(fn, *initial, *feed[0])

            def once(exe=exe, feed=feed, gradient=gradient):
                outputs = core.call(exe, initial, feed, False)
                if gradient:
                    return train_step(outputs, initial[0], moments, update)
                return jax.block_until_ready(outputs)

            save("run_" + name)
            out, stage["first"] = measured(once)
            stage["warm"] = []
            stage["warm_begin"] = time()
            for _ in range(3):
                out, timing = measured(once)
                stage["warm"].append(timing)
            stage["warm_end"] = time()
            stage["stats"] = training_timing.describe(stage["warm"], 6, 2)
            print(name, stage["stats"], flush=True)
            if not gradient:
                forecasts = jax.device_get(out)
            else:
                diagnostics, grads, new, adam, gn, dn = out
                avg = jax.tree.map(lambda *xs: sum(xs) / len(xs), *grads)
                snapshot = core.snapshot((diagnostics, grads, avg, new, adam), forecasts)
                snapshot["norms"] = np.asarray([gn, dn])
                verify(
                    snapshot["adam_0"].item() == 1451 and snapshot["obs"].shape == (2, 2190, 6),
                    "wrong training state or output shape",
                )
                r.update(
                    max_live=float(np.max(snapshot["stats"][:, 7])),
                    loss=float(np.mean(snapshot["loss"])),
                    gradient_norm=gn,
                    update_norm=dn,
                )
                if args.invalid:
                    r["rejected"] = numerical_check(exe, initial, batch)
            del exe, once, out
        verify(proc.cpu_affinity() == [args.cpu] and r["binding"] == binding(), "changed code or affinity")
        r["snapshot"] = compact_package.save_npz(dest / "snapshot.npz", snapshot)
        r["end"] = time()
        if args.reference:
            old, r["reference"], ref = reference(args.reference)
            verify(old["inputs"] == r["inputs"], "different inputs")
            r["comparison"] = core.compare(ref, snapshot)
            verify(r["comparison"]["passed"], "comparison failed")
    except Exception as error:
        r.update(failure=f"{type(error).__name__}: {error}", failed_at=r["status"])
        save("failed")
        raise
    save("passed")
    print("complete", seal(dest, r), r.get("comparison"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="method", required=True)
    for command in ("pack", "run"):
        parser = sub.add_parser(command)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--cpu", type=int, required=True)
        if command == "pack":
            parser.add_argument("--root", type=Path, required=True)
            parser.add_argument("--cache", type=Path, required=True)
        else:
            parser.add_argument("--inputs", type=Path, required=True)
            parser.add_argument("--reference", type=Path)
            parser.add_argument("--invalid", action="store_true")
    options = cli.parse_args()
    (pack if options.method == "pack" else run)(options)
