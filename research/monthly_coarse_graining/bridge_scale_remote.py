"""Offline, one-CPU replay of the sealed B15 training-only package from step zero."""

import argparse
import json
import os
import platform
import shutil
import socket
import sys
from functools import partial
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
    for key in ("input", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--phase", choices=("probe", "full"), required=True)
    parser.add_argument("--seal", required=True, help="SHA-256 of the exported run.json")
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    cache_path = cli.cache or cli.output.parent / "jax-cache-scale-remote"
    os.environ.update(ENV, JAX_COMPILATION_CACHE_DIR=str(cache_path.resolve()))
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_scale_package as bundle
from . import training_data
from . import training_replay as replay
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

expand = bundle.expand
FACTORY = "research.monthly_coarse_graining.bridge_scale_remote:Source"


def verify_reference(info, tasks):
    b, reference = info["binding"], info["reference"]
    verify(set(reference["rows"]) == {str(i) for i in bundle.REFERENCE_STEPS}, "original reference step grid")
    for step in bundle.REFERENCE_STEPS:
        row = reference["rows"][str(step)]
        expand.window_fit.check_row(row, step, tasks[step - 1], dict(mode="extended", years=info["years"]), None)
        verify(all(np.isfinite(row[k]) and row[k] >= 0 for k in ("cpu_s", "wall_s")), "original reference time")
    refs = reference["checkpoints"]
    verify(
        set(refs) == {str(i) for i in bundle.CHECKPOINT_STEPS}
        and refs["0"] == b["initial"]
        and all(
            set(v) == {"sha", "optimizer_sha"} and all(bundle.is_digest(h) for h in v.values()) for v in refs.values()
        )
        and all(np.isfinite(v) and v >= 0 for v in reference["times"].values()),
        "original B15 checkpoint and time reference",
    )


def authenticate(folder, seal, ident):
    """Authenticate the entire inventory once before compiling any kernel."""
    folder = Path(folder).resolve()
    verify(bundle.is_digest(seal) and folder.is_dir(), "trusted package seal required")
    manifest_path, complete_path = folder / "run.json", folder / "complete.json"
    verify(not manifest_path.is_symlink() and not complete_path.is_symlink(), "package seals cannot be links")
    before = bundle.stamp(manifest_path)
    complete_before = bundle.stamp(complete_path)
    verify(replay.file_sha(manifest_path) == seal, "package seal mismatch")
    info = replay.read(manifest_path)
    verify(bundle.stamp(manifest_path) == before and replay.read(complete_path) == dict(run=seal), "unsealed package")
    b = info["binding"]
    verify(
        info["format"] == bundle.FORMAT
        and info["purpose"] == bundle.PURPOSE
        and info["source"] == scripts(bundle.SOURCES)
        and replay.file_sha(expand.study.PLAN) == b["protocol"] == expand.study.PROTOCOL
        and b["physics"] == replay.PHYSICS
        and b["fit"] == bundle.B15_RELEASE
        and info["producer_runtime"]["source_sha256"] == ident["source_sha256"]
        and info["producer_runtime"]["backend"] == "cpu"
        and info["producer_runtime"]["x64"]
        and not info["producer_runtime"]["disable_jit"]
        and ident["backend"] == "cpu"
        and ident["x64"]
        and not ident["disable_jit"]
        and b["seed"] == bundle.SEED
        and b["network"] == bundle.NETWORK
        and b["parameters"] == bundle.PARAMETERS
        and b["rate"] == bundle.RATE
        and b["batch"] == 2
        and b["epochs"] == bundle.EPOCHS
        and b["updates"] == bundle.UPDATES
        and b["normalization_years"] == 6
        and b["total_years"] == 35400
        and b["arms"] == list(bundle.ARMS)
        and len(b["components"]) == 15
        and len(b["summary"]) == 9
        and all(
            bundle.is_digest(b[k])
            for k in ("fit", "schedule", "original_fit", "selection", "expansion", "zero_control", "pilot")
        )
        and b["starting"]["step"] == 2900
        and b["starting"]["network"] == bundle.NETWORK
        and bundle.is_digest(b["starting"]["report"])
        and b["starting"]["weights"] == b["initial"]["sha"],
        "different B15 training, code or physical runtime",
    )
    years = info["years"]
    tasks = bundle.expected_schedule(years)
    verify(
        expand.parents.digest(info["tasks"]) == expand.parents.digest(tasks) == b["schedule"],
        "changed exported schedule",
    )
    verify_reference(info, tasks)
    weights, optimizer = expand.window_fit.ck_files(0)
    initial = info["initial"]
    verify(
        initial == dict(file=weights, optimizer=optimizer, **b["initial"])
        and set(info["initial_files"]) == {weights, optimizer}
        and info["initial_files"][weights]["sha"] == initial["sha"]
        and info["initial_files"][optimizer]["sha"] == initial["optimizer_sha"],
        "wrong initial weights, normalization or optimizer receipt",
    )
    files = dict(info["initial_files"])
    verify(list(info["sites"]) == list(years), "changed site inventory")
    verify(info["inventory"] == bundle.archive_inventory(info["sites"], files), "changed archive inventory")
    for index, (site, duration) in enumerate(years.items()):
        row = info["sites"][site]
        origin = row["origin"]
        verify(
            row["years"] == duration
            and set(row["arms"]) == set(origin["arms"]) == set(bundle.ARMS)
            and all(bundle.is_digest(origin[k]) for k in ("case", "report"))
            and all(bundle.is_digest(v) for v in origin["arms"].values()),
            "unmatched B15 case or training labels",
        )
        base = bundle.site_directory(index)
        files[f"{base}/shared.npz"] = row["shared"]
        files.update({f"{base}/{arm}.npz": row["arms"][arm] for arm in bundle.ARMS})
    entries = list(folder.rglob("*"))
    actual = {p.relative_to(folder).as_posix() for p in entries if p.is_file()}
    verify(
        actual == set(files) | {"run.json", "complete.json"} and not any(p.is_symlink() for p in entries),
        "package contains undeclared files or links",
    )
    stamps = {name: bundle.verify_file(folder, receipt, name) for name, receipt in files.items()}
    stamps["run.json"], stamps["complete.json"] = before, complete_before
    verify(
        all(bundle.stamp(folder / name) == value for name, value in stamps.items()),
        "package changed during verification",
    )
    return info, tasks, stamps


class Reader:
    """Read only one site's shared arrays and the currently requested arm."""

    def __init__(self, folder, info, stamps):
        self.folder, self.info, self.stamps = Path(folder), info, stamps
        self.index = {site: i for i, site in enumerate(info["years"])}
        self.site = self.shared = None

    def get(self, site, arm):
        verify(site in self.index and arm in bundle.ARMS, "outside sealed training roster")
        row = self.info["sites"][site]
        base = bundle.site_directory(self.index[site])
        if self.site != site:
            self.site = self.shared = None
            name = f"{base}/shared.npz"
            self.shared = bundle.read_archive(self.folder, row["shared"], name, checked_stamp=self.stamps[name])
            self.site = site
        name = f"{base}/{arm}.npz"
        samples = bundle.read_archive(self.folder, row["arms"][arm], name, checked_stamp=self.stamps[name])
        verify(not self.shared.keys() & samples.keys(), "duplicate shared and arm fields")
        fields = dict(self.shared, **samples)
        shared, arm_fields = bundle.split_fields(fields, row["years"])
        verify(
            shared.keys() == self.shared.keys() and arm_fields.keys() == samples.keys(),
            "unexpected shared or arm fields",
        )
        return training_data.unpack(fields, row["years"])

    def recheck(self):
        verify(
            all(bundle.stamp(self.folder / name) == value for name, value in self.stamps.items()),
            "package changed during replay",
        )


def memory(proc):
    info = proc.memory_info()
    if hasattr(info, "peak_wset"):
        peak = info.peak_wset
    else:
        import resource

        scale = 1 if platform.system() == "Darwin" else 1024
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    return dict(rss_mib=info.rss / 2**20, peak_mib=peak / 2**20)


def physical_source_digest(directory):
    """Rehash the same Python source inventory as runtime_identity without its startup cache."""
    from jax_orchidee.runners.run_identity import digest

    return digest({path.relative_to(directory).as_posix(): replay.file_sha(path) for path in directory.rglob("*.py")})


class Source:
    def __init__(self, args):
        import psutil

        from jax_orchidee.runners.run_identity import runtime_identity

        from . import training_probe

        self.cpu = args.cpu
        self.proc = psutil.Process()
        self.runtime = runtime_identity()
        verify(self.proc.cpu_affinity() == [args.cpu], "expected one CPU")
        cpu, wall = process_time(), perf_counter()
        info, tasks, stamps = authenticate(args.input, args.seal, self.runtime)
        authentication = dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
        self.reader = Reader(args.input, info, stamps)
        self.info, self.years = info, info["years"]
        self.tasks = tasks[:5] if args.phase == "probe" else tasks
        b = info["binding"]
        self.objective = expand.checked_fit.preserve_checks(partial(training_probe.objective, block=0))
        self.record = dict(
            network=b["network"],
            parameters=b["parameters"],
            rate=b["rate"],
            epochs=b["epochs"],
            batch=b["batch"],
            arms=b["arms"],
            components=b["components"],
            summary=b["summary"],
            starting=b["starting"],
            initial=b["initial"],
            contract=dict(
                mode="extended",
                seed=bundle.SEED,
                years=self.years,
                schedule=b["schedule"],
                total_years=sum(self.years[s] for _, keys in self.tasks for s, _ in keys),
                updates=len(self.tasks),
            ),
            package=args.seal,
            binding=b,
            source=info["source"],
            source_runtime=info["producer_runtime"],
            runtime=self.runtime,
            phase=args.phase,
            physics=b["physics"],
            cpu=args.cpu,
            offset=0,
            completed=0,
            builds={},
            history=[],
            checkpoints={},
            reference=info["reference"],
            authentication=authentication,
        )

    def get(self, site, arm):
        return self.reader.get(site, arm)


class Worker(expand.window_fit.Worker):
    """Original compile and execution protocol with portable process statistics."""

    def finish(self):
        return dict(cpu_s=process_time() - self.cpu, wall_s=perf_counter() - self.wall, **memory(self.source.proc))


def compare_row(reference, row):
    """Preserve cross-platform deviations even when the registered tolerance fails."""
    verify(reference["step"] == row["step"] and reference["epoch"] == row["epoch"], "reference step identity")
    fields = {k: replay.compare_arrays(reference[k], row[k]) for k in ("loss", "norm", "update")}
    examples = []
    for a, b in zip(reference["examples"], row["examples"], strict=True):
        verify(a["key"] == b["key"] and a["years"] == b["years"], "comparison sample identity")
        values = {k: replay.compare_arrays(a[k], b[k]) for k in ("loss", "parts", "stats")}
        indices = [4, 5, 6, 8]
        values["counts"] = replay.compare_arrays(
            np.asarray(a["stats"])[indices], np.asarray(b["stats"])[indices], exact=True
        )
        examples.append(dict(key=a["key"], fields=values, **replay.summarize(values.values())))
    return dict(fields=fields, examples=examples, **replay.summarize([*fields.values(), *examples]))


def copy_initial(folder, dest, checkpoint, receipts):
    for name, expected in (
        (checkpoint["file"], checkpoint["sha"]),
        (checkpoint["optimizer"], checkpoint["optimizer_sha"]),
    ):
        with (folder / name).open("rb") as src, (dest / name).open("xb") as out:
            shutil.copyfileobj(src, out)
        actual = bundle.file_receipt(dest, name)
        verify(actual == receipts[name] and actual["sha"] == expected, "initial checkpoint transfer changed")


def check_history(path, rows):
    with path.open(encoding="utf8") as stream:
        verify(all(json.loads(line) == row for line, row in zip(stream, rows, strict=True)), "step ledger changed")


def run(args):
    import psutil

    input_path, dest = args.input.resolve(), args.output.resolve()
    cache = args.cache.resolve() if args.cache else dest.parent / "jax-cache-scale-remote"
    verify(
        args.phase in ("probe", "full")
        and not dest.exists()
        and not dest.is_relative_to(input_path)
        and not input_path.is_relative_to(dest)
        and not cache.is_relative_to(input_path)
        and not cache.is_relative_to(dest),
        "fresh separate output and cache required",
    )
    os.environ.update(ENV, JAX_COMPILATION_CACHE_DIR=str(cache))
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    cache.mkdir(parents=True, exist_ok=True)
    import jax
    import jaxlib
    import optax

    import jax_orchidee

    checkout = Path(__file__).resolve().parents[2]
    jax.config.update("jax_compilation_cache_dir", str(cache))
    verify(
        Path(jax_orchidee.__file__).resolve() == checkout / "jax_orchidee/__init__.py"
        and all(os.getenv(k) == v for k, v in ENV.items())
        and proc.cpu_affinity() == [args.cpu]
        and jax.default_backend() == "cpu"
        and jax.config.jax_enable_x64
        and not jax.config.jax_disable_jit,
        "wrong physical checkout, device or thread configuration",
    )
    worker = Worker(FACTORY, (args,))
    source, r, tasks = worker.source, worker.source.record, worker.source.tasks
    dest.mkdir(parents=True, exist_ok=False)
    r.update(
        command=sys.argv,
        python=sys.executable,
        host=socket.gethostname(),
        platform=platform.platform(),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        numpy=np.__version__,
        optax=optax.__version__,
        environment={k: os.getenv(k) for k in ENV},
        cache=str(cache),
        job=os.getenv("SLURM_JOB_ID"),
        package_files=len(source.reader.stamps),
        package_bytes=sum(s[0] for s in source.reader.stamps.values()),
        producer_versions=source.info["producer_versions"],
        producer_git=source.info["producer_git"],
    )
    state, last = "initializing", 0

    def log_status(stage):
        r.update(status=stage, **worker.finish())
        write(dest / "run.json", r)
        print(
            args.phase,
            stage,
            r["completed"],
            round(r["cpu_s"], 2),
            round(r["wall_s"], 2),
            round(r["rss_mib"], 1),
            round(r["peak_mib"], 1),
            flush=True,
        )

    log_status(state)
    try:
        init, update = expand.shared_fit.optimizer(bundle.RATE)
        checkpoint = source.info["initial"]
        r["checkpoints"]["0"] = checkpoint
        copy_initial(input_path, dest, checkpoint, source.info["initial_files"])
        p, norm, moments = expand.parents.restore(dest, r, 0)
        jax.tree.map(np.testing.assert_array_equal, moments, init(p))
        r["setup_cpu_s"] = process_time() - worker.cpu
        state = "compiling"
        log_status(state)
        worker.prepare_windows(p, norm)
        state = "training"
        log_status(state)
        with (dest / "history.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for i, task in enumerate(tasks, 1):
                verify(proc.cpu_affinity() == [args.cpu], "CPU affinity changed")
                p, moments, row, grads = expand.update_once(worker, p, norm, moments, update, i, task)
                expand.window_fit.check_row(row, i, task, r["contract"], None)
                ref = source.info["reference"]["rows"].get(str(i))
                if ref is not None:
                    row["reference_comparison"] = compare_row(ref, row)
                row.update(
                    elapsed_cpu_s=process_time() - worker.cpu,
                    elapsed_wall_s=perf_counter() - worker.wall,
                    **memory(proc),
                )
                r["history"].append(row)
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                stream.flush()
                del grads
                if expand.batch.keep(i, 0, tasks):
                    name, opt = expand.window_fit.ck_files(i)
                    digest = expand.shared_fit.fit.save(dest / name, p, norm)
                    od = expand.shared_fit.save_tree(dest / opt, moments)
                    r["checkpoints"][str(i)] = dict(file=name, sha=digest, optimizer=opt, optimizer_sha=od)
                    jax.tree.map(np.testing.assert_array_equal, (p, norm, moments), expand.parents.restore(dest, r, i))
                    last = r["completed"] = i
                    log_status(state)
        verify(r["completed"] == len(tasks) == len(r["history"]), "incomplete replay")
        expected = {str(i) for i in range(len(tasks) + 1) if expand.batch.keep(i, 0, tasks)}
        verify(set(r["checkpoints"]) == expected, "checkpoint cadence changed")
        expand.batch.check_files(dest, r)
        check_history(dest / "history.jsonl", r["history"])
        r["history_file"] = bundle.file_receipt(dest, "history.jsonl")
        proof = {str(row["step"]): row["reference_comparison"] for row in r["history"] if "reference_comparison" in row}
        r["comparison"] = dict(
            prefix=replay.summarize([proof[str(i)] for i in range(1, 6)]),
            final=proof.get(str(bundle.UPDATES)),
            checkpoint_hashes={
                step: {k: r["checkpoints"][step][k] == expected[k] for k in ("sha", "optimizer_sha")}
                for step, expected in source.info["reference"]["checkpoints"].items()
                if step in r["checkpoints"]
            },
        )
        source.reader.recheck()
        verify(
            scripts(bundle.SOURCES) == r["source"]
            and physical_source_digest(checkout / "jax_orchidee") == source.runtime["source_sha256"]
            and proc.cpu_affinity() == [args.cpu],
            "replay code, physical source or CPU changed",
        )
        log_status("complete")
        digest = replay.file_sha(dest / "run.json")
        write(dest / "complete.json", dict(run=digest, updates=len(tasks), phase=args.phase))
        print("complete", digest, r["comparison"]["prefix"], flush=True)
        return r
    except Exception as exc:
        r.update(status="failed", failed_at=state, failure=repr(exc), last_saved=last, **worker.finish())
        write(dest / "run.json", r)
        write(
            dest / "failure.json",
            dict(reason=repr(exc), last_saved=last, attempted=len(r["history"]), **worker.finish()),
        )
        raise


if __name__ == "__main__":
    run(cli)
