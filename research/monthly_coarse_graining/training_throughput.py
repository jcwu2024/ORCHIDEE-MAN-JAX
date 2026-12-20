"""Compare queued and concurrent independent CPU replays with the actual training reader."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import traceback
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import psutil

from . import training_parallel as pool
from . import training_replay as replay
from .delivery_capture import verify
from .fit_horizon import write

CPUS = (8, 10, 12, 14)
PASSES = ("queued", "concurrent", "concurrent", "queued")
NOTE = Path(__file__).with_name("SCALE2_THROUGHPUT.md")
FACTORY = "research.monthly_coarse_graining.training_throughput:Source"


def fingerprint(tree):
    import jax

    h = hashlib.sha256()
    leaves, structure = jax.tree.flatten(jax.device_get(tree))
    h.update(str(structure).encode())
    for x in leaves:
        v = np.asarray(x)
        verify(v.dtype.kind in "bifu" and np.isfinite(v).all(), "invalid fingerprint data")
        h.update(repr((v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def check_step(reference, keys, diagnostics, gn, dn, joint):
    parts, stats = (15, 9) if joint else (10, 2)
    exact = [4, 5, 6, 8] if joint else [0, 1]
    verify(len(keys) == len(diagnostics) == len(reference["examples"]) == 2, "batch size")
    loss = np.mean([d["loss"] for d in diagnostics])
    checked = [
        replay.compare_arrays(
            np.asarray([reference["loss"], reference["norm"], reference["update"]]), np.array([loss, gn, dn])
        )
    ]
    for k, a, b in zip(keys, reference["examples"], diagnostics, strict=True):
        verify(
            a["key"] == list(k) == b["key"] and len(b["parts"]) == parts and len(b["stats"]) == stats,
            "sample or schema",
        )
        checked.extend(
            [
                replay.compare_arrays(a["loss"], b["loss"]),
                replay.compare_arrays(a["parts"][:parts], b["parts"]),
                replay.compare_arrays(a["stats"][:stats], b["stats"]),
                replay.compare_arrays(np.array(a["stats"])[exact], np.array(b["stats"])[exact], exact=True),
            ]
        )
        if joint:
            verify(0 <= b["stats"][7] < 1e-8, "live carbon")
    result = replay.summarize(checked)
    verify(result["pass_all"], "original training step changed")
    return result


class Source(replay.Source):
    """Use the original conditional loss and the checked 15-term joint training kernel."""

    def __init__(self, args, cpu):
        from .memory_inputs import runtime

        self.cpu = cpu
        self.proc, self.runtime = runtime(SimpleNamespace(root=args.root, cpu=cpu, cache=args.cache / str(cpu)))
        from . import checked_fit, rooted_fit, shared_fit
        from . import training_catalog as catalog
        from . import training_probe as core
        from .fit_water import identity, scripts

        self.joint = args.kind == "checked"
        self.ids = identity(SimpleNamespace(cpu=cpu))
        self.kind = args.kind
        verify(
            self.ids["physics"] == replay.PHYSICS
            and Path(self.ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(),
            "physical tree or checkout",
        )
        base = args.root / "outputs/research/monthly_coarse_graining"
        origin, self.digest = replay.ARCHIVES[args.kind]
        self.folder = base / origin
        self.record = replay.read(self.folder / "run.json")
        original = checked_fit.SOURCES if self.joint else rooted_fit.SOURCES
        verify(
            replay.file_sha(self.folder / "run.json") == self.digest
            and self.record["source"] == scripts(original)
            and self.record["network"] == replay.CONFIG
            and self.record["batch"] == 2,
            "historical fit",
        )
        self.names = tuple(
            dict.fromkeys(
                (
                    *original,
                    *catalog.SOURCES,
                    "training_probe",
                    "training_parallel",
                    "training_replay",
                    "training_throughput",
                )
            )
        )
        self.source = scripts(self.names)
        inputs = catalog.index(args.root, args.extension)
        self.factory = partial(catalog.TrainingWindows, "core29", inputs, self.runtime, cache_size=32)
        self.dataset = self.factory()
        self.tasks = list(shared_fit.steps(self.dataset, self.record["epochs"], 17, 2))
        self.schedule = hashlib.sha256(json.dumps(self.tasks).encode()).hexdigest()
        verify(self.schedule == self.record["contract"]["schedule"], "actual training order")
        self.objective = (
            checked_fit.preserve_checks(partial(core.objective, block=0)) if self.joint else rooted_fit.conditional
        )
        if self.joint:
            self.record = dict(
                self.record, components=self.record["components"][:15], summary=self.record["summary"][:9]
            )
        self.init, self.update = shared_fit.optimizer(self.record["rate"])
        self.snapshots = {i: self.checkpoint(i, self.init) for i in replay.STEPS}

    def get(self, site, arm):
        if self.joint:
            return self.dataset.coupled(site, arm)
        case = self.dataset.case(site)
        roots = np.asarray(case.site.initial_roots)
        verify(
            np.all(case.site.heat.njsc == 2)
            and roots.shape == (11,)
            and roots[0] == 0
            and np.all(roots >= 0)
            and abs(roots.sum() - 1) < 1e-10,
            "conditional root support",
        )
        return self.dataset.read(site, arm)[1], case.site.initial_roots, case.state.fast.humrel, case.days.new_year


def segment(worker, count):
    cpu, wall = process_time(), perf_counter()
    s = worker.source
    s.dataset = s.factory()
    p, norm, moments = s.snapshots[0]
    history = []
    for i, (_, keys) in enumerate(s.tasks[:count], 1):
        rows = pool.ordered_batch(worker, None, p, norm, keys)
        p, moments, gn, dn, examples, grads = pool.apply_batch(p, moments, rows, s.update)
        check = check_step(s.record["history"][i - 1], keys, examples, gn, dn, s.joint)
        if i in s.snapshots:
            matched = replay.compare_tree(s.snapshots[i], (p, norm, moments))
            verify(matched["count"] == 103587 and matched["pass_all"], "checkpoint changed")
            check["checkpoint"] = matched
        history.append(dict(step=i, summary=check, sha=fingerprint((grads, p, moments))))
    verify(s.proc.cpu_affinity() == [s.cpu], "affinity changed")
    return dict(cpu=s.cpu, history=history, cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)


def serve(pipe, args, cpu):
    try:
        os.environ.update(replay.ENV)
        psutil.Process().cpu_affinity([cpu])
        worker = pool.Worker(FACTORY, (args, cpu))
        s = worker.source
        build = worker.prepare(*s.snapshots[0][:2], s.tasks[0][1][0])
        one = segment(worker, 1)
        pipe.send(
            dict(
                cpu=cpu,
                identity=s.ids,
                source=s.source,
                inputs=s.dataset.evidence,
                schedule=s.schedule,
                original=s.digest,
                build=build,
                warm=one,
            )
        )
        for _ in PASSES:
            verify(pipe.recv() == "run", "run message")
            pipe.send(segment(worker, 10))
        verify(pipe.recv() == "finish", "finish message")
        from .fit_water import scripts

        verify(s.source == scripts(s.names) and replay.file_sha(s.folder / "run.json") == s.digest, "source changed")
        pipe.send(worker.finish())
    except Exception:
        pipe.send(dict(error=traceback.format_exc()))
    finally:
        pipe.close()


def summary(rounds):
    verify(tuple(row["mode"] for row in rounds) == PASSES, "paired run order")
    reference = rounds[0]["jobs"][0]["history"]
    verify([r["step"] for r in reference] == list(range(1, 11)), "ten complete updates")
    for i, r in enumerate(rounds):
        order = CPUS[::-1] if i == 3 else CPUS
        verify(tuple(j["cpu"] for j in r["jobs"]) == order and r["wall_s"] > 0, "four separate tasks")
        for j in r["jobs"]:
            verify(j["history"] == reference and j["cpu_s"] > 0 and j["wall_s"] > 0, "different gradient or checkpoint")
    totals = {}
    for mode in sorted(set(PASSES)):
        batch = [r for r in rounds if r["mode"] == mode]
        totals[mode] = dict(
            wall_s=sum(r["wall_s"] for r in batch),
            cpu_s=sum(j["cpu_s"] for r in batch for j in r["jobs"]),
            updates=2 * 4 * 10,
        )
    q, c = totals["queued"], totals["concurrent"]
    return dict(**totals, speedup=q["wall_s"] / c["wall_s"], worker_cost_ratio=c["cpu_s"] / q["cpu_s"])


def run(args):
    start, cost = perf_counter(), process_time()
    verify(
        psutil.virtual_memory().available >= 14 * 2**30 and set(CPUS) <= set(psutil.Process().cpu_affinity()),
        "machine availability",
    )
    args.output.mkdir(exist_ok=False, parents=True)
    ctx = mp.get_context("spawn")
    workers = {}
    jobs = {}
    record = dict(
        command=sys.argv, kind=args.kind, plan=replay.file_sha(NOTE), status="starting", rounds=[], sampled_peak_mib=0.0
    )
    path = args.output / "run.json"
    write(path, record)

    def receive(cpu):
        channel = jobs[cpu]
        while not channel.poll(0.25):
            total = 0
            for p in workers.values():
                try:
                    total += psutil.Process(p.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            record["sampled_peak_mib"] = max(total / 2**20, record["sampled_peak_mib"])
            verify(workers[cpu].is_alive() or channel.poll(), "unexpected worker exit")
        row = channel.recv()
        if "error" in row:
            raise RuntimeError(row["error"])
        verify(row["cpu"] == cpu, "CPU identity")
        return row

    try:
        for cpu in CPUS:
            jobs[cpu], peer = ctx.Pipe()
            process = ctx.Process(target=serve, args=(peer, args, cpu))
            process.start()
            peer.close()
            workers[cpu] = process
        ready = record["ready"] = [receive(cpu) for cpu in CPUS]
        verify(
            all(r[k] == ready[0][k] for r in ready for k in ("source", "inputs", "original", "schedule")),
            "worker inputs",
        )
        record.update(startup_s=perf_counter() - start, status="ready")
        write(path, record)
        print("ready", args.kind, record["startup_s"], flush=True)
        for i, mode in enumerate(PASSES):
            begin = perf_counter()
            out = []
            if mode == "concurrent":
                for cpu in CPUS:
                    jobs[cpu].send("run")
                out = [receive(cpu) for cpu in CPUS]
            else:
                for cpu in CPUS[::-1] if i == 3 else CPUS:
                    jobs[cpu].send("run")
                    out.append(receive(cpu))
            elapsed = perf_counter() - begin
            record["rounds"].append(dict(mode=mode, jobs=out, wall_s=elapsed))
            write(path, record)
            verify(
                all(r["warm"]["history"] == out[0]["history"][:1] for r in ready)
                and all(r["history"] == record["rounds"][0]["jobs"][0]["history"] for r in out),
                "replay mismatch",
            )
            print(args.kind, i + 1, mode, elapsed, flush=True)
        for cpu in CPUS:
            jobs[cpu].send("finish")
        record["workers"] = [receive(cpu) for cpu in CPUS]
        record["result"] = summary(record["rounds"])
        for p in workers.values():
            p.join(30)
            verify(p.exitcode == 0, "process did not finish cleanly")
        verify(replay.file_sha(NOTE) == record["plan"], "protocol changed")
        record.update(status="ok", worker_cpu_s=sum(j["cpu_s"] for j in record["workers"]))
    except BaseException:
        record.update(status="failed", failure=traceback.format_exc())
        raise
    finally:
        for channel in jobs.values():
            channel.close()
        for p in workers.values():
            if p.is_alive():
                p.terminate()
            p.join()
        record.update(supervisor_cpu_s=process_time() - cost, wall_s=perf_counter() - start)
        write(path, record)
    write(args.output / "complete.json", dict(run=replay.file_sha(path)))
    print(args.kind, record["result"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "extension", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--kind", choices=tuple(replay.ARCHIVES), required=True)
    run(parser.parse_args())
