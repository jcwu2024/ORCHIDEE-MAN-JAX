"""Fixed 12-node x4 independent B1 CPU benchmark, 2048 ordered capacity tasks.

Execution-only overlay: original audited two-window scalar science, unchanged
first-assigned compile template, and no cache-hit assumption. No execution is
authorized by preparing this entry. --dry-run imports only stdlib harnesses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pickle
import queue
import signal
import statistics
import sys
import time
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.dev.global_cpu48_protocol import (Exchange, RANKS, TASKS, admit_rank, claim_rank,
    atomic_json, rank_tasks, task_mapping, validate_admissions, validate_completion, worker_tasks)
from scripts.dev.global_cpu_child_environment import validate_environment
from scripts.dev.global_server_resources import bind
from scripts.dev import benchmark_global_server_cpu as existing

GPU_SHA = "a3a871e69d8bcb06565f463da43f864938aa5cedeb998cd61c2f1224c14555b6"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared-input", "gpu-reference-dir", "cpu-reference-dir",
                 "cpu-reference-admission-record", "output-dir", "cache-root"):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--expected-cpu-reference-admission-sha256", required=True)
    result.add_argument("--expected-gpu-reference-sha256", default=GPU_SHA, choices=[GPU_SHA])
    result.add_argument("--config", type=Path, default=ROOT / "configs/orchidee_man_250919.yaml")
    result.add_argument("--truth-root", type=Path, default=ROOT)
    result.add_argument("--startup-global-deadline-seconds", type=int, default=3600, choices=[3600])
    result.add_argument("--dry-run", action="store_true")
    return result


def atomic_pickle(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    digest = hashlib.sha256()
    # Stream complete arrays; never double-reside a whole serialized shard.
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    with temporary.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    os.replace(temporary, path)
    return {"path": path.name, "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


class LocalPool(existing.PoolRunner):
    """Reuse bounded worker monitoring/cleanup, with explicit global task IDs."""
    def __init__(self, args, recorder, cpus, exchange, startup_deadline):
        self.args, self.recorder, self.scale = args, recorder, None
        self.exchange, self.startup_deadline = exchange, startup_deadline
        self.channels, self.processes, self.start_times = [], [], []
        self.last_worker_samples, self.closed = [], False
        self.policy = {"peak_observed_summed_RSS_bytes": 0, "workers": 4,
                       "sampled_RSS_abort_gib": 64, "host_MemAvailable_guard_gib": 64,
                       "controller_shares_worker0": True}
        recorder.result["pool_resource_policy"] = self.policy
        context = multiprocessing.get_context("spawn")
        try:
            recorder.result["pool_workers"] = []
            for local, cpu in enumerate(cpus):
                self.check_resources()
                parent, child = context.Pipe()
                process = context.Process(target=existing.pool_worker,
                    args=(child, cpu, args, worker_tasks(exchange.rank, local)))
                self.start_times.append(time.perf_counter())
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.channels.append(parent)
                self.processes.append(process)
                recorder.result["pool_workers"].extend(self.receive("ready", indices=[local], startup=True))
        except BaseException:
            self.close(abort=True)
            raise
        self.startup_deadline = None

    def close(self, *, abort=False):
        try:
            super().close(abort=abort)
        except BaseException:
            # PoolRunner marks itself closed before joining children. Allow the
            # entry's finally block to retry if any owned process remains.
            self.closed = False
            raise

    def check_resources(self):
        self.exchange.check_abort()
        if self.startup_deadline is not None and time.monotonic() >= self.startup_deadline:
            raise TimeoutError("global startup deadline exhausted")
        super().check_resources()

    def command(self, operation):
        self.command_started = time.perf_counter()
        self.last_worker_samples = []
        for channel in self.channels:
            channel.send({"command": operation, "size": TASKS})
        if operation in {"wrapper", "outputs"}:
            groups = self.receive("outputs")
            validate_completion([group.keys() for group in groups], rank_tasks(self.exchange.rank))
            values = {task: value for group in groups for task, value in group.items()}
        else:
            groups = self.receive("completed_point_indices")
            validate_completion(groups, rank_tasks(self.exchange.rank))
            values = None
        if operation != "outputs":
            self.last_worker_samples = self.receive("worker_CPU_sample")
        return values


def worker_arguments(args, rank):
    # Fixed execution policy; no hidden CLI branch can relax the review object.
    args.mode, args.cpu_budget, args.sizes = "pool", 48, [TASKS]
    args.pool_workers, args.pool_start_concurrency = 4, 1
    args.pool_start_timeout_seconds, args.pool_command_timeout_seconds = 1200, 300
    args.pool_memory_limit_gib, args.memory_guard_gib = 64, 64
    args.pool_worker_address_space_gib = None
    args.synthetic_smoke, args.synthetic_stdlib_only = False, True
    args.baseline_ref = "133e35aec7b83b9d79888c46092f64d518e97299"
    args.validation_mode, args.cpu_reference_role = "exploratory", "cpu-internal"
    args.cache_mode, args.warm_repeats = "persistent", 5
    args.task_source_indices = [i % 64 for i in range(TASKS)]
    args.output_dir = args.output_dir / f"rank-{rank}"
    args.cache_root = args.cache_root / f"rank-{rank}"
    return args


def execute_rank(pool, exchange, command, output_root):
    sequence, operation = command["sequence"], command["operation"]
    deadline = time.monotonic() + 300
    before = os.times()
    values = pool.command(operation)
    response = {"sequence": sequence, "rank": exchange.rank,
                "completed_task_ids": rank_tasks(exchange.rank),
                "worker_CPU_samples": pool.last_worker_samples,
                "controller_CPU_seconds": sum(os.times()[:2]) - sum(before[:2])}
    if values is not None:
        label = command.get("label", "current")
        path = output_root / f"rank-{exchange.rank}-{label}.pkl"
        response["artifact"] = bounded_io(lambda: atomic_pickle(path, values), pool, deadline,
                                           "rank full-output serialization")
    response["controller_CPU_seconds"] = sum(os.times()[:2]) - sum(before[:2])
    pool.check_resources()
    exchange.put(f"response-{exchange.rank}", response)


def gather(exchange, responses, *, consume=None, check=None):
    validate_completion([response["completed_task_ids"] for response in responses])
    for response in responses:
        if check is not None:
            check()
        record = response["artifact"]
        path = exchange.directory / record["path"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                if check is not None:
                    check()
        if path.stat().st_size != record["bytes"] or digest.hexdigest() != record["sha256"]:
            raise ValueError("full output shard hash/size mismatch")
        with path.open("rb") as stream:
            values = pickle.load(stream)
        if check is not None:
            check()
        validate_completion([values.keys()], rank_tasks(response["rank"]))
        if consume is not None:
            consume(response["rank"], values)
        del values


def bounded_io(operation, pool, deadline, label):
    """Keep memory/deadline monitoring alive during blocking filesystem IO."""
    arrivals = queue.Queue()
    def read():
        try:
            arrivals.put((operation(), None))
        except BaseException as exc:
            arrivals.put((None, exc))
    threading.Thread(target=read, daemon=True).start()
    while True:
        pool.check_resources()
        if time.monotonic() >= deadline:
            raise TimeoutError(label + " exceeded command deadline")
        try:
            result, error = arrivals.get(timeout=.1)
        except queue.Empty:
            continue
        if error is not None:
            raise error
        return result


def close_and_publish_terminal(pool, exchange, record):
    """Cleanup is part of success; a close error cannot leave terminal complete."""
    try:
        pool.close()
    except BaseException as exc:
        exchange.abort("worker cleanup failed: " + str(exc))
        raise
    exchange.put(f"terminal-{exchange.rank}", record)


def load_references(args):
    from scripts.dev import benchmark_global_scale as scale
    from scripts.dev.global_cpu_candidate_identity import candidate_identity
    from scripts.dev.global_server_reference import load_reference, validate_cpu_reference_admission
    scale.jax.config.update("jax_enable_x64", True)
    args.baseline_ref = "133e35aec7b83b9d79888c46092f64d518e97299"
    args.warm_repeats = 5
    runtime = scale.base.metadata(args)
    if (runtime["jax"] != "0.4.38" or runtime["jaxlib"] != "0.4.38" or runtime["gpu_count"]
            or len(runtime["device_details"]) != 1 or runtime["device_details"][0]["platform"] != "cpu"):
        raise RuntimeError("accepted CPU-only JAX/jaxlib0.4.38 single native device required")
    source = candidate_identity(args, ROOT)
    admission = validate_cpu_reference_admission(args.cpu_reference_admission_record,
        args.expected_cpu_reference_admission_sha256, args.cpu_reference_dir, expected_source=source)
    lanes, second = scale.read_prepared(args.prepared_input, args.config)
    if len(lanes) != 64 or len(second) != 64 or len({lane.landpoint_id for lane in lanes}) != 64:
        raise ValueError("exact FULL64 unique sources required")
    screen = scale.screen_inputs(lanes, second)
    # Build current input/science identity; never substitute the old source's
    # identity for a candidate measurement or merely trust a copied receipt.
    identity = scale.base.stage_identity(args, lanes, second, runtime, include_git_head=True)
    identity.update(precision_policy=scale.PRECISION_POLICY, validation_mode="exploratory",
                    cpu_reference_role="cpu-internal", numerical_reference_sha256=GPU_SHA)
    cpu, cpu_origin = load_reference(args.cpu_reference_dir, identity,
        name="B64_server_scalar_v1", points=64, cpu_reference_role="cpu-internal",
        cpu_reference_admission_record=args.cpu_reference_admission_record,
        expected_cpu_reference_admission_sha256=args.expected_cpu_reference_admission_sha256,
        candidate_provenance=source)
    gpu, gpu_origin = load_reference(args.gpu_reference_dir, identity)
    if gpu_origin["sha256"] != GPU_SHA:
        raise ValueError("GPU reference SHA changed")
    sentinel = scale.base.roughheight_sentinel_contract(lanes[0])
    return scale, cpu, gpu, sentinel, {"candidate": source, "CPU_origin": cpu_origin,
        "GPU_origin": gpu_origin, "screen": screen,
        "landpoint_ids": [lane.landpoint_id for lane in lanes]}


def coordinate(args, exchange, pool, recorder):
    from scripts.dev.global_server_reference import finite_tolerance_failure
    scale, cpu, gpu, sentinel, origins = load_references(args)
    jax, np, base = scale.jax, scale.np, scale.base
    cpu_points = [jax.tree_util.tree_map(lambda leaf, i=i: np.asarray(leaf)[i], cpu) for i in range(64)]
    gpu_points = [jax.tree_util.tree_map(lambda leaf, i=i: np.asarray(leaf)[i], gpu) for i in range(64)]
    sequence, samples, rounds = 0, {"core": [], "wrapper": []}, []
    def dispatch(operation, label="current", timed=True):
        nonlocal sequence
        sequence += 1
        controller_before = sum(os.times()[:2])
        started = time.monotonic()
        command = {"sequence": sequence, "operation": operation, "label": label}
        exchange.put("command", command)
        execute_rank(pool, exchange, command, exchange.directory)
        responses = exchange.all("response", deadline=started + 300, sequence=sequence, check=pool.check_resources)
        validate_completion([response["completed_task_ids"] for response in responses])
        if operation in {"wrapper", "outputs"}:
            bounded_io(lambda: gather(exchange, responses), pool, started + 300, "global full-output gather")
        elapsed = time.monotonic() - started
        controller_cpu = sum(os.times()[:2]) - controller_before
        total_cpu = controller_cpu + sum(response["controller_CPU_seconds"] for response in responses[1:])
        total_cpu += sum(sample["process_CPU_user_system_seconds_delta"]
                         for response in responses for sample in response["worker_CPU_samples"])
        rounds.append({"sequence": sequence, "operation": operation, "label": label,
                       "global_wall_seconds": elapsed, "ranks": responses, "timed_sample": timed,
                       "recorded_group_process_CPU_seconds": total_cpu,
                       "allocated48_CPU_utilization_fraction": total_cpu / (48 * elapsed),
                       "CPU_scope": "all workers plus rank controllers; rank0 includes global gather; small final receipt/idle polling tails omitted; final lifetime and full-parent sacct are separate"})
        recorder.result["rounds"] = rounds
        recorder.flush()
        return elapsed, responses
    first_core_seconds, initial = dispatch("run", timed=False)
    _, initial = dispatch("outputs", "first", timed=False)
    gates = recorder.result["gates"]
    def validate_first(rank, values):
        for task in sorted(values):
            pool.check_resources()
            point = task % 64
            for name, expected in (("CPU_scalar_strict", cpu_points[point]), ("GPU_exploratory", gpu_points[point])):
                gate = {"task_id": task, "source_point_id": point, "role": name,
                        **base.compare(values[task], expected, sentinel_paths=sentinel)}
                gates.append(gate)
                if gate.get("compared_leaves") != 760:
                    raise AssertionError("complete native output comparison must cover all760 leaves")
                if gate["passed"] is not True and not (name == "GPU_exploratory" and finite_tolerance_failure(gate)):
                    raise AssertionError(f"fatal task gate {task}/{name}: {gate}")
        recorder.flush()
        pool.check_resources()
    gather(exchange, initial, consume=validate_first, check=pool.check_resources)
    for _ in range(5):
        seconds, _ = dispatch("run")
        samples["core"].append(seconds)
    first_wrapper_seconds, reset = dispatch("wrapper", "reset", timed=False)
    def validate_reset(rank, values):
        pool.check_resources()
        with (exchange.directory / f"rank-{rank}-first.pkl").open("rb") as stream:
            first = pickle.load(stream)
        for task in sorted(values):
            pool.check_resources()
            gate = {"task_id": task, "source_point_id": task % 64, "role": "frozen_reset_strict",
                    **base.compare(values[task], first[task], sentinel_paths=sentinel)}
            gates.append(gate)
            if gate.get("compared_leaves") != 760 or gate["passed"] is not True:
                raise AssertionError(f"fatal frozen reset task {task}: {gate}")
        recorder.flush()
        pool.check_resources()
    gather(exchange, reset, consume=validate_reset, check=pool.check_resources)
    for _ in range(5):
        seconds, _ = dispatch("wrapper")
        samples["wrapper"].append(seconds)
    metrics = {name: {"samples_seconds": values, "median_seconds": statistics.median(values),
        "lane_days": 28672, "lane_days_per_second": 28672 / statistics.median(values)}
        for name, values in samples.items()}
    gate_counts = {}
    for role in ("CPU_scalar_strict", "GPU_exploratory", "frozen_reset_strict"):
        selected = [gate for gate in gates if gate["role"] == role]
        failed_sources = sorted({gate["source_point_id"] for gate in selected if gate["passed"] is not True})
        gate_counts[role] = {"compared_tasks": len(selected),
            "passed_tasks": sum(gate["passed"] is True for gate in selected),
            "failed_tasks": sum(gate["passed"] is not True for gate in selected),
            "compared_unique_sources": len({gate["source_point_id"] for gate in selected}),
            "failed_source_indices": failed_sources,
            "source_pass_requires": "every actual repeated-task gate for that source passed"}
    recorder.result.update(status="completed_exploratory_CPU48_independent", measurement_status="complete",
        scientific_acceptance=False, gates=gates, gate_counts=gate_counts, metrics=metrics, origins=origins,
        first_core_seconds=first_core_seconds, first_wrapper_seconds=first_wrapper_seconds,
        full_output_artifacts={"first": [item["artifact"] for item in initial],
                               "frozen_reset": [item["artifact"] for item in reset]},
        task_mapping=[{**task, "source_landpoint_id": origins["landpoint_ids"][task["source_point_id"]]}
                      for task in task_mapping()], unique_sources=64, capacity_tasks=2048,
        core_boundary="rank0 monotonic before atomic dispatch through every synchronized rank completion receipt; no full output gather",
        wrapper_boundary="same global dispatch through complete host serialization, shared filesystem transfer, SHA verification, unpickle and native full-output gather of every task; scientific comparison excluded",
        GPU_comparison="historical repeated FULL64 B1024x2; no GPU rerun; historical3 failed sources would repeat as96 tasks if reproduced; actual2048 comparisons/counts recorded, never prefilled",
        cost_scope="whole Slurm allocation48 once, external parent sacct authoritative; no rank/step sums")
    recorder.flush()
    sequence += 1
    exchange.put("command", {"sequence": sequence, "operation": "close"})


def main():
    args = parser().parse_args()
    if args.dry_run:
        print(json.dumps({"status": "preparation_only", "model_execution": False,
            "JAX_imported": "jax" in sys.modules, "nodes": 12, "CPUs_per_node": 4,
            "total_CPUs": 48, "tasks": TASKS, "lane_days": 28672,
            "worker_task_counts": [len(worker_tasks(rank, local)) for rank in range(12) for local in range(4)],
            "mapping": "task_id=i;source_point_id=i%64;repeat_id=i//64;worker=i%48;rank=worker//4",
            "startup_seconds": 3600, "worker_timeout_seconds": 1200, "command_timeout_seconds": 300,
            "cache_hit_claim": False}, indent=2))
        return 0
    root = args.output_dir.resolve()
    rank = int(os.environ.get("SLURM_PROCID", -1))
    owner = claim_rank(root, rank)
    exchange = Exchange(root, rank)
    pool, recorder = None, None
    def stopped(number, frame):
        raise InterruptedError(f"signal {number}")
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, stopped)
    try:
        validate_environment(1)
        resources = admit_rank()
        resources["memory_admission"] = existing.memory_guard(64)
        exchange.put(f"admission-{rank}", resources)
        if rank == 0:
            all_resources = exchange.all("admission", deadline=time.monotonic() + 120)
            validate_admissions(all_resources)
            from scripts.dev.global_cpu_candidate_identity import candidate_identity
            from scripts.dev.global_server_reference import validate_cpu_reference_admission
            candidate = candidate_identity(args, ROOT)
            if candidate["execution_commit"] != owner["execution_commit"]:
                raise RuntimeError("launcher owner execution commit differs from actual candidate")
            admission = validate_cpu_reference_admission(args.cpu_reference_admission_record,
                args.expected_cpu_reference_admission_sha256, args.cpu_reference_dir, expected_source=candidate)
            exchange.put("admission-release", {"all_passed": True, "resources": all_resources,
                "candidate_identity": candidate, "scalar_admission_sha256": admission["sha256"]})
        release = exchange.get("admission-release", deadline=time.monotonic() + 120)
        validate_admissions(release["resources"])
        # This is the first possible JAX boundary, after all twelve admissions.
        bind(resources["selected_logical_cpus"][:1], one_thread=True)
        startup_deadline = time.monotonic() + 3600
        original_args = argparse.Namespace(**vars(args))
        worker_args = worker_arguments(args, rank)
        # Recorder is lazy-imported JAX code, only after global stdlib admission.
        from scripts.dev.benchmark_global_batch import Recorder
        recorder = Recorder(root / f"rank-{rank}")
        recorder.result.update(resources=resources, global_admission=release,
                               status="starting", scientific_acceptance=False)
        pool = LocalPool(worker_args, recorder, resources["selected_logical_cpus"], exchange, startup_deadline)
        exchange.put(f"ready-{rank}", {"rank": rank, "workers": recorder.result["pool_workers"]})
        if rank == 0:
            ready_records = exchange.all("ready", deadline=startup_deadline, check=pool.check_resources)
            for item in ready_records:
                for worker in item["workers"]:
                    runtime = worker["environment"]
                    if (runtime["jax"] != "0.4.38" or runtime["jaxlib"] != "0.4.38"
                            or runtime["gpu_count"] or len(runtime["device_details"]) != 1
                            or runtime["device_details"][0]["platform"] != "cpu"):
                        raise RuntimeError("every independent worker requires CPU-only JAX/jaxlib0.4.38")
            exchange.put("ready-release", {"all_ready": True})
        exchange.get("ready-release", deadline=startup_deadline, check=pool.check_resources)
        if rank == 0:
            coordinate(original_args, exchange, pool, recorder)
        else:
            sequence = 1
            while True:
                command = exchange.get("command", deadline=startup_deadline + 1800,
                                       sequence=sequence, check=pool.check_resources)
                if command["operation"] == "close":
                    break
                execute_rank(pool, exchange, command, root)
                sequence += 1
        recorder.result["worker_final_metadata"] = pool.records()
        recorder.result["rank_lifetime_controller_CPU_seconds"] = sum(os.times()[:2])
        recorder.result["rank_lifetime_worker_CPU_seconds"] = sum(
            item["process_CPU_user_system_seconds"] for item in recorder.result["worker_final_metadata"])
        recorder.flush()
        # A terminal success certifies owned-worker reclamation as well as work.
        # Cleanup exceptions must enter the global failure path before any
        # success receipt exists. finally remains an idempotent fallback.
        close_and_publish_terminal(pool, exchange, {"rank": rank, "status": "complete",
            "controller_CPU_seconds": recorder.result["rank_lifetime_controller_CPU_seconds"],
            "worker_CPU_seconds": recorder.result["rank_lifetime_worker_CPU_seconds"]})
        if rank == 0:
            totals = exchange.all("terminal", deadline=time.monotonic() + 300, check=pool.check_resources)
            atomic_json(root / "terminal.json", {"status": "complete", "ranks": totals,
                "total_recorded_process_CPU_seconds": sum(r["controller_CPU_seconds"] + r["worker_CPU_seconds"] for r in totals),
                "scientific_acceptance": False})
        return 0
    except BaseException as exc:
        exchange.abort(str(exc))
        if recorder is not None:
            recorder.result.update(status="failed", message=str(exc), traceback=traceback.format_exc(),
                                   scientific_acceptance=False)
            recorder.flush()
        raise
    finally:
        if pool is not None:
            pool.close(abort=any(root.glob("failure-*.json")))
        if recorder is not None:
            recorder.stop.set()
            recorder.flush()


if __name__ == "__main__":
    raise SystemExit(main())
