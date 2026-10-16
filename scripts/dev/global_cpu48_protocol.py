"""Stdlib-only fixed CPU48 task mapping, admission, and atomic rank protocol.

No model or JAX imports. Shared-file messages are consolidated per rank/phase;
only rank0's monotonic clock measures complete group operations.
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

from scripts.dev.global_server_resources import allocated_tres_cpu_count, physical_cores

RANKS, WORKERS, TASKS, SOURCES = 12, 4, 2048, 64


def task_mapping():
    return [{"task_id": i, "source_point_id": i % SOURCES,
             "repeat_id": i // SOURCES, "rank": (i % 48) // WORKERS,
             "local_worker": i % WORKERS, "global_worker": i % 48}
            for i in range(TASKS)]


def worker_tasks(rank, local_worker):
    if not 0 <= rank < RANKS or not 0 <= local_worker < WORKERS:
        raise ValueError("rank/local worker outside fixed CPU48 layout")
    return list(range(rank * WORKERS + local_worker, TASKS, RANKS * WORKERS))


def rank_tasks(rank):
    return sorted(task for local in range(WORKERS) for task in worker_tasks(rank, local))


def validate_completion(groups, expected=None):
    expected = list(range(TASKS)) if expected is None else list(expected)
    flattened = [task for group in groups for task in group]
    if len(flattened) != len(set(flattened)) or sorted(flattened) != sorted(expected):
        raise ValueError("task completion duplicated, omitted, or included an unexpected task")
    return sorted(flattened)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def claim_rank(directory, rank, *, environ=None):
    """Only a fresh launcher-owned run and one process per rank may enter."""
    env = os.environ if environ is None else environ
    directory = Path(directory)
    owner = json.loads((directory / "run-owner.json").read_text(encoding="utf-8"))
    if (owner.get("schema") != "cpu48-independent-launch-owner-v1"
            or not env.get("ORCHJAX_CPU48_RUN_TOKEN")
            or owner.get("run_token") != env["ORCHJAX_CPU48_RUN_TOKEN"]
            or owner.get("job_id") != env.get("SLURM_JOB_ID")
            or not 0 <= rank < RANKS):
        raise RuntimeError("direct/unbound CPU48 entry prohibited; use a fresh launcher-owned run")
    # Exclusive create prevents two copies of a rank from consuming the same
    # command or accepting stale protocol files. Claims persist on all exits.
    with (directory / f"rank-{rank}.claim").open("x", encoding="utf-8") as stream:
        json.dump({"rank": rank, "pid": os.getpid(), "run_token": owner["run_token"]}, stream)
    return owner


class Exchange:
    """Single-use run directory; monotonic deadlines never use remote clocks."""
    def __init__(self, directory, rank, *, poll_seconds=.1):
        self.directory, self.rank = Path(directory), rank
        self.poll_seconds = poll_seconds

    def put(self, key, value):
        atomic_json(self.directory / (key + ".json"), value)

    def abort(self, reason):
        self.put(f"failure-{self.rank}", {"rank": self.rank, "reason": str(reason)})

    def check_abort(self):
        failed = sorted(self.directory.glob("failure-*.json"))
        if failed:
            raise RuntimeError("global rank failure: " + failed[0].read_text(encoding="utf-8"))

    def get(self, key, *, deadline, sequence=None, check=None):
        path = self.directory / (key + ".json")
        while True:
            self.check_abort()
            if check is not None:
                check()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"global protocol deadline waiting for {key}/{sequence}")
            if path.exists():
                value = json.loads(path.read_text(encoding="utf-8"))
                if sequence is None or value.get("sequence") == sequence:
                    return value
                if value.get("sequence", -1) > sequence:
                    raise ValueError("protocol sequence advanced without acknowledgement")
            time.sleep(self.poll_seconds)

    def all(self, prefix, *, deadline, sequence=None, check=None):
        return [self.get(f"{prefix}-{rank}", deadline=deadline, sequence=sequence, check=check)
                for rank in range(RANKS)]


def admit_rank(*, environ=None, allowed=None, sysfs=Path("/sys/devices/system/cpu"), hostname=None):
    env = os.environ if environ is None else environ
    hostname = platform.node() if hostname is None else hostname
    tres = env.get("ORCHJAX_SLURM_ALLOC_TRES", "").split(",")
    if (not env.get("SLURM_JOB_ID") or env.get("SLURM_JOB_PARTITION") != "cnall"
            or int(env.get("SLURM_NTASKS", 0)) != RANKS
            or int(env.get("SLURM_JOB_NUM_NODES", 0)) != RANKS
            or int(env.get("SLURM_CPUS_PER_TASK", 0)) != WORKERS
            or int(env.get("SLURM_LOCALID", -1)) != 0
            or env.get("ORCHJAX_PARENT_CPU_COUNT") != "48"
            or env.get("ORCHJAX_SLURM_ALLOC_CPUS") != "48"
            or env.get("ORCHJAX_SLURM_ALLOC_NODES") != "12"
            or env.get("ORCHJAX_SLURM_ALLOC_TRES_SOURCE") not in {"AllocTRES", "TRES", "AllocTRES+TRES"}
            or [item for item in tres if item.startswith("billing=")] != ["billing=48"]
            or [item for item in tres if item.startswith("node=")] != ["node=12"]
            or any("gpu" in item.lower() for item in tres)
            or allocated_tres_cpu_count(env.get("ORCHJAX_SLURM_ALLOC_TRES", "")) != 48):
        raise RuntimeError("requires exact cnall 12nodes/12tasks/4CPU and parent cpu=48 allocation")
    rank = int(env.get("SLURM_PROCID", -1))
    if not 0 <= rank < RANKS or hostname.startswith(("cln", "test", "ibtest", "gln")):
        raise RuntimeError("invalid rank or prohibited login/diagnostic hostname")
    if env.get("SLURM_JOB_GPUS") or env.get("SLURM_STEP_GPUS"):
        raise RuntimeError("CPU48 allocation must contain no GPU")
    allowed = sorted(os.sched_getaffinity(0)) if allowed is None else sorted(allowed)
    topology = physical_cores(allowed, sysfs)
    selected, seen = [], set()
    for record in topology:
        key = record["package_id"], record["physical_core_id"]
        if key not in seen:
            selected.append(record["logical_cpu"])
            seen.add(key)
    if len(selected) != WORKERS:
        raise RuntimeError("rank affinity must enclose exactly four unique physical cores")
    return {"rank": rank, "hostname": hostname, "selected_logical_cpus": selected,
            "topology": topology, "original_affinity": allowed, "admission_passed": True,
            "parent_allocated_CPUs": 48, "controller_shares_worker0_core": True,
            "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            "Slurm": {key: value for key, value in env.items() if key.startswith("SLURM_")}}


def validate_admissions(records):
    if (len(records) != RANKS or sorted(item.get("rank", -1) for item in records) != list(range(RANKS))
            or len({item.get("hostname") for item in records}) != RANKS
            or any(item.get("admission_passed") is not True
                   or len(item.get("selected_logical_cpus", [])) != WORKERS for item in records)):
        raise ValueError("all twelve distinct nodes must pass exact four-core admission before JAX")
    return True
