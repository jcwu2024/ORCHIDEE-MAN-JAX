"""Stdlib-only allocation/cgroup/affinity evidence; never imports model/JAX.

Default operation is read-only. Optional selection is confined to a proven
same-job allocation cpuset and effective step cpuset, each with the exact
declared physical-core budget. Unknown/wider allocation masks are not proof.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.dev.global_server_resources import admit, physical_cores


def parse_cpus(value):
    result = set()
    if not value.strip():
        return result
    for part in value.strip().split(","):
        if not re.fullmatch(r"\d+(?:-\d+)?", part):
            raise ValueError("invalid CPU-list token: " + part)
        bounds = [int(item) for item in part.split("-")]
        first, last = bounds[0], bounds[-1]
        if last < first:
            raise ValueError("reversed CPU range")
        result.update(range(first, last + 1))
    return result


def unescape_mount(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def cpuset_mount(cgroup_text, mountinfo_text):
    """Resolve current v1 cpuset/v2 membership with the mount's root offset."""
    memberships = []
    for line in cgroup_text.splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        if "cpuset" in controllers.split(",") or hierarchy == "0" and controllers == "":
            memberships.append(("cgroup2" if hierarchy == "0" else "cgroup", path))
    for kind, membership in memberships:
        for line in mountinfo_text.splitlines():
            before, sep, after = line.partition(" - ")
            if not sep:
                continue
            left, right = before.split(), after.split()
            if right[0] != kind or kind == "cgroup" and "cpuset" not in right[2].split(","):
                continue
            mount_root, mount_point = map(unescape_mount, (left[3], left[4]))
            try:
                relative = PurePosixPath(membership).relative_to(PurePosixPath(mount_root))
            except ValueError:
                continue
            if ".." in relative.parts:
                raise ValueError("cgroup membership escapes mount")
            return {"version": 2 if kind == "cgroup2" else 1,
                    "membership": membership, "mount_root": mount_root,
                    "mount_point": mount_point, "current_path": str(Path(mount_point) / str(relative)),
                    "mountinfo_line": line}
    raise RuntimeError("no readable cpuset cgroup mount matches current membership")


def read_cpuset_hierarchy(mount, job_id):
    root = Path(mount["mount_point"]).resolve()
    current = Path(mount["current_path"]).resolve()
    if current != root and root not in current.parents:
        raise RuntimeError("resolved cpuset path escapes cgroup mount")
    records = []
    path = current
    while True:
        values, errors = {}, {}
        for name in ("cpuset.cpus", "cpuset.cpus.effective", "cpuset.effective_cpus", "cpuset.mems"):
            candidate = path / name
            try:
                values[name] = candidate.read_text().strip()
            except FileNotFoundError:
                pass
            except OSError as exc:
                errors[name] = str(exc)
        records.append({"path": str(path), "files": values, "read_errors": errors})
        if path == root:
            break
        path = path.parent
    # Each explicit mask is a constraint; empty inherited masks add no proof.
    effective = None
    for record in reversed(records):
        files = record["files"]
        masks = [parse_cpus(files[name]) for name in
                 ("cpuset.cpus", "cpuset.cpus.effective", "cpuset.effective_cpus")
                 if files.get(name)]
        for mask in masks:
            effective = mask if effective is None else effective & mask
        record["effective_cpus_from_hierarchy"] = sorted(effective) if effective is not None else None
        record["own_explicit_cpu_constraint"] = bool(masks)
    job_name = re.compile(r"job_" + re.escape(str(job_id)) + r"(?:\.scope)?$")
    allocation = next((item for item in records if job_name.fullmatch(Path(item["path"]).name)), None)
    step = next((item for item in records if re.fullmatch(r"step_[^/]+", Path(item["path"]).name)), None)
    return {"ancestors_current_to_mount": records, "allocation": allocation, "step": step,
            "current_effective_cpus": records[0]["effective_cpus_from_hierarchy"]}


def distinct_keys(records):
    return sorted({(item["package_id"], item["physical_core_id"]) for item in records})


def selection_plan(hierarchy, budget, topology):
    """Fail closed unless job and current step masks prove the exact budget."""
    allocation, step = hierarchy.get("allocation"), hierarchy.get("step")
    if not allocation or not allocation["own_explicit_cpu_constraint"]:
        raise RuntimeError("same-job allocation cpuset has no explicit CPU constraint")
    if not step:
        raise RuntimeError("no same-job step cgroup found")
    allocation_cpus = set(allocation["effective_cpus_from_hierarchy"] or [])
    current_cpus = set(hierarchy["current_effective_cpus"] or [])
    if not allocation_cpus or not current_cpus:
        raise RuntimeError("allocation/current effective CPU masks are unavailable or empty")
    by_cpu = {item["logical_cpu"]: item for item in topology}
    if not (allocation_cpus | current_cpus) <= by_cpu.keys():
        raise RuntimeError("incomplete topology for proven CPU masks")
    allocation_keys = distinct_keys([by_cpu[cpu] for cpu in allocation_cpus])
    if len(allocation_keys) != budget:
        raise RuntimeError("allocation cpuset does not prove exactly the declared physical-core budget")
    candidates = sorted(allocation_cpus & current_cpus)
    selected, seen = [], set()
    for cpu in candidates:
        item = by_cpu[cpu]
        key = item["package_id"], item["physical_core_id"]
        if key not in seen:
            selected.append(cpu)
            seen.add(key)
    if len(selected) != budget:
        raise RuntimeError("current step cpuset cannot contain the declared distinct physical cores")
    return {"selected_cpus": selected, "physical_keys": [list(key) for key in sorted(seen)],
            "allocation_membership_verified": True, "current_cgroup_membership_verified": True,
            "scope": "diagnostic process only, within proven same-job allocation/current cgroup; no parent mask change"}


def collect(budget, *, proc=Path("/proc"), sysfs=Path("/sys/devices/system/cpu")):
    cgroup_text = (proc / "self/cgroup").read_text()
    mountinfo_text = (proc / "self/mountinfo").read_text()
    status = (proc / "self/status").read_text()
    affinity = sorted(os.sched_getaffinity(0))
    result = {"schema": "global_cpu_binding_diagnostic_v1",
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": socket.gethostname(), "pid": os.getpid(), "budget": budget,
        "task_affinity": affinity, "proc_self_cgroup": cgroup_text,
        "proc_status_Cpus_allowed_list": next((line.split(":", 1)[1].strip() for line in status.splitlines()
                                               if line.startswith("Cpus_allowed_list:")), None),
        "Slurm": {key: value for key, value in os.environ.items() if key.startswith("SLURM_")
                  and not key.startswith("SLURM_SPANK")},
        "JAX_imported": "jax" in sys.modules, "model_execution": False,
        "affinity_changed": False, "physical_model_admission": "not attempted"}
    try:
        mount = cpuset_mount(cgroup_text, mountinfo_text)
        hierarchy = read_cpuset_hierarchy(mount, os.environ.get("SLURM_JOB_ID", ""))
        result.update(cpuset_mount=mount, cgroup=hierarchy)
        cpus = set(affinity)
        for record in hierarchy["ancestors_current_to_mount"]:
            cpus.update(record["effective_cpus_from_hierarchy"] or [])
    except (OSError, ValueError, RuntimeError) as exc:
        result["cgroup_unavailable_reason"] = str(exc)
        cpus = set(affinity)
    topology = physical_cores(cpus, sysfs)
    result["topology"] = topology
    affinity_records = [item for item in topology if item["logical_cpu"] in affinity]
    result["task_unique_physical_keys"] = [list(key) for key in distinct_keys(affinity_records)]
    result["task_physical_core_count"] = len(result["task_unique_physical_keys"])
    result["task_exact_physical_budget"] = result["task_physical_core_count"] == budget
    for label in ("allocation", "step"):
        record = result.get("cgroup", {}).get(label)
        if record:
            selected = set(record["effective_cpus_from_hierarchy"] or [])
            result[label + "_physical_keys"] = [list(key) for key in distinct_keys(
                [item for item in topology if item["logical_cpu"] in selected])]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(1, 4, 48), default=4)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--select-distinct", action="store_true")
    parser.add_argument("--probe-workers", action="store_true",
                        help="Four short-lived stdlib children, each verified/pinned within the same proven cpuset")
    parser.add_argument("--worker-cpu", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") not in ("cntest", "cnall", "cnmix"):
        parser.error("diagnostic execution requires an actual authorized compute allocation")
    result = collect(args.budget)
    result["label"] = args.label
    code = 0
    if args.probe_workers and not args.select_distinct:
        parser.error("worker probes require proven distinct-core selection")
    if args.select_distinct or args.worker_cpu is not None:
        try:
            plan = selection_plan(result.get("cgroup", {}), args.budget, result["topology"])
            selected = plan["selected_cpus"]
            if args.worker_cpu is not None:
                if args.worker_cpu not in selected:
                    raise RuntimeError("requested worker CPU is outside proven distinct-core selection")
                selected = [args.worker_cpu]
            os.sched_setaffinity(0, selected)
            actual = sorted(os.sched_getaffinity(0))
            if actual != sorted(selected):
                raise RuntimeError("kernel affinity differs from proven selection")
            result.update(selection=plan, affinity_changed=True, selected_task_affinity=actual,
                          selected_exact_physical_budget=len(selected) == args.budget,
                          worker_cpu=args.worker_cpu)
        except (OSError, RuntimeError, ValueError) as exc:
            result["selection"] = {"status": "blocked", "reason": str(exc)}
            code = 2
    if args.worker_cpu is not None:
        result["physical_model_admission"] = "not attempted: single-core stdlib diagnostic child"
    elif os.environ.get("SLURM_JOB_PARTITION") in ("cnall", "cnmix"):
        try:
            result["physical_model_admission"] = {"status": "passed", "resources": admit("pool", args.budget)}
        except (OSError, RuntimeError, ValueError) as exc:
            result["physical_model_admission"] = {"status": "failed", "reason": str(exc)}
    else:
        result["physical_model_admission"] = "not attempted: cntest cannot certify physical-performance admission"
    if args.probe_workers and code == 0:
        worker_root = args.output.parent / (args.output.stem + "-workers")
        worker_root.mkdir()
        children = []
        for cpu in result["selection"]["selected_cpus"]:
            output = worker_root / f"cpu{cpu}.json"
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--budget", str(args.budget),
                "--label", args.label + f"-worker-cpu{cpu}", "--output", str(output), "--worker-cpu", str(cpu)]
            children.append((cpu, output, subprocess.Popen(command, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
        probes = []
        for cpu, output, process in children:
            try:
                stdout, stderr = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
            receipt = json.loads(output.read_text()) if output.exists() else None
            probes.append({"cpu": cpu, "returncode": process.returncode, "stdout": stdout,
                "stderr": stderr, "receipt": str(output),
                "single_cpu_bound_and_proven": bool(receipt and process.returncode == 0
                    and receipt.get("selected_task_affinity") == [cpu]
                    and receipt["selection"].get("allocation_membership_verified")
                    and receipt["selection"].get("current_cgroup_membership_verified"))})
        result["stdlib_worker_probes"] = probes
        result["all_workers_bound_inside_proven_allocation"] = (
            len(probes) == args.budget and all(item["single_cpu_bound_and_proven"] for item in probes))
        result["worker_probe_scope"] = "short-lived stdlib metadata subprocesses; not model workers, throughput or memory-residence proof"
        if not result["all_workers_bound_inside_proven_allocation"]:
            code = 2
    assert "jax" not in sys.modules
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({key: result.get(key) for key in ("label", "hostname", "task_affinity",
        "task_physical_core_count", "allocation_physical_keys", "step_physical_keys", "selection",
        "selected_task_affinity", "physical_model_admission", "JAX_imported", "model_execution")}), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
