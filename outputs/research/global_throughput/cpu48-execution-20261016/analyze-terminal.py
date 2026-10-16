"""Stdlib saved terminal metadata analysis; no model/arrays/remote operations."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
RAW = OUT / "terminal-15916204"


def cpu_seconds(value):
    pieces = [Decimal(piece) for piece in value.split(":")]
    result = Decimal(0)
    for piece in pieces:
        result = result * 60 + piece
    return result


def main():
    rows = list(csv.DictReader((RAW / "sacct-all-rows.psv").read_text().splitlines(), delimiter="|"))
    parents = [row for row in rows if row["JobIDRaw"] == "15916204"]
    assert len(parents) == 1
    parent = parents[0]
    assert parent["State"] == "FAILED" and parent["ExitCode"] == "2:0"
    assert (parent["ElapsedRaw"], parent["AllocCPUS"], parent["NNodes"], parent["CPUTimeRAW"]) == ("1", "48", "12", "48")
    tres = dict(item.split("=", 1) for item in parent["AllocTRES"].split(","))
    assert tres == {"billing": "48", "cpu": "48", "node": "12"}
    control = (RAW / "scontrol-one-line.txt").read_text().strip()
    fields = dict(item.split("=", 1) for item in control.split() if "=" in item)
    assert "AllocTRES" not in fields and fields["TRES"] == "cpu=48,node=12,billing=48"
    assert fields["NumCPUs"] == "48" and fields["NumNodes"] == "12"
    parser = (RAW / "pinned-startup-parser.txt").read_text()
    assert "case \"$item\" in AllocTRES=*)" in parser and " TRES=*)" not in parser
    assert "requires parent48 CPU/12node exact allocation" in (RAW / "stdout.txt").read_text()
    protocol = (RAW / "execution-and-protocol-state.txt").read_text()
    assert "RUN_ROOT_exists=false" in protocol and "rank_count=0" in protocol and "worker_count=0" in protocol
    assert {row["JobIDRaw"] for row in rows} == {"15916204", "15916204.batch", "15916204.extern"}
    ledger = json.loads((OUT / "authorization-ledger.json").read_text(encoding="utf-8"))
    assert ledger["submission_count"] == 1 and ledger["remaining"] == 0
    seconds, cpus = Decimal(parent["ElapsedRaw"]), Decimal(parent["AllocCPUS"])
    core_hours = seconds * cpus / 3600
    actual_cpu = cpu_seconds(parent["TotalCPU"])
    record = {"schema": "cpu48-independent-terminal-analysis-v1", "job_id": "15916204",
        "terminal_status": "FAILED", "exit_code": "2:0", "parent_row": parent,
        "elapsed_seconds": int(seconds), "allocated_CPUs": int(cpus), "nodes": 12, "GPU_count": 0,
        "parent_allocated_core_hours": str(core_hours),
        "unverified_CNY_at_005": str(core_hours * Decimal(".05")),
        "unverified_CNY_at_007": str(core_hours * Decimal(".07")),
        "parent_recorded_process_CPU_seconds": str(actual_cpu),
        "parent_recorded_user_CPU_seconds": str(cpu_seconds(parent["UserCPU"])),
        "parent_recorded_system_CPU_seconds": str(cpu_seconds(parent["SystemCPU"])),
        "short_startup_busy_core_equivalents": str(actual_cpu / seconds),
        "short_startup_allocated_CPU_utilization_fraction": str(actual_cpu / (seconds * cpus)),
        "CPU_scope": "all-rows exact parent TotalCPU0.263 once; -X allocation-only table omits step usage and shows0; do not sum .batch/.extern or reuse historical jobs",
        "failure_stage": "launcher parent-allocation field parsing before RUN_ROOT/srun/ranks/JAX",
        "root_cause": "pinned launcher only accepts AllocTRES=; actual scontrol22.05.7 job-o returns TRES=; CPUs48/nodes12/billing48 were valid but allocated_tres stayed empty",
        "actual_scontrol_TRES": fields["TRES"], "launcher_AllocTRES_value": "",
        "rank_count": 0, "worker_count": 0, "srun_steps": 0, "RUN_ROOT_created": False,
        "model_execution": False, "JAX_import_or_lower_compile_reached": False,
        "not_reached": ["12node physical-core admission", "global admission barrier", "worker startup/cache", "RSS/HWM/PSS", "CPU strict2048x760", "frozen reset2048x760", "GPU actual task/source gates", "first core/wrapper", "5+5 warm global timing", "same2048 CPU/GPU throughput or unit-cost comparison"],
        "scientific_acceptance": False, "capacity_or_numerical_failure_proven": False,
        "runtime_Git_adapter_passed_before_submission": True,
        "submission_count": 1, "remaining": 0, "no_retry_resume_requeue": True,
        "proposed_minimal_next_fix_only": "future separately reviewed launcher accepts AllocTRES first or observed TRES fallback while retaining exact CPU/billing/node/noGPU gates; add actual non-dry startup fixtures with both field spellings/missing/conflicting/bad resource cases; no current source/pin change or submission",
        "scientific_arrays": "none produced; no arrays downloaded or bulk rehashed; future full arrays remain in place",
        "evidence_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in RAW.iterdir() if path.is_file()}}
    (OUT / "terminal-analysis.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("job_id", "terminal_status", "parent_allocated_core_hours", "unverified_CNY_at_005", "unverified_CNY_at_007", "parent_recorded_process_CPU_seconds", "rank_count", "worker_count", "remaining")}))


if __name__ == "__main__":
    main()
