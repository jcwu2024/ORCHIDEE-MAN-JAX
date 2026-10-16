"""Planning arithmetic from saved metadata only; no model or JAX imports."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "cpu-scalar-pool-n32-20261016"
saved = json.loads((BASE / "model-result.json").read_bytes())
GiB = 1024**3
warm = [w["runtime_observations"]["warm_complete"]["RSS_bytes"] / GiB for w in saved["workers"]]
hwm = [w["peak_RSS_bytes"] / GiB for w in saved["workers"]]
ready = saved["persistent_pool_ready_seconds"]
assert len(warm) == 4 and all(w["scalar_compile_count"] == 1 for w in saved["workers"])

scenarios = []
for nodes, workers in [(1, 48), (2, 24), (12, 4)]:
    scenarios.append({
        "nodes": nodes,
        "B1_workers_per_node": workers,
        "total_allocated_CPUs": 48,
        "RSS_arithmetic_GiB_per_node": [workers * min(warm), workers * max(warm)],
        "conditional_serial_cold_start_reference_seconds_per_node": ready * workers / 4,
        "scope": "planning arithmetic only: assumes original per-process RSS and serial cold-start costs; shared pages may be counted repeatedly; lane retention differs; no residency or runtime measurement",
    })

result = {
    "schema": "cpu48_saved_resource_planning_v1",
    "observed_job": 15897520,
    "observed_only": {
        "workers": 4,
        "retained_unique_points_each": 16,
        "warm_RSS_GiB_each": warm,
        "process_HWM_GiB_each": hwm,
        "sampled_conservative_controller_plus_worker_RSS_peak_bytes": 36123975680,
        "sampled_conservative_peak_GiB": 36123975680 / GiB,
        "pool_all_ready_seconds": ready,
        "cache_hits": 0,
        "one_compile_each": True,
    },
    "planning_scenarios_NOT_measurements": scenarios,
    "recommended_preparation": {
        "nodes": 12,
        "CPUs_and_B1_workers_per_node": 4,
        "allocated_CPUs_total": 48,
        "wall_seconds": 5400,
        "startup_deadline_seconds": 3600,
        "startup_concurrency_per_node": 1,
        "worker_startup_timeout_seconds": 1200,
        "command_timeout_seconds": 300,
        "sampled_RSS_abort_GiB_per_node": 64,
        "host_MemAvailable_guard_GiB_per_node": 64,
        "Slurm_memory_reservation": None,
        "RLIMIT_AS": None,
        "CPUs_only_no_GPU_no_exclusive_no_requeue": True,
        "ordered_task_count": 2048,
        "source_unique_points": 64,
        "source_index": "task_id % 64",
        "repeat_index": "task_id // 64",
        "point_days_per_sample": 2048 * 14,
        "worker_task_counts": [len(range(i, 2048, 48)) for i in range(48)],
        "maximum_allocated_core_hours": 48 * 5400 / 3600,
        "maximum_CNY_unverified_rates_0_05_and_0_07": [48 * 1.5 * r for r in (0.05, 0.07)],
        "submission_count": 0,
        "deployed": False,
    },
    "minimum_missing_evidence_not_executed": [
        "48 process residency is unmeasured. Original 16 retained points/worker differs from this proposed four unique source points and 42/43 completed task outputs per worker. Repeated task input/device buffers may duplicate storage; fewer source points does not establish lower RSS, compiler/executable footprint or output residency.",
        "RSS is not PSS. If a single-node route is reconsidered, a bounded two-worker diagnostic should record RSS/PSS/private pages before compilation, after ready and after a frozen forward, with same canonical B1 template; no such diagnostic is launched by this stage.",
        "A common template would need an observed second-process cache HIT, full scalar/reset numerical checks and measured post-hit RSS before claiming compile reuse or lower residency. A cache hit cannot be assumed from matching abstract input metadata.",
        "12-node allocation, each exact-four physical-core admission, simultaneous startup on different hosts, shared-filesystem transfer time and global completed-work timing remain unmeasured.",
        "CPU scheduler memory_MiB=1 is a configuration limitation, not OS capacity. No --mem reservation is justified from that field; MemAvailable and sampled RSS guards are runtime abort checks, not reservation or hard memory containment.",
    ],
    "route_comparison": {
        "one_node_48_without_cache_reuse": "RSS arithmetic exceeds nominal 192GB class capacity; repeated shared pages and PSS are unknown, so this is a risk scenario rather than proof of impossible residency. Serial compilation reference is about 9.73h, not a measured 48-worker startup.",
        "two_nodes_24_without_cache_reuse": "Lower planning RSS per node, but serial startup reference is about 4.87h per node before useful measurement; a 90min object is not justified. Concurrency changes would need new peak-memory evidence.",
        "twelve_nodes_four_without_cache_reuse": "Reuses the measured local four-worker startup and memory policy, with all nodes starting concurrently. Avoids a cache-fix prerequisite but adds distributed orchestration and shared-storage transfer; no global time or speedup is promised.",
        "CPU_only_GPU_partition": "Scheduler advertises 320000MiB and 112 logical CPUs/8 GPUs, but CPU-only scheduling eligibility, exact-48-physical-core request and billing envelope are unverified; not the recommended executable object.",
    },
    "science": "unchanged B1 physics, 760 native leaves/masks/dtypes, original tolerances and GPU finite-tolerance failures/scientific_acceptance=false",
    "full_parent_allocation_counted_once": True,
    "no_new_model_lower_compile_or_job": True,
}
assert sorted(result["recommended_preparation"]["worker_task_counts"]) == [42] * 16 + [43] * 32
(HERE / "resource-budget.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"observed_warm_RSS_GiB_range": [min(warm), max(warm)], "planning_scenarios_NOT_measurements": scenarios, "maximum_core_hours": 72, "maximum_CNY": [3.60, 5.04], "model_or_job_execution": False}, indent=2))
