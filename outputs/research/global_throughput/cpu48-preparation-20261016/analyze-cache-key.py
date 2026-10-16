"""Read saved JSON/source only. Never import JAX, open pickle, lower or compile."""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
DEST = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/research/global_throughput/cpu-scalar-pool-n32-20261016"
PIN = "bae03d9ef78726f00987737cdc58eac705a922ae"
ANALYSIS_BASE = "80802b0efd481581c557b5b5d4842df91f47016b"
REPORT = SOURCE / "model-15897520/pool4/report.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def diff_paths(a, b, path=""):
    if type(a) is not type(b):
        return [path]
    if isinstance(a, dict):
        return [p for k in sorted(a.keys() | b.keys())
                for p in ([path + "/" + k] if k not in a or k not in b
                          else diff_paths(a[k], b[k], path + "/" + k))]
    if isinstance(a, list):
        result = [] if len(a) == len(b) else [path + "/length"]
        return result + [p for i, (x, y) in enumerate(zip(a, b))
                         for p in diff_paths(x, y, path + f"/{i}")]
    return [] if a == b else [path]


def small_gate(gate):
    return {k: gate.get(k) for k in ("name", "passed", "compared_leaves", "max_abs",
                                   "max_bound_ratio", "atol", "rtol", "gate_role")}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def main():
    top = git("rev-parse", "--show-toplevel")
    branch = git("branch", "--show-current")
    assert Path(top).resolve() == ROOT.resolve()
    assert branch == "research/global-throughput"
    report = read_json(REPORT)
    model = read_json(SOURCE / "model-result.json")
    reports = [read_json(REPORT.parent / f"workers/cpu{i}/report.json") for i in range(4)]
    baseline = reports[0]["compilations"]["pool_scalar_once"]
    workers = []
    process_ids = {"/stage_id", "/all_args_info_id", "/lowering_or_executable_id"}
    for i, r in enumerate(reports):
        c = r["compilations"]["pool_scalar_once"]
        differences = diff_paths(baseline["lowered_input_metadata"], c["lowered_input_metadata"])
        assert set(differences) <= process_ids
        messages = [e["message"] for e in c["cache_events"]]
        misses = [m for m in messages if "PERSISTENT COMPILATION CACHE MISS" in m]
        writes = [m for m in messages if "Writing jit_transition" in m]
        hits = [m for m in messages if "persistent compilation cache hit" in m.lower()]
        assert len(misses) == len(writes) == 1 and not hits
        cache_key = re.search(r"with key '([^']+)'", misses[0]).group(1)
        phase = next(p for p in r["phases"] if p["phase"] == "independent_scalar_nested_cache_cleared")
        selection = next(p for p in r["phases"] if p["phase"] == "pool_selected_inputs_retained")
        assert c["lowered_input_signature"] == baseline["lowered_input_signature"]
        assert c["compiled_input_signature"] == baseline["compiled_input_signature"]
        workers.append({
            "cpu": i, "template_point_index": selection["assigned_point_indices"][0],
            "template_landpoint_id": phase["landpoint_id"],
            "assigned_points": len(selection["assigned_point_indices"]),
            "stablehlo_sha256": c["stablehlo_sha256"], "persistent_key": cache_key,
            "cache_misses": len(misses), "cache_hits": len(hits), "cache_writes": len(writes),
            "lower_seconds": r["timing"]["pool_scalar_once_lower_seconds"],
            "compile_seconds": r["timing"]["pool_scalar_once_compile_seconds"],
            "input_signature": c["lowered_input_signature"],
            "lowered_metadata_difference_paths_vs_cpu0": differences,
            "recorded_dynamic_tree_shape_dtype_weak_type_difference_paths_vs_cpu0": [],
            "recorded_kept_indices_difference_paths_vs_cpu0": [],
            "recorded_debug_info_difference_paths_vs_cpu0": [],
            "scientific_static_difference_paths": [],
            "scientific_static_difference_scope": "saved all-64 compatibility PASS; exact static values were not collected",
        })
    assert len({w["stablehlo_sha256"] for w in workers}) == 4
    assert len({w["persistent_key"] for w in workers}) == 4
    policy = [w["cache_policy"] for w in report["pool_workers"]]
    assert all(p == policy[0] for p in policy)
    env_fields = ("python", "jax", "jaxlib", "numpy", "devices", "x64_enabled", "git_head", "backend_platform_version")
    envs = [w["environment"] for w in report["pool_workers"]]
    for field in env_fields:
        assert all(e[field] == envs[0][field] for e in envs)

    functions = {
        "scripts/dev/benchmark_global_server_cpu.py": ["SingleRunner", "pool_worker"],
        "scripts/dev/benchmark_global_batch.py": ["lower_compile", "independent_scalar_executable", "describe_aot_signature", "run_two"],
        "scripts/dev/benchmark_global_scale.py": ["read_prepared", "screen_inputs"],
        "jax_orchidee/driver/global_batch.py": ["make_scalar_transition", "static_signature", "audit_compatible_lanes"],
        "jax_orchidee/driver/orchestration.py": ["_paper_later_day_block_transition_factory", "_paper_compiled_sechiba_scan", "_paper_1961_later_day_transition_inputs"],
    }
    source_checks = []
    for path, names in functions.items():
        snapshot = ast.parse(git("show", f"{ANALYSIS_BASE}:{path}"))
        pinned = ast.parse(git("show", f"{PIN}:{path}"))
        for name in names:
            a, b = [next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
                    for tree in (snapshot, pinned)]
            equal = ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
            assert equal
            source_checks.append({"path": path, "symbol": name, "analysis_base_lines": [a.lineno, a.end_lineno],
                                  "pin_lines": [b.lineno, b.end_lineno], "ast_equal": equal})
    manifest = read_json(SOURCE / "model-source-manifest.json")
    cache_inventory = [entry for entry in manifest["inventory"] if "scalar-worker-cache/" in entry["relative_path"]]
    assert len(cache_inventory) == 8 and all(not e["metadata_collected"] for e in cache_inventory)
    with tarfile.open(SOURCE / "model-evidence.tar.gz") as archive:
        archive_names = archive.getnames()
    archive_hlo_cache_names = [s for s in archive_names if "hlo" in s.lower() or "cache" in s.lower()]
    assert not archive_hlo_cache_names
    gates = {g["name"]: small_gate(g) for g in report["gates"]}
    cpu_gate = gates["B64_pool_cross_mode_server_scalar"]
    reset_gate = gates["B64_pool_frozen_reset_repeat"]
    for g in (cpu_gate, reset_gate):
        assert g["passed"] and g["compared_leaves"] == 760 and g["max_abs"] == 0.0
        assert g["atol"] == 1e-8 and g["rtol"] == 1e-10
    gpu_gates = [g for g in gates.values() if g["gate_role"] == "GPU_cross_backend_parity"]
    assert len(gpu_gates) == 64 and sum(g["passed"] for g in gpu_gates) == 61
    assert model["scientific_acceptance"] is False
    result = {
        "schema": "cpu48-cache-key-saved-metadata-audit-v1", "job_id": "15897520",
        "scope": "preparation_only_local_saved_JSON_and_source_no_new_model_execution",
        "workspace": {"top_level": top, "branch": branch, "head": git("rev-parse", "HEAD"),
                      "analysis_base": ANALYSIS_BASE,
                      "module_spec_origin_without_import": importlib.util.find_spec("jax_orchidee").origin},
        "source_comparison_scope": "frozen preparation-start snapshot versus historical execution pin; working-source changes are outside this audit",
        "execution_pin": PIN, "historical_physics_tree": "75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba",
        "graph_evidence": {"tier": "Tier2 Verify", "project": "E-ORCHIDEE-MAN-JAX",
                           "generation": "2026-10-16T04:15:46Z", "status": "ready",
                           "coverage": "runtime/worktrees excluded/freshness not_tracked; direct bounded source fallback",
                           "inherited_parent_search": "server symbols zero results; not absence evidence; no reindex"},
        "workers": workers, "shared_cache_policy": policy[0],
        "common_recorded_environment": {field: envs[0][field] for field in env_fields},
        "all_64_compatibility": {k: report["compatibility_audit"][k] for k in
                                 ("passed", "dynamic_leaf_count", "static_digest", "inner_npts", "block_size")},
        "source_ast_pin_checks": source_checks,
        "saved_artifact_gap": {"archive_entries": len(archive_names), "archive_HLO_or_cache_payload_names": archive_hlo_cache_names,
                               "remote_cache_inventory_only": cache_inventory,
                               "HLO_text_saved_in_collected_manifest": False,
                               "cache_binary_opened_or_decoded": False,
                               "remote_existing_HLO_text_presence": "unknown; no remote connection",
                               "note": "manifest inventories run root files; compiler dumps outside that scope are unknown"},
        "causality": {
            "confirmed": [
                "pool_worker independently builds/lower-compiles one closure from assigned[0], indices 0/1/2/3",
                "make_scalar_transition passes lane context, initial_state, tables and dispatch into the factory",
                "factory closes context, config_path, initial.spec, mineral bounds, season provenance and dispatch; nine argument groups remain dynamic",
                "screen_inputs/read_prepared audit all 64 closures and both argument blocks before worker retention",
                "all saved scientific compatibility and full input metadata agree except three process object IDs",
                "the recorded StableHLO text hashes and real persistent cache keys differ across four workers",
                "each worker reports its own key MISS and write; no cross-worker disk hit is evidenced",
            ],
            "hypotheses_not_established": [
                "Point-specific host/template context excluded by scientific static_signature may affect pre-optimization IR without changing outputs",
                "Trace/lowering ordering, symbol naming or other unsaved IR metadata may differ across spawn processes",
                "Additional unsaved compiler/cache-key inputs may contribute even when recorded environment agrees",
            ],
            "not_supported": [
                "Different HLO SHA means different process equations, scientific static parameters or numerical behavior",
                "Different stage_id/all_args_info_id values directly caused different persistent keys",
                "Using canonical lane[0] necessarily makes HLO/cache keys equal or saves compilation time",
            ],
            "exact_IR_difference_paths": "unavailable_without_existing_text_or_reviewable_compiler_metadata",
        },
        "minimal_patch_proposal_not_implemented": {
            "path": "scripts/dev/benchmark_global_server_cpu.py:pool_worker",
            "steps": [
                "Keep full read_prepared plus screen_inputs on both blocks; reject unequal scientific static signatures/schema/day schedules",
                "Capture compile_template = lanes[0] before deleting unassigned lanes; record canonical index and point identity",
                "Build independent_scalar_executable(compile_template, ...) in every worker; keep nested-cache clear and standard AOT binding/checks",
                "Retain only each assigned point's original first/second BlockArguments for calls; never broadcast canonical numeric values",
                "After construction release extra host/template references where safe; compiled closure may retain context, so do not claim zero memory overhead",
            ],
            "guaranteed_scope": "eliminates differing template-point selection only",
            "cache_hit_guarantee": False,
        },
        "existing_numerical_support": {"CPU_pool_vs_old_single_template_scalar": cpu_gate, "frozen_reset": reset_gate,
                                       "GPU_passed": 61, "GPU_total": 64, "GPU_finite_tolerance_failures": [g for g in gpu_gates if not g["passed"]],
                                       "scientific_acceptance": False,
                                       "boundary": "same historical 64 points, two seven-day blocks and physics pin; not universal or revised-harness acceptance"},
        "future_authorized_validation_only": [
            "Record actual canonical template identity per spawn, preserved own dynamic inputs and full ordered task coverage",
            "Compare revised full 760-leaf outputs and reset against completed CPU scalar/pool references with unchanged masks/native dtypes/atol1e-8/rtol1e-10",
            "Record separate-process actual key MISS/write then HIT if reuse occurs; same SHA or faster elapsed time alone is insufficient",
            "Record lower/compile/ready wall and resident memory; preserve complete workload throughput as primary outcome",
        ],
        "stop_boundary": [
            "No new remote connection, job, toy or physical lower/compile, GPU work, reference pickle read/download or old bulk hash",
            "No HLO normalization/key rewriting, disabling JAX checks, canonicalizing scientific numeric inputs, or tolerance changes",
            "If template-only change still yields key differences, record unresolved and continue bounded worker/allocation preparation; cache perfection is not a CPU48 prerequisite",
            "If an existing textual HLO dump is later found, request only bounded existing metadata/text comparison through lead; never regenerate it in this stage",
        ],
        "checks_run": ["four report recursive JSON metadata comparisons", "shared cache policy and selected runtime identity equality",
                       "14 selected frozen-snapshot source-function AST comparisons to execution pin", "saved archive member-name inspection only",
                       "source manifest cache filename/size/collection-status inspection", "saved CPU/reset/GPU/scientific status assertions"],
        "new_jobs": 0, "remote_connections": 0, "new_lower_compile_calls": 0,
        "physical_model_imported": False, "scientific_arrays_opened": False,
    }
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "cache-key-audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = "\n".join(f"| cpu{w['cpu']} | {w['template_point_index']} / {w['template_landpoint_id']} | {w['lower_seconds']:.6f} | {w['compile_seconds']:.6f} | `{w['stablehlo_sha256']}` | `{w['persistent_key']}` | MISS + write; 0 HIT |" for w in workers)
    md = f"""# n32 job15897520：B1 StableHLO / cache key 保存证据审计

本阶段仅本地静态准备，审计已保存运行的源码边界固定为准备起点 `{ANALYSIS_BASE}`，不读取并行修改中的working source作AST相同声明。四个 worker **均为不同真实 key 的 MISS + write**，并非共享 namespace 下同 key 未命中。四份动态签名、路径、保留输入索引和 debug_info 一致；不能从 SHA 不同推断科学算法不同。统一模板是最小、已有数值证据支持的候选，但**只保证消除模板点选择差异，不保证跨 spawn HLO/key 相同或 cache HIT**。缓存完全闭合不是 CPU48 资源准备的前置。

证据为 `cpu-scalar-pool-n32-20261016/model-15897520/pool4/report.json`、四份 worker report、`model-result.json`、`model-source-manifest.json` 与 `model-evidence.tar.gz` 的成员名；没有打开科学数组或 cache 二进制。完整机器可读表见同目录 `cache-key-audit.json`。

| worker | 模板 index / point | lower 秒 | compile 秒 | StableHLO SHA256 | 真实 persistent key | 事件 |
| --- | --- | ---: | ---: | --- | --- | --- |
{rows}

所有 worker 共用 `{policy[0]['root']}`，JAX/JAXLIB 0.4.38、x64、设备及已记录 runtime 身份相同。记录不包含所有可能的 cache-key 输入；未用缺失字段推断环境完全一致。

## 元数据差异边界

每 worker 的 caller/public/internal 输入均 536 叶，compiled kept 输入均 417 叶，public tree/shape/dtype/weak-type admission 与 internal signature 均 PASS。跨 worker 完整 `caller_paths`、三组 signatures、`kept_indices`、`debug_info` 逐字段相同。cpu1–3 对 cpu0 仅 `/stage_id`、`/lowering_or_executable_id`、`/all_args_info_id` 三个进程内对象 ID 不同；这些 ID 是审计器显式记录的 Python 对象标识，**没有证据表明它们进入 persistent key**。报告没有序列化完整 PyTreeDef；其每 worker 与 caller 相等的 admission、全部路径/avals相等支持一致动态结构，不能把未保存的 treedef 对象说成逐字节相同。

保存 `compatibility_audit` 为全64点 PASS，dynamic_leaf_count=536，static digest `{report['compatibility_audit']['static_digest']}`，inner npts=1、block=7天。`read_prepared:64–75` 重算每点 static_signature；`screen_inputs:168–216` 对两块都审查。这意味着当时已审计科学静态签名内无差异路径，**不是完整闭包内所有 Python 对象均相同**。静态值本体未收集，本次不反序列化旧 prepared inputs 来补它们。

## 实际源码构建边界

1. `benchmark_global_server_cpu.py:281–317`：read全部64点、screen后只保留assigned，再将 `retained[assigned[0]][0]` 传给构造器，因此四模板为点0/1/2/3。原 `SingleRunner:229–254` 始终由 `lanes[0]` 构造一次，再传入每点自己的 arguments。
2. `benchmark_global_batch.py:552–562`：清 `_COMPILED_SECHIBA_SCAN_CACHE` 防旧结构缓存绑定别点闭包；`make_scalar_transition` 的函数与该 lane 的九组 arguments 一起传到 `lower_compile:523–549`。后者保存 lower 后 StableHLO 文本 SHA，随后调用 compile，并收集实际 JAX 日志中的 key/MISS/write。该审计中 SHA 与真实 cache key 是两个独立观察量，未反推 key 算法。
3. `global_batch.py:311–319` 将 lane.context、initial_state、tables、dispatch 传到 `orchestration.py:11185–11307` 工厂。工厂捕获 config_path、context、initial.spec、mineral imin/imax、season provenance、daily dispatch。日scan动态接口仍为 values/forcing/day numbers、四STOMATE向量、hydrol arrays、landpoint payload、restart、season、DIFFUCO连续参数这九组。输出/时间递推未按 worker 改写。
4. `static_signature:89–145` 精确审计声明的科学闭包，但有意省略 config/run.def/reference 路径、domain_override、first_step_bundle/restart host容器等，并把已审计的点位数值置于动态参数。工厂依然捕获完整 context。下游 `_paper_1961_later_day_transition_inputs:9905–10046` 在 tracing 路径中从 context 建模板，再以 compiled_landpoint_payload 替换；`_paper_compiled_sechiba_scan:10272–10453` 又捕获 payload/run_scalars/context 并重建动态 payload/kwargs。这是**可能受模板影响的实际边界**，不是已定位到某个错误静态常量。地理与连续参数不得固定或删除。

已证因果链到“不同 lane 建闭包，独立 lower 得到不同记录 SHA，实际不同 key 均 MISS”为止。未证明的是“哪一个闭包常量、未消去的 host准备计算、符号命名或 trace/lowering 顺序具体造成哪处 IR/key 差异”。saved debug_info相同排除了该记录字段的可见差异；它不等于完整 HLO metadata 证明。单凭SHA也不能判断数值流程或过程方程有别。

上述14个指定函数/类的准备起点 `{ANALYSIS_BASE}` snapshot AST 与执行 pin `{PIN}` 均相同，忽略行位置信息；本节源码行号指该固定snapshot。只核对有界相关函数，没有把当前研究HEAD科学树当旧运行物理树，也不宣称当前working tree的14函数相同。整合中的可选task_id→source_id映射等harness改动由另一准备验证负责，本审计不授予其数值通过；统一模板候选仍未实施，直接CPU48准备可继续保留first-assigned模板。旧物理tree仍为 `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`。图 Tier2 Verify：根main索引ready、generation `2026-10-16T04:15:46Z`；本worktree位于excluded `runtime/worktrees`，已对新增global_batch/orchestration路径检查coverage并直接读源码，没有重建索引。

## 保存产物缺口

收集包27个成员中无HLO文本或cache payload。source manifest 的run-root inventory有4个 `-cache` 二进制（约12.38MB各）及4个8字节 `-atime`，全部 `metadata_collected=false`，无StableHLO文本条目。二进制未下载/打开；它是否含可审阅HLO未知，不据其大小推断IR。run-root之外是否有旧compiler dump也未知；本次没有远端连接。于是无法列出精确 IR 常量/metadata 差异路径，缺口保留，无必要为此重新 lower。

## 最小修改建议与验证界限

仅在 `pool_worker` 保留一次 `compile_template = lanes[0]`，位置在全64点两块screen通过后、释放非assigned lanes前；所有worker据此构造B1，并记录模板index/point。host_pairs/pairs仍取每个assigned点的原始九组dynamic args，第二块仍通过 `run_two` 接第一块末态。保留nested-cache clear、标准AOT public/internal与dtype检查，未知静态差异仍拒绝；构造后释放额外host引用但不承诺闭包不持有context或内存零增长。此审计不实施生产patch。

旧SingleRunner的一模板全64运行和新pool对旧scalar的760叶max_abs=0 PASS，为该执行策略提供**这64点、此pin与14天窗口**的支持；reset同样760叶max_abs=0 PASS。它们没有直接验收修改后的spawn/harness。后续只有另行授权的实际运行才能确认：模板身份与自身动态输入、完整唯一任务和两块递推；全部760叶/原masks/native dtype/整数布尔精确/atol1e-8 rtol1e-10与冻结reset；真实同key的先MISS写再HIT、lower/compile/ready时间和驻留内存。仅相同SHA或变快不能替代hit日志。共享磁盘cache也不证明进程间共享executable内存。

GPU仍61/64，3个有限容差FAIL原样保留；`scientific_acceptance=false`。统一模板不授予普遍科学接受、当前HEAD科学树接受或48进程容量/速度外推。

停止边界：本轮不新作业、不远端更新/连接、不GPU、不toy/完整模型lower或compile、不旧参考pickle/下载/bulk hash，不改容差/科学参数/输出，不改key或归一化IR来强行命中。若今后一次有界模板验证仍key分离，记录未解并回到worker吞吐/内存与allocation准备，避免无限缓存支线；若发现既有HLO文本，仅由主代理安排读取已有有界文本，不重生成。

实际运行：ORCJAX `python.exe -B -X utf8 analyze-cache-key.py`，仅stdlib；四worker递归JSON对比、共享policy/runtime身份比较、14项固定snapshot与pin AST比较、旧archive成员名/manifest元数据检查和保存门状态断言全部通过。源码输入改为固定snapshot后仅运行一次静态复现，无模型import、lower/compile、科学数组读取或缓存目录生成。
"""
    (DEST / "cache-key-audit.md").write_text(md, encoding="utf-8")
    print(json.dumps({"status": "PASS", "workers": 4, "unique_HLO_hashes": 4, "unique_keys": 4,
                      "hits": 0, "metadata_non_ID_differences": 0, "pin_AST_checks": len(source_checks),
                      "outputs": [str(DEST / "cache-key-audit.json"), str(DEST / "cache-key-audit.md")]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
