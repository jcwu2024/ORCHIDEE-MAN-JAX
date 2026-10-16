# n32 job15897520：B1 StableHLO / cache key 保存证据审计

本阶段仅本地静态准备，审计已保存运行的源码边界固定为准备起点 `80802b0efd481581c557b5b5d4842df91f47016b`，不读取并行修改中的working source作AST相同声明。四个 worker **均为不同真实 key 的 MISS + write**，并非共享 namespace 下同 key 未命中。四份动态签名、路径、保留输入索引和 debug_info 一致；不能从 SHA 不同推断科学算法不同。统一模板是最小、已有数值证据支持的候选，但**只保证消除模板点选择差异，不保证跨 spawn HLO/key 相同或 cache HIT**。缓存完全闭合不是 CPU48 资源准备的前置。

证据为 `cpu-scalar-pool-n32-20261016/model-15897520/pool4/report.json`、四份 worker report、`model-result.json`、`model-source-manifest.json` 与 `model-evidence.tar.gz` 的成员名；没有打开科学数组或 cache 二进制。完整机器可读表见同目录 `cache-key-audit.json`。

| worker | 模板 index / point | lower 秒 | compile 秒 | StableHLO SHA256 | 真实 persistent key | 事件 |
| --- | --- | ---: | ---: | --- | --- | --- |
| cpu0 | 0 / 001.0-071.0 | 54.860665 | 698.608080 | `1bafa8084ed8098c24c87ea634a862b3080190a8f081d39dfd3402ef2d155747` | `jit_transition-13d9347f52629c4dd37b4be6dc74fb45af36012578d6c825571e20be35dae88e` | MISS + write; 0 HIT |
| cpu1 | 1 / 069.0-119.0 | 29.897185 | 687.167553 | `613647be1b37eb683b33a522409a14fddb6f2c9247b86f1857b96d27508c7016` | `jit_transition-dc8f06ea70576929ac6c8a8df856a2db38e062e9a4b8d269c6a86558045ffe50` | MISS + write; 0 HIT |
| cpu2 | 2 / 319.0-057.0 | 29.860988 | 680.663847 | `01ec262db4fa5afee39f52fb43abf6db9b76cd877b6024fab0d9e2506234d335` | `jit_transition-068b7f8828b6b026c14e872d21e333b6efcbee484a127fb17a5d2b7eb612ab12` | MISS + write; 0 HIT |
| cpu3 | 3 / 331.0-057.0 | 29.684423 | 668.574392 | `dd0502941650d991144dcaeb7dc5d560fa600e14e605f696d20cbbfdb56e8e5c` | `jit_transition-81817716e74cc2dce7da540fdfebc62b8bd499a4358c07ad85304251785883fd` | MISS + write; 0 HIT |

所有 worker 共用 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/server-benchmark/cpu4-15897520/scalar-worker-cache`，JAX/JAXLIB 0.4.38、x64、设备及已记录 runtime 身份相同。记录不包含所有可能的 cache-key 输入；未用缺失字段推断环境完全一致。

## 元数据差异边界

每 worker 的 caller/public/internal 输入均 536 叶，compiled kept 输入均 417 叶，public tree/shape/dtype/weak-type admission 与 internal signature 均 PASS。跨 worker 完整 `caller_paths`、三组 signatures、`kept_indices`、`debug_info` 逐字段相同。cpu1–3 对 cpu0 仅 `/stage_id`、`/lowering_or_executable_id`、`/all_args_info_id` 三个进程内对象 ID 不同；这些 ID 是审计器显式记录的 Python 对象标识，**没有证据表明它们进入 persistent key**。报告没有序列化完整 PyTreeDef；其每 worker 与 caller 相等的 admission、全部路径/avals相等支持一致动态结构，不能把未保存的 treedef 对象说成逐字节相同。

保存 `compatibility_audit` 为全64点 PASS，dynamic_leaf_count=536，static digest `b1b4d5b9819ff8845ecb7b0cc68bf641da1c5740effc1c13185f9bde872fe329`，inner npts=1、block=7天。`read_prepared:64–75` 重算每点 static_signature；`screen_inputs:168–216` 对两块都审查。这意味着当时已审计科学静态签名内无差异路径，**不是完整闭包内所有 Python 对象均相同**。静态值本体未收集，本次不反序列化旧 prepared inputs 来补它们。

## 实际源码构建边界

1. `benchmark_global_server_cpu.py:281–317`：read全部64点、screen后只保留assigned，再将 `retained[assigned[0]][0]` 传给构造器，因此四模板为点0/1/2/3。原 `SingleRunner:229–254` 始终由 `lanes[0]` 构造一次，再传入每点自己的 arguments。
2. `benchmark_global_batch.py:552–562`：清 `_COMPILED_SECHIBA_SCAN_CACHE` 防旧结构缓存绑定别点闭包；`make_scalar_transition` 的函数与该 lane 的九组 arguments 一起传到 `lower_compile:523–549`。后者保存 lower 后 StableHLO 文本 SHA，随后调用 compile，并收集实际 JAX 日志中的 key/MISS/write。该审计中 SHA 与真实 cache key 是两个独立观察量，未反推 key 算法。
3. `global_batch.py:311–319` 将 lane.context、initial_state、tables、dispatch 传到 `orchestration.py:11185–11307` 工厂。工厂捕获 config_path、context、initial.spec、mineral imin/imax、season provenance、daily dispatch。日scan动态接口仍为 values/forcing/day numbers、四STOMATE向量、hydrol arrays、landpoint payload、restart、season、DIFFUCO连续参数这九组。输出/时间递推未按 worker 改写。
4. `static_signature:89–145` 精确审计声明的科学闭包，但有意省略 config/run.def/reference 路径、domain_override、first_step_bundle/restart host容器等，并把已审计的点位数值置于动态参数。工厂依然捕获完整 context。下游 `_paper_1961_later_day_transition_inputs:9905–10046` 在 tracing 路径中从 context 建模板，再以 compiled_landpoint_payload 替换；`_paper_compiled_sechiba_scan:10272–10453` 又捕获 payload/run_scalars/context 并重建动态 payload/kwargs。这是**可能受模板影响的实际边界**，不是已定位到某个错误静态常量。地理与连续参数不得固定或删除。

已证因果链到“不同 lane 建闭包，独立 lower 得到不同记录 SHA，实际不同 key 均 MISS”为止。未证明的是“哪一个闭包常量、未消去的 host准备计算、符号命名或 trace/lowering 顺序具体造成哪处 IR/key 差异”。saved debug_info相同排除了该记录字段的可见差异；它不等于完整 HLO metadata 证明。单凭SHA也不能判断数值流程或过程方程有别。

上述14个指定函数/类的准备起点 `80802b0efd481581c557b5b5d4842df91f47016b` snapshot AST 与执行 pin `bae03d9ef78726f00987737cdc58eac705a922ae` 均相同，忽略行位置信息；本节源码行号指该固定snapshot。只核对有界相关函数，没有把当前研究HEAD科学树当旧运行物理树，也不宣称当前working tree的14函数相同。整合中的可选task_id→source_id映射等harness改动由另一准备验证负责，本审计不授予其数值通过；统一模板候选仍未实施，直接CPU48准备可继续保留first-assigned模板。旧物理tree仍为 `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`。图 Tier2 Verify：根main索引ready、generation `2026-10-16T04:15:46Z`；本worktree位于excluded `runtime/worktrees`，已对新增global_batch/orchestration路径检查coverage并直接读源码，没有重建索引。

## 保存产物缺口

收集包27个成员中无HLO文本或cache payload。source manifest 的run-root inventory有4个 `-cache` 二进制（约12.38MB各）及4个8字节 `-atime`，全部 `metadata_collected=false`，无StableHLO文本条目。二进制未下载/打开；它是否含可审阅HLO未知，不据其大小推断IR。run-root之外是否有旧compiler dump也未知；本次没有远端连接。于是无法列出精确 IR 常量/metadata 差异路径，缺口保留，无必要为此重新 lower。

## 最小修改建议与验证界限

仅在 `pool_worker` 保留一次 `compile_template = lanes[0]`，位置在全64点两块screen通过后、释放非assigned lanes前；所有worker据此构造B1，并记录模板index/point。host_pairs/pairs仍取每个assigned点的原始九组dynamic args，第二块仍通过 `run_two` 接第一块末态。保留nested-cache clear、标准AOT public/internal与dtype检查，未知静态差异仍拒绝；构造后释放额外host引用但不承诺闭包不持有context或内存零增长。此审计不实施生产patch。

旧SingleRunner的一模板全64运行和新pool对旧scalar的760叶max_abs=0 PASS，为该执行策略提供**这64点、此pin与14天窗口**的支持；reset同样760叶max_abs=0 PASS。它们没有直接验收修改后的spawn/harness。后续只有另行授权的实际运行才能确认：模板身份与自身动态输入、完整唯一任务和两块递推；全部760叶/原masks/native dtype/整数布尔精确/atol1e-8 rtol1e-10与冻结reset；真实同key的先MISS写再HIT、lower/compile/ready时间和驻留内存。仅相同SHA或变快不能替代hit日志。共享磁盘cache也不证明进程间共享executable内存。

GPU仍61/64，3个有限容差FAIL原样保留；`scientific_acceptance=false`。统一模板不授予普遍科学接受、当前HEAD科学树接受或48进程容量/速度外推。

停止边界：本轮不新作业、不远端更新/连接、不GPU、不toy/完整模型lower或compile、不旧参考pickle/下载/bulk hash，不改容差/科学参数/输出，不改key或归一化IR来强行命中。若今后一次有界模板验证仍key分离，记录未解并回到worker吞吐/内存与allocation准备，避免无限缓存支线；若发现既有HLO文本，仅由主代理安排读取已有有界文本，不重生成。

实际运行：ORCJAX `python.exe -B -X utf8 analyze-cache-key.py`，仅stdlib；四worker递归JSON对比、共享policy/runtime身份比较、14项固定snapshot与pin AST比较、旧archive成员名/manifest元数据检查和保存门状态断言全部通过。源码输入改为固定snapshot后仅运行一次静态复现，无模型import、lower/compile、科学数组读取或缓存目录生成。
