# CPU48独立B1：准备合同（单次已终态）

更新：2026-10-16。本页保留已审阅准备合同。后续唯一批准执行job15916204已FAILED2:0/1秒，真实父48CPU/12node正确，因AllocTRES/TRES字段兼容问题在RUN_ROOT/srun/JAX前误拒；0rank/0worker、submission1/remaining0，详见[执行终态](CPU48_EXECUTION_RESULT.md)。准备时没有模型/编译；本次也未到达模型，不retry或恢复旧grant。父主管保留科学/路线决策、研究commit和bundle。

当前推荐 **cnall，12nodes × 1rank/node × 4CPU/rank = 48allocated CPUs，48个持久独立B1 worker**。新入口为 `scripts/dev/benchmark_global_cpu48_independent.py`，新launcher为 `scripts/hpc/slurm_global_cpu48_independent.sh`；不重开旧CPU B64/vmap或DIFFUCO路线。controller及rank0协调均共享各自worker0核，没有第49核，也不请求exclusive。

## 相同任务与全局计时

既有GPU job15671732的B1024×2容量记录见[原终态](../../../outputs/research/global_throughput/gpu-capacity-2048-preparation-20261009/CURRENT_RESULT.md)。原 `benchmark_global_gpu_capacity.capacity_layout` 定义有序任务 `lane_index=i, source_index=i%64, repeat_index=i//64`，总2048、64真实点×32重复；不是2048异质点、669真实网格或独立集合成员。

本对象逐项复用同一有序2048映射。每task独立执行原Days2–8，将自身末态传Days9–15；每日48半小时步、native dtypes/masks、九组dynamic arguments和760完整输出叶保持。任务ID与source_point_id分别记录；不复制另一真实点的科学常量。source64×32是已声明的容量重复，不能换成12份FULL64（768任务）。

全局worker `w=i%48`，rank=`w//4`，local worker=`w%4`；worker接收 `range(w,2048,48)`，32个worker43任务、16个42任务。rank0–7各172任务、rank8–11各168任务。每worker只涉及4个真实source，但host/device条目按42/43 task展开，可能重复buffer；完整42/43任务输出驻留至下次冻结reset。尚未实测此布局RSS/PSS，不能因source少于旧pilot的16便声称省内存。

12rank先以纯stdlib验证实际allocation/affinity/sysfs物理核，rank0收齐12个不同hostname的PASS并验证精确候选/旧scalar admission后，才写全局release；任何rank失败都会阻断其余rank的JAX/worker启动。各rank4worker冷启动并发1，全部48worker ready后再放行测量。每worker仍用自己的首assigned source构造原B1模板，不混入统一模板缓存修正。

rank0的**同一个monotonic时钟**在写全局command前启动，直到收齐所有rank的完成receipt停止；不取max-rank局部wall。core包含全局dispatch/完成屏障及控制成本，保留全任务完整输出，排除全数组gather。wrapper包含重新device_put、完整计算/host materialization、worker IPC、逐rank consolidated pickle、共享文件系统通信、rank0全量读回/hash验证/unpickle及任务顺序核验。科学比较另计，不从不同样本中位数相减开销。

先测首次core并单独保留首次完整输出；再5次warm core；首次wrapper明确计时并全量frozen-reset比较；再5次warm wrapper。每样本28672 lane-days。旧n32 first-wrapper缺测不补造。

| 比较对象 | 完成工作 | wrapper边界与限制 |
| --- | --- | --- |
| GPU已测B1024×2 | 同有序2048任务、28672 lane-days；95.848153921s中位 | host materialization；不含本方案跨节点共享FS通信；科学版本固定于历史pin |
| CPU48本对象 | 准备同有序2048任务、28672 lane-days；唯一提交在启动核验失败，任务未运行 | 另含跨节点serialization/FS全量gather；本次未到达该路径，没有可比较吞吐/费用 |

## 数值准入与数据

首次完整输出对旧64scalar按task的source复用比较，**2048项各760叶strict**；reset对首次同task输出再作2048项各760叶strict。结构、shape、dtype、离散值和非有限均硬门，`atol=1e-8/rtol=1e-10`不变，只有既有bare-soil roughheight sentinel例外。GPU按source逐task比较，原3/64 source有限容差失败仅允许原 `finite_tolerance_failure` 探索策略，任何其他问题fatal；`scientific_acceptance=false`始终保留。旧scalar是CPU-internal comparator，不升级科学接受。

prepared SHA `be83763773c2e515bc15743befa3f26beee885ccbcb14f387e15b13c387a4dc7`；GPU stage SHA `a3a871e69d8bcb06565f463da43f864938aa5cedeb998cd61c2f1224c14555b6`；旧scalar stage SHA `1cddeaf80c2fc36f173835a5ff1bd4d8d520b144d4c96289ef6fe86dde898dfa`。canonical远端路径直接固定于新launcher；不转移/重建Teacher数据，不重生成参考。

本地execution pin只在历史science base `bae03d9ef78726f00987737cdc58eac705a922ae`上overlay新harness/tests。物理 `jax_orchidee` tree必须仍为 `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`，certified science SHA `11b6db89c467c25bee347528838844c5ca7e1c36dd1adb5bbdc082b5513fc2f5`，actual science SHA `b33450cae9cd8c9b2d5f7c6075fe270f461887edc09c77417c5e820a5c18fab8`。研究HEAD的碳修复不进入此历史科学性能对象。完整新pin、overlay清单、精确admission及hash见[execution-code-pin.json](../../../outputs/research/global_throughput/cpu48-preparation-20261016/execution-code-pin.json)。

已冻结本地pin `2b44546da83ebdda11c2f0071744b22e14d028d3`，ref `codex/global-cpu48-independent-20261016`；精确新admission SHA `f729c04c00be5aeb6e0cf49d27b5e571972fb5b45644e1ea6fd2b846bf0762b5`。本地detached checkout已验证clean且实际package路径归属该pin，不导入JAX。

## 资源、停止与费用提案

| 项目 | 唯一执行对象 |
| --- | --- |
| 分区/节点 | cnall；Slurm自动选12节点，不排除全部节点、不自动换节点重试；snapshot不是预约 |
| CPU/GPU/时限 | 总48CPU；0GPU；90min；nonexclusive；no-requeue；无 `--mem`、无RLIMIT_AS |
| 父allocation核验 | 实际NumCPUs/AllocCPUS=48、12nodes；AllocTRES exact cpu=48,billing=48,node=12且无GPU；整节点672CPU等计费扩大直接拒绝 |
| rank核验 | 实际SLURM_NTASKS=12、每node1rank、4CPU；sysfs(package,core)去重恰4；每worker单核，OMP/MKL/OPENBLAS/NUMEXPR=1，原生CPU device非48虚拟device |
| 每node内存 | sampled controller+workers summed RSS超过64GiB即停止；host MemAvailable低于64GiB即停止；共享页重复计数、采样可漏峰，均非OS reservation/硬RSS上限 |
| 启动/命令 | 每node启动并发1；worker1200s；全局startup3600s（触及失败保留partial，不加时）；每global command含wrapper全gather300s；Slurm90min整体上限优先 |
| 失败/清理 | 任一rank admission/数值/资源/timeout失败→原子failure receipt→其他rank停止→回收各自owned children；srun kill-on-bad-exit；不resume、不自动retry |
| 存储 | 固定rank consolidated协议文件；12份首次、12份reset、12份覆盖更新的current完整输出shard；无每task/天/变量文件；worker日志/cache按48个worker有界namespace |
| 计费 | 最坏48×1.5=72allocated-core-hours，未核实CNY0.05/0.07→3.60/5.04元；完整parent allocation只计一次，不加batch/rank/worker step |

父级只读资源分析见[resource-budget.json](../../../outputs/research/global_throughput/cpu48-preparation-20261016/resource-budget.json)和[resource-readonly.txt](../../../outputs/research/global_throughput/cpu48-preparation-20261016/resource-readonly.txt)。CPU节点Slurm RealMemory=1不足以据此申请 `--mem>1`；没有新高内存CPU节点证据。n32某时刻FreeMem不是OS MemAvailable也不是预约。scheduler56CPU/TPC1不保证12node实际sysfs gate全部通过；不承诺排队或准入成功。

1×48：以已测warm RSS范围4.477665–4.507584GiB作214.928–216.364GiB情景，serialcold参考9.733h；2×24：107.464–108.182GiB/node、serialcold参考4.866h。两者都无新驻留实测，且64GiB host guard与冷编译峰值风险更大，故不实现。12×4仅复用既有4worker local结构参考ready2919.88s，**不是12node启动/48worker驻留/吞吐证据**。RSS页可能重复计数，PSS未测；4source/task-expanded新布局内存未测。gnall CPU-only的96billable/48physical可能性、0GPU计费及调度未核实，不列ready路线。

## 缓存结论及验收状态

[cache-key-audit.md](../../../outputs/research/global_throughput/cpu48-preparation-20261016/cache-key-audit.md)固定比较准备起点80802b0与旧pin：4个真实HLO/cache key不同、各MISS写入、0hit；536输入叶/417kept，除三个process object ID外记录签名相同。旧HLO文本未保存，不能定位具体IR差异。首assigned模板不同是已知执行差异；统一lanes[0]模板仅为单独未执行小候选，不保证cache hit，也不是CPU48前置。本对象保持原模板。

已复用[n32终态](CPU4_N32_PILOT_REVIEW.md)、[物理绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)和既有81接口/18launcher/14startup检查，不重复模型或广泛回归。新增检查只限stdlib协议/资源/完整shard读回、AST和真实Bash参数展开dry-run，见[verification.json](../../../outputs/research/global_throughput/cpu48-preparation-20261016/verification.json)。这些检查不证明真实12node通信、JAX数值、cache命中、RSS/PSS或吞吐；最小双worker cache/PSS验证也未执行，不另开支线。

原精确审批命令见[PROPOSED_CPU48_INDEPENDENT.sh](../../../outputs/research/global_throughput/cpu48-preparation-20261016/PROPOSED_CPU48_INDEPENDENT.sh)与[launcher-dry-run.txt](../../../outputs/research/global_throughput/cpu48-preparation-20261016/launcher-dry-run.txt)。该对象随后经主管单次批准部署/提交，已终态失败并关闭，见执行终态；这些材料不授予重提额度。任何新对象仍须覆盖资源、时限、working directory、精确命令和最坏费用。

proposal在提交前清除所有继承 `SBATCH_*`，再用显式CLI固定cnall/12nodes/12tasks/每node1task/每task4CPU/90min/no-requeue/chdir；已对该脚本执行不提交的实际参数展开，包含恶意资源覆盖fixture，见[proposal-dry-run.txt](../../../outputs/research/global_throughput/cpu48-preparation-20261016/proposal-dry-run.txt)。这不改变执行pin；准备时的dry-run未调用sbatch，后续唯一实际提交见[执行终态](CPU48_EXECUTION_RESULT.md)。

## 原终态收集合同与本次完成状态

原合同要求Slurm进入终态后才收完整parent sacct/scontrol、stdout、terminal/failure、12rank report及worker cache/资源元数据、pin/admission。首次/reset/current完整数组分片继续保留原处，使用运行时已记录SHA，不额外下载或批量重hash。失败/timeout同样保留partial，不自动resume/retry。成功必须同时满足parent COMPLETED0:0、12rank清理后terminal、2048个实际task各自CPU/reset完整760叶严格通过及实际GPU task/source结果；不能把历史3失败source写成3/2048，新结果若重现应为96重复task。科学接受仍false。

本次已按唯一执行授权完成终态原始元数据收集和核对；0rank/0worker、RUN_ROOT不存在，未生成科学数组，也未到达上述成功合同。原始证据、计费及未到达项见[执行终态](CPU48_EXECUTION_RESULT.md)。授权额度已关闭，本页不授权后续收集、重试或新工作。
