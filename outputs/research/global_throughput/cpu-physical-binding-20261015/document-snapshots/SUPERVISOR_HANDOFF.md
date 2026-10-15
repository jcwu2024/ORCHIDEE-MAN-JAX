# 全球吞吐主管交接

更新：2026-10-15。用户已纠正CPU方案：**复用成熟独立单点程序，把独立任务并发调度到48核，测完成吞吐与单位成本；停止CPU B64 vmap大程序路线。** GPU工程选择仍为B1024。有限末位差异深层归因不是CPU基线前置；科学严格失败、历史费用和输出完整保留。

先读[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)、[当前入口](README.md)、[服务器合同](SERVER_BENCHMARK.md)。本轮只新增免费无模型诊断15878262/cntest/ibtest01/4CPU、COMPLETED0:0/6秒，取证/安全选择/四标准库子进程通过；OS28不能证明原OS112故障修复，cntest物理模型准入未尝试。cnall待审提案尚未提交。[v3 pilot终态](CPU_SCALAR_POOL_PILOT_V3_RESULT.md)仍是15869035/ibc11b02n24/4CPU、FAILED1:0/4秒、pre-JAX硬门阻断及0worker，旧paid remaining=0。[遥测修复/免费验证](CPU_SCALAR_POOL_TELEMETRY_FIX.md)、旧[首次pool4终态](CPU_SCALAR_POOL_PILOT_RESULT.md)、[方案](CPU_SCALAR_POOL_PLAN.md)、[接口验证](CPU_SCALAR_POOL_VALIDATION.md)和[v5保存分析](CPU48_V5_SAVED_ANALYSIS.md)保留。

## 角色与工作树

当前主管聊天`01a128d2-3ec2-77a1-8d51-1665c220d2ca`，独立Sol执行聊天`01a128df-4038-72b0-83a7-144dd939cd76`。主管主模型GPT-6 Astra、执行主模型GPT-6.1 Sol，各自effort沿用用户选择；内部子代理不替代这两个独立聊天。本轮执行交付commit/push后停止，不发消息、轮询或自动唤醒主管，不创建替代聊天/自动任务。

固定本地cwd/top-level `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput`、branch `research/global-throughput`；actual `jax_orchidee.__file__`必须在同工作树。不得写main、daily或切另一树分支。规则见[工作树管理](../../WORKSPACE_MANAGEMENT.md)、[共享部署入口](../../../../../../docs/deployment-explore1000.md)。旧主管/执行聊天只作历史保留。

## 当前交付与下一决策

免费执行pin`766423b7762ee9ad42ea2bdc9cadb6d805c9ec47`保留原36份raw。job_15878262和step_batch/0/1/2的cpusets均0–3；cores/none/selector三变体exit0，四子进程各自证明job/current cgroup后单核绑定。默认hwloc受cpuset过滤，其L#不能判断原47–50抽象ID；待审v2 `e5d4d858a7fa760b2739da47489f01222bead021`（ref codex/global-cpu-physical-binding-v2，目录.../runtime/worktrees/global-cpu-physical-binding-v2）仅补可选whole-system只读视图及三核fixture修正，15tests通过，核心算法/生产代码/科学不变，v2无compute执行。两候选独立clean；本轮paid0，不重跑免费job。

下一决策是报告内精确cnall提案：固定ibc11b02n24以复现OS112，1node/1task/4billable CPUs/0GPU/300秒，nonexclusive/no-requeue/不设mem；最坏0.333333核时、未核实CNY0.016667/0.023333，可能排队。精确命令为bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/PROPOSED_CNALL_DIAGNOSTIC.sh；SHA886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d，目标dry-run通过但未批准/提交。CLI退出0不代表JSON physical_model_admission.status通过；同job allocation/step/task及物理keys均须审查。若父仅3核，selector必须拒绝，不能软件创造第四核。none/hint/TPC都未成为生产修复，不重提模型pilot。

本次执行pin为`bae03d9ef78726f00987737cdc58eac705a922ae`，ref `codex/global-cpu-scalar-pool-v3`，目录`.../runtime/worktrees/global-throughput-cpu-scalar-pool-v3`，终态仍clean。相对旧50864只改launcher和startup测试；科学/configs/scripts/dev不变。复用免费job15866807的14项startup与身份/dry-run、旧81/18回归和参考加载15866448，不重复科学预检。本次nvidia-smi失败warning后已到真实srun/pre-JAX入口；硬门因affinity`[24,25,79,80]`仅3个socket/core key而阻断。CPU24与80均为socket0/core24，25为core25、79为core23；源码package/core双key含socket，没有放松物理门。

旧paid pin50864、job15866488/ibc11b04n04/4CPU/1秒失败和零worker目录保持原证据。中间v2 pin08c9fd8及免费job15866780保留：三个硬错误确实阻断，但测试误要求Bash5的精确管道退出码；最终v3仅修其可移植断言。辅助脚本一次Slurm路径替换错误也已保留，未进入调度；候选代码未因此改变。

原始日志、sacct完整父行和所有step、目录与缺失制品收据已回传并核SHA，具体路径见终态报告。完整父4×1秒只计一次：0.001111111核时、未核实¥0.00005556/¥0.00007778；免费预检和旧scalar单列。逐worker编译/cache/内存、first/warm、strict CPU/reset均not reached；缺失证据不等于已证明192GB不足。

v3实际完整父4×4秒=0.004444444核时，未核实CNY0.000222222/0.000311111只计一次；attempt、registry新record、原始log/sacct、目录/SHA收据见新终态报告。Slurm56CPU/TPC1与OS112logical CPUs的配置差异已保存，未归因具体flag。所有worker lower/compile/cache/RSS/HWM、760 strict/reset、first/warm与pool真实利用率均not reached；192GB支持48worker证据不足。

历史对照已核：scalar15820467节点当时OS56/CPU0 singleton SMT，v5另一节点通过48不同物理核准入；两者同用cores且无hint/TPC。目标失败节点OS112与24/80同核不同，scheduler三个节点都报56/TPC1不能区分。双PU排序虽能拟合抽象47–50到Linux79/24/80/25，但仅假设。原job/step masks未知，不能断言父仅3核；必须依当前待审对象补齐证据。只有真实小pool物理证据后再决定48worker，不线性外推。

比较目标是CPU独立B1任务与GPU B1024在同总任务/输入分布/连续窗口下的完成吞吐及费用；允许不同分块。已有GPU B1024×2来自64真点×32重复、28672 lane-days，wrapper299.139825 lane-days/s，仅容量背景。CPU64点pilot未达同总工作量；真正同量CPU数据、48核结果和异质点/member扩展尚缺。不得把重复样本升级为独立member或把旧性能/科学验收转授新碳核心。

## 科学与证据保留

原完整物理/时间顺序、48半小时步/天、Days2–8后9–15、760 native leaves/masks、`atol=1e-8/rtol=1e-10`与离散精确比较保持。x64并非全算术FP64。当前strict CPU gate不改变；保留错误、来源和scientific false。如需在有限数值FAIL后另报探索计时，只能在结构/dtype/非有限/隔离/reset硬门成立后作独立科学策略决定，本次未实施。

- [v5终态](../../../outputs/research/global_throughput/cpu48-b64-execution-v5-20261014/CURRENT_RESULT.md)：job15857765 FAILED1:0/819s，单CPU进程/device的64点vmap，internal strict在3元素/2点失败；无reset/warm seal/CPU48吞吐。父成本情景CNY0.546/0.7644。
- [v3 scalar来源](../../../outputs/research/global_throughput/cpu48-b64-execution-v3-20261012/CURRENT_RESULT.md)：job15820467，完整父2197s/48CPU只计一次，CNY1.464666667/2.050533333。scalar core/wrapper127.074984/121.382450秒，HWM19.94GiB；61/64 GPU门、3点4处有限失败和reset仅原封存证明保持。
- [GPU B1024](../../../outputs/research/global_throughput/gpu-capacity-2048-preparation-20261009/CURRENT_RESULT.md)：旧pin B1024完整stage严格准入，B2048第二块OOM，原父费用与失败保留，预算关闭。
- [新碳核心生命周期失败](../../../outputs/research/global_throughput/gpu-lifecycle-execution-20261011/CURRENT_RESULT.md)：job15769234首臂rveget容差失败、第二臂未运行，本轮已关闭，原因未归属；不重跑GPU或扩大诊断。
- [两项碳修复](../../../outputs/research/global_throughput/carbon-core-sync-20261011/CURRENT_RESULT.md)：研究分支保留NPP与leaf-fraction修复。历史对照tree `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`另行保留，不回退研究分支，不借旧参考声明新科学版本通过。

所有旧额度及v3单次paid额度均消耗/关闭，不retry、延长、恢复余额、重生成scalar、跑GPU/B2048或重建环境。本轮免费诊断已完成；下一cnall无模型提案须具体审批。只写jcwu远端树，登录节点不计算，canonical环境不重建。

历史专门报告/原始制品仍在原路径；四入口压缩前全文可由Git `8fac02c1d5ac67d9a7e829a8d3f47fbf73f29ad6`恢复。按问题读命名报告，勿把历史“下一步”当当前工作单。新主管可用[开场指令](NEW_PROJECT_PROMPT.md)。
