# 全球吞吐主管交接

更新：2026-10-16。用户已纠正CPU方案：**复用成熟独立单点程序，把独立任务并发调度到48核，测完成吞吐与单位成本；停止CPU B64 vmap大程序路线。** GPU工程选择仍为B1024。有限末位差异深层归因不是CPU基线前置；科学严格失败、历史费用和输出完整保留。

先读[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)及[4worker审阅对象](CPU4_N32_PILOT_REVIEW.md)：2026-10-16新明确授权的唯一cnall无模型诊断已提交job15895364；截至2026-10-16T02:14:39Z仍PENDING/Resources，固定ibc11b02n24当前CPUAlloc53/56，仅余3个scheduler CPU，4CPU请求未获allocation。新attempt/独立registry先于唯一sbatch落盘，submission_count1/remaining0；不取消、改限制或重提。PrivateData=jobs使占用job ID/end不可见，不能给出释放ETA；scontrol的2027 StartTime不是实际启动。 原v3 pilot15869035/4CPU/4秒pre-JAX失败、0worker及所有旧额度关闭均保留。

## 角色与工作树

当前主管聊天`01a128d2-3ec2-77a1-8d51-1665c220d2ca`，独立Sol执行聊天`01a128df-4038-72b0-83a7-144dd939cd76`。主管主模型GPT-6 Astra、执行主模型GPT-6.1 Sol，各自effort沿用用户选择；内部子代理不替代这两个独立聊天。本轮执行交付commit/push后停止，不发消息、轮询或自动唤醒主管，不创建替代聊天/自动任务。

固定本地cwd/top-level `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput`、branch `research/global-throughput`；actual `jax_orchidee.__file__`必须在同工作树。不得写main、daily或切另一树分支。规则见[工作树管理](../../WORKSPACE_MANAGEMENT.md)、[共享部署入口](../../../../../../docs/deployment-explore1000.md)。旧主管/执行聊天只作历史保留。

## 当前交付与下一决策

免费执行pin766423b7的15878262及36raw保持，cntest只证机制；v2 e5d4d858新增whole-system可选视图、fixture修正，15tests沿用通过，生产科学/核门不改。v2 job15895364已唯一提交、尚无allocation，不能给出新的allocation/step/task根因或none生产修复。

可独立审阅[历史成功节点4worker候选](CPU4_N32_PILOT_REVIEW.md)：只在原提交wrapper增加nodelist=ibc11b09n32，复用bae03d9e及原259936…参考准入，无生产代码diff/新pin；4CPU/4worker/90分钟，最坏6核时、未核实CNY0.30/0.42。历史单核实际准入+当前IDLE快照不是当前4物理核证明，未来pilot仍须原pre-JAX精确核门实证；不以跑完n24或解决所有集群节点为前置，尚未批准/提交模型pilot。 精确提案SHA3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc；目标dry-run通过，submission0。原n24诊断若随后执行，再据真实JSON physical_model_admission.status/keys修正结论；batch/CLI0不等于准入PASS。

旧v3 pilot执行pin为`bae03d9ef78726f00987737cdc58eac705a922ae`，ref `codex/global-cpu-scalar-pool-v3`，目录`.../runtime/worktrees/global-throughput-cpu-scalar-pool-v3`，终态仍clean。相对旧50864只改launcher和startup测试；科学/configs/scripts/dev不变。复用免费job15866807的14项startup与身份/dry-run、旧81/18回归和参考加载15866448，不重复科学预检。本次nvidia-smi失败warning后已到真实srun/pre-JAX入口；硬门因affinity`[24,25,79,80]`仅3个socket/core key而阻断。CPU24与80均为socket0/core24，25为core25、79为core23；源码package/core双key含socket，没有放松物理门。

旧paid pin50864、job15866488/ibc11b04n04/4CPU/1秒失败和零worker目录保持原证据。中间v2 pin08c9fd8及免费job15866780保留：三个硬错误确实阻断，但测试误要求Bash5的精确管道退出码；最终v3仅修其可移植断言。辅助脚本一次Slurm路径替换错误也已保留，未进入调度；候选代码未因此改变。

原始日志、sacct完整父行和所有step、目录与缺失制品收据已回传并核SHA，具体路径见终态报告。完整父4×1秒只计一次：0.001111111核时、未核实¥0.00005556/¥0.00007778；免费预检和旧scalar单列。逐worker编译/cache/内存、first/warm、strict CPU/reset均not reached；缺失证据不等于已证明192GB不足。

v3实际完整父4×4秒=0.004444444核时，未核实CNY0.000222222/0.000311111只计一次；attempt、registry新record、原始log/sacct、目录/SHA收据见新终态报告。Slurm56CPU/TPC1与OS112logical CPUs的配置差异已保存，未归因具体flag。所有worker lower/compile/cache/RSS/HWM、760 strict/reset、first/warm与pool真实利用率均not reached；192GB支持48worker证据不足。

历史对照已核：scalar15820467节点当时OS56/CPU0 singleton SMT，v5另一节点通过48不同物理核准入；两者同用cores且无hint/TPC。目标失败节点OS112与24/80同核不同，scheduler三个节点都报56/TPC1不能区分。双PU排序虽能拟合抽象47–50到Linux79/24/80/25，但仅假设。原job/step masks未知，不能断言父仅3核；新诊断pending仍未补齐这些证据；不将完成所有集群节点作为主线前置。只有真实小pool物理证据后再决定48worker，不线性外推。

比较目标是CPU独立B1任务与GPU B1024在同总任务/输入分布/连续窗口下的完成吞吐及费用；允许不同分块。已有GPU B1024×2来自64真点×32重复、28672 lane-days，wrapper299.139825 lane-days/s，仅容量背景。CPU64点pilot未达同总工作量；真正同量CPU数据、48核结果和异质点/member扩展尚缺。不得把重复样本升级为独立member或把旧性能/科学验收转授新碳核心。

## 科学与证据保留

原完整物理/时间顺序、48半小时步/天、Days2–8后9–15、760 native leaves/masks、`atol=1e-8/rtol=1e-10`与离散精确比较保持。x64并非全算术FP64。当前strict CPU gate不改变；保留错误、来源和scientific false。如需在有限数值FAIL后另报探索计时，只能在结构/dtype/非有限/隔离/reset硬门成立后作独立科学策略决定，本次未实施。

- [v5终态](../../../outputs/research/global_throughput/cpu48-b64-execution-v5-20261014/CURRENT_RESULT.md)：job15857765 FAILED1:0/819s，单CPU进程/device的64点vmap，internal strict在3元素/2点失败；无reset/warm seal/CPU48吞吐。父成本情景CNY0.546/0.7644。
- [v3 scalar来源](../../../outputs/research/global_throughput/cpu48-b64-execution-v3-20261012/CURRENT_RESULT.md)：job15820467，完整父2197s/48CPU只计一次，CNY1.464666667/2.050533333。scalar core/wrapper127.074984/121.382450秒，HWM19.94GiB；61/64 GPU门、3点4处有限失败和reset仅原封存证明保持。
- [GPU B1024](../../../outputs/research/global_throughput/gpu-capacity-2048-preparation-20261009/CURRENT_RESULT.md)：旧pin B1024完整stage严格准入，B2048第二块OOM，原父费用与失败保留，预算关闭。
- [新碳核心生命周期失败](../../../outputs/research/global_throughput/gpu-lifecycle-execution-20261011/CURRENT_RESULT.md)：job15769234首臂rveget容差失败、第二臂未运行，本轮已关闭，原因未归属；不重跑GPU或扩大诊断。
- [两项碳修复](../../../outputs/research/global_throughput/carbon-core-sync-20261011/CURRENT_RESULT.md)：研究分支保留NPP与leaf-fraction修复。历史对照tree `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`另行保留，不回退研究分支，不借旧参考声明新科学版本通过。

所有旧额度及v3单次paid额度均消耗/关闭，不retry、延长、恢复余额、重生成scalar、跑GPU/B2048或重建环境。免费机制诊断已完成；新cnall唯一诊断已提交且pending/remaining0；n32模型pilot仍须独立明确批准。只写jcwu远端树，登录节点不计算，canonical环境不重建。

历史专门报告/原始制品仍在原路径；四入口压缩前全文可由Git `8fac02c1d5ac67d9a7e829a8d3f47fbf73f29ad6`恢复。按问题读命名报告，勿把历史“下一步”当当前工作单。新主管可用[开场指令](NEW_PROJECT_PROMPT.md)。
