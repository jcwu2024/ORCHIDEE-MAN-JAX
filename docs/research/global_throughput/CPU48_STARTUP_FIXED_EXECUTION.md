# CPU48启动修复单次执行终态

更新：2026-10-18。job **15941055 COMPLETED 0:0**；相同有序2048任务的完整测量及父+12rank清理已完成。CPU strict/reset通过，GPU有限超差保留，**scientific_acceptance=false**。本轮授权已CLOSED、submission1/remaining0；旧job15916204、旧执行树、旧证据和旧账本不变。

## 授权、部署与唯一提交

用户“继续。”→主管精确验收新候选并批准一次新付费执行→执行owner完成新目录部署、唯一提交、终态收集和本地Git/full bundle交付。[授权账本](../../../outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018/authorization-ledger.json)保存精确资源、命令、SHA及授权链。冻结[proposal](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/PROPOSED_CPU48_STARTUP_FIXED.sh)原字节执行，其历史待审注释被本次明确新授权取代；未编辑该文件。

执行pin `d47ecd91870b1f4d88c70758c8da7e3e341690bb`，ref `codex/global-cpu48-startup-fix-20261017`；独立远端目录 `runtime/worktrees/global-throughput-cpu48-startup-fix-20261017`。执行科学tree `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`，research碳修复tree仍为 `62e90547ee8eadab387713397bb111c399c81b6c`，configs `bbfdd1648f1378daec29ddf0dc3e055c057a95d3`。仅向bare mirror非强制导入新候选ref，新增独立registry key；所有既有ref及登记值保留。原生Git1.8.3.1/Bash4.2.46目标shell绑定检查通过，无adapter；执行结束clone仍detached clean、无alternates。详见[部署receipt](../../../outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018/deployment-receipt.json)。

原始proposal经永久本地attempt标记及远端mkdir锁调用一次，持久回执为15941055。资源与批准一致：cnall自动12nodes×1rank/node×4CPU=48allocated/billing CPUs，0GPU、90min、nonexclusive、no-mem、无RLIMIT_AS、no-requeue。实际节点ibc12b04n[21-32]，TRES `cpu=48,node=12,billing=48`。未retry、resume、requeue、延时或扩大资源；未新增源码、模型预检/预编译/GPU运行，也未重跑已验收机制矩阵。

## 实际物理准入、启动、cache与内存

真实pre-JAX门：12个不同hostname全部PASS，每rank sysfs核验4个不同(package,core) keys。n21–n31 affinity[0,1,2,3]，n32为[0,2,16,17]，其物理keys为(0,0)/(0,2)/(0,18)/(0,19)。启动loadavg前11节点约0，n32约28；MemAvailable177.6–188.0GB，64GiB准入门通过。此快照不证明延迟由争用导致，也不代表整节点独占。

每节点串行启动4worker，实际48/48 ready，12rank全局屏障释放。ready-release服务器mtime为2026-10-17T17:52:44Z，距Slurm父Start约3101秒；这是文件/调度wall clock差，正式样本使用rank0 monotonic。worker启动701.282–807.366秒，实际compile662.400–731.752秒。48个独立scalar lower/compile，各1次；最终48个worker cache_events各1个`PERSISTENT COMPILATION CACHE MISS`、observed_persistent_cache_hits均空，共48 MISS/0 observed hit，未证明跨worker共享收益。

每节点controller+own workers的peak sampled summed RSS为32.792–32.992GiB；共享页重复计数、采样可能漏峰。worker postcompile RSS约4.378–4.403GiB，warm RSS约4.562–4.852GiB；worker HWM约19.531–19.537GiB。HWM不能相加充当同时驻留内存。原64GiB summed-RSS/host-MemAvailable guard保持，非硬内存预留、无OOM保证。原始字段在每rank `report.json` 的`pool_resource_policy.peak_observed_summed_RSS_bytes`，worker字段在`worker_final_metadata`；[分析](../../../outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018/terminal-analysis.json)另有范围汇总。

## 完整输出与实际数值计数

2048个有序任务=64实际来源×32重复，source=i%64、repeat=i//64，共28672 lane-days；每任务两个7日块、每天48半小时步，完整760叶、native dtypes/masks和`atol=1e-8/rtol=1e-10`保持。

| 实际门 | 比较任务 | PASS / FAIL | 真实来源与边界 |
| --- | ---: | ---: | --- |
| CPU scalar strict | 2048×760叶 | 2048 / 0 | 64/64来源全部实际重复任务通过 |
| frozen reset strict | 2048×760叶 | 2048 / 0 | 64/64来源全部实际重复任务通过 |
| GPU exploratory | 2048×760叶 | 1952 / 96 | 来源6、11、37各32任务有限容差超差；61/64来源全部重复通过 |

96项失败来自本次真实比较，未预填历史计数；所有失败仅`tolerance`、有限max_abs/max_bound_ratio，无额外结构/dtype/离散值/非有限失败。既有source-backed bare-soil roughheight NaN mask合同保持。CPU内部strict与reset通过不构成Fortran全分支或普遍科学验收；重复容量任务不是2048异质网格或独立member。scientific_acceptance始终false。

## 首次、warm与同量GPU背景

| 边界 | 首次秒 | 5次warm中位秒 | lane-days/s |
| --- | ---: | ---: | ---: |
| CPU48 core | 102.994904 | 102.696600 | 279.191327 |
| CPU48 frozen-reset wrapper | 119.226021 | 118.583894 | 241.786630 |
| 既有GPU B1024×2 core | 单列既有结果 | 81.772919 | 350.629529 |
| 既有GPU B1024×2 wrapper | 单列既有结果 | 95.848154 | 299.139825 |

13个全局轮次包括first core、首次outputs、5 core、首次reset wrapper、5 wrapper；原始5+5样本、每轮完整task ids及CPU采样均在rank0报告。CPU core为rank0 dispatch到所有rank完成同步；wrapper还含完整主机序列化、shared-FS传输、SHA核验、unpickle和每任务全输出汇集，排除科学比较时间。CPU与GPU wrapper边界有此差异。GPU复用job15671732同量64×32/28672结果，未新增GPU运行。观察GPU/CPU吞吐比core1.255875、wrapper1.237206，不称科学或长期验收。

## 完整父任务记账与单位完成费用

权威all-row sacct父行：ElapsedRaw4609、AllocCPUS48、CPUTimeRAW221232，**61.453333 allocated-core-hours**；按未核实0.05/0.07元核时，完整父费用**CNY3.072667/4.301733**，小于批准最坏72核时/CNY3.60/5.04。只计父行一次，不加.batch/.extern/.0或旧任务。

all-row父TotalCPU为`1-00:07:48`=86868秒，UserCPU23:42:57、SystemCPU24:51.220；完整生命周期约18.8475 busy-core equivalents、39.2656% allocation利用率。`-X`父表TotalCPU显示0，是allocation-only表边界；不当作真实CPU工作为0。step MaxRSS20376456K与worker/节点遥测分别保留，空/0字段不是模型内存0。

warm wrapper单位费用：CPU48小时费率2.40/3.36元，得2.757252e-6/3.860153e-6元/lane-day；既有GPU1×2.20+4辅助CPU小时费率2.40/2.48元，得2.228612e-6/2.302899e-6元/lane-day。CPU48第二费率为3.36元/小时，不能误用GPU2.48。GPU在这些情景下热态更快、单位完成费用更低，完整启动父费用与warm单位费用分开；费率仍未经财务核实。

## 终态证据与交付边界

父terminal及12rank terminal均complete，48份worker最终metadata齐全，清理成功由协议明确认证。其余rank report的历史status仍为starting，实际完成以terminal协议和最终metadata为准。终态收集时scontrol已删除job记录，返回`Invalid job id specified`；原错误/exit、首次metadata collector失败及后续metadata恢复均保留。实际allocation由初始/running scontrol、runtime parent-allocation、admission及终态sacct交叉支持，不伪造终态scontrol成功。

[all-row sacct](../../../outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018/terminal-15941055/sacct-all-rows.psv)、[原始stdout](../../../outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018/terminal-15941055/stdout.txt)、[父terminal](../../../outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018/terminal-15941055/protocol/terminal.json)、[rank0报告](../../../outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018/terminal-15941055/protocol/rank-0/report.json)与所有rank/worker报告已保存。36份科学数组文件约2.782GB仍在服务器原RUN_ROOT；仅收集文件metadata，未下载或bulk rehash数组。

本轮不自动开始下一项实验，未取得真实669异质点/独立成员、年度/50年、同机Fortran加速、10×、训练/AD或普遍科学验收。所有grant关闭；交付本地commit及verified full recovery bundle后停止，不联系/唤醒主管，不建聊天/自动任务，不重试GitHub/proxy/push。
