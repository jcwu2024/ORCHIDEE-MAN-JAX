# CPU物理核绑定诊断：唯一cnall作业排队，因果证据尚缺

更新：2026-10-16。**job15895364已唯一提交，但截至2026-10-16T02:14:39Z仍PENDING/Resources；没有新的cnall allocation、cpuset或物理准入结果。** 原失败的allocation/step/task根因仍未建立。原科学、生产绑定和精确package/core硬门不改。

## 本次授权与实际状态

2026-10-16新明确授权的唯一cnall无模型诊断已提交job15895364；截至2026-10-16T02:14:39Z仍PENDING/Resources，固定ibc11b02n24当前CPUAlloc53/56，仅余3个scheduler CPU，4CPU请求未获allocation。新attempt/独立registry先于唯一sbatch落盘，submission_count1/remaining0；不取消、改限制或重提。PrivateData=jobs使占用job ID/end不可见，不能给出释放ETA；scontrol的2027 StartTime不是实际启动。

| 项目 | 精确对象 |
| --- | --- |
| pin/ref | `e5d4d858a7fa760b2739da47489f01222bead021` / `codex/global-cpu-physical-binding-v2` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-cpu-physical-binding-v2`，只读核验clean、三源码与pin逐字节一致 |
| 已执行提交入口 | `bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/PROPOSED_CNALL_DIAGNOSTIC.sh`；只调用一次sbatch，job15895364 |
| 提案SHA256 | `886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d` |
| 请求 | cnall，nodelist ibc11b02n24，1node/1task/4billable CPUs/0GPU/300秒，nonexclusive/no-requeue/no mem |
| 最大用量/未核实情景 | 0.333333 allocated-core-hours；费率0.05/0.07 → CNY0.016667/0.023333 |
| 实际执行 | Submit2026-10-16 09:56:13（集群UTC+8）；Start/End Unknown，未取得allocation，RUN_ROOT不存在 |
| 三变体及admission | current-cores、unbound、unbound-selected均not reached；physical_model_admission全not reached，不能把PENDING的0:0当成功 |

这是2026-10-16新批单次授权；所有旧grant仍关闭。本次remaining=0表示提交次数已用完，不表示作业终态或已产生完整父费用。尚无实际完成allocation可算最终成本，也没有模型、JAX、参考数组加载、worker、编译、RSS/HWM或科学输出。固定节点是复现原OS112故障的明确要求，不能因排队自行改node或发第二job。

## 排队阻断与可见性

同次`scontrol show node`为CPUAlloc53/CPUTot56，4CPU请求无法装入剩余3CPU；实际JobState=PENDING Reason=Resources。普通与`--all`的定向squeue均只见表头，配置明确`PrivateData=jobs`，故其他占用job ID/EndTime对当前账户不可见，不能追认具体任务释放时间。2027的scheduler StartTime只是pending估算字段，不作ETA。见[最终job](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/job-scontrol-final.txt)、[节点](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/target-node-final.txt)、[队列](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/target-queue-all-visible.txt)、[可见性配置](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/occupancy-visibility-config.txt)。保留唯一pending作业及原限制；未创建自动任务或唤醒机制。

## 已证事实、假设与缺口

原paid pilot15869035仍为ibc11b02n24/4CPU、FAILED1:0/4秒、pre-JAX拒绝和0worker。真实task mask[24,25,79,80]映射为(0,24)、(0,25)、(0,23)、(0,24)，只有3物理keys；原job/step cgroup masks未保存，不能断言父allocation仅3核。Slurm抽象CPU_IDs47–50不等同Linux CPU编号。

历史scalar15820467/ibc11b09n32当时OS56、CPU0 singleton SMT，scalar确过单核准入；父48CPU mask0–23/28–51不能升级为本次4worker通过。v5在ibc12b03n02确过48核准入，但科学strict FAIL不变。失败节点当时OS112/24与80同核；scheduler三个节点都报56/TPC1不足以区分当前OS拓扑。双PU排序虽算术拟合47–50到79/24/80/25，但没有原全机hwloc/job masks支持，仍是假设。历史选定收据见[historical-comparison.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/historical-comparison.json)。

免费15878262/cntest/ibtest01/4CPU、COMPLETED0:0/6秒，v1 pin766423b7的job/step cpusets均0–3；cores/none/selector三变体exit0，四标准库子进程分别在已证明交集中单核绑定。OS28节点未复现OS112失败，cntest physical_model_admission明确not attempted。免费36raw保持；v1默认hwloc受cpuset过滤，其L#不能判原抽象ID。v2仅补`lstopo-no-graphics --whole-system --no-io --of console`及stderr/status、修正三核fixture；核心算法不变，15tests既有通过。v2的全机视图尚因pending未取得。

selector只在明确同job allocation恰含预算数物理keys、且current cgroup交集仍含全部核时，每核选一个logical CPU；宽mask、无job证明、缺第四核或不完整拓扑均拒绝，绝不扩大cgroup/越界绑定。未来若证明allocation/step4核但task cores丢核，才有依据提出安全重绑选项；父只有3核时软件不能创造第四核。本轮没有新证据支持none/hint/TPC生产修复，也未修改系统Slurm。

## 下一可审对象与证据

可独立审阅[历史成功节点4worker候选](CPU4_N32_PILOT_REVIEW.md)：只在原提交wrapper增加nodelist=ibc11b09n32，复用bae03d9e及原259936…参考准入，无生产代码diff/新pin；4CPU/4worker/90分钟，最坏6核时、未核实CNY0.30/0.42。历史单核实际准入+当前IDLE快照不是当前4物理核证明，未来pilot仍须原pre-JAX精确核门实证；不以跑完n24或解决所有集群节点为前置，尚未批准/提交模型pilot。

本次紧凑证据在[目录](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/)：[result-summary.json](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/result-summary.json)、[唯一submission attempt](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/submission-attempt.json)、[结果](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/submission-result.json)、[原子registry提交收据](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/registry-submission-receipt.json)、[状态收据](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/registry-state-receipt.json)、[完整sacct](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/sacct-all.psv)、[唯一父行](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/sacct-parent.psv)、[raw-source-manifest.json](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/raw-source-manifest.json)。raw只含本次可取得的29份小收据；没有虚构run JSON或占用作业信息。旧52项registry记录原值保持，不复制整表。

本次只有wrapper placement/dry-run及元数据检查，无生产代码修改，无需重跑15/14/81/18项既有回归或参考预检。最终小文件/原始收据与不可变checkout身份见[integrity-verification.json](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/integrity-verification.json)。v1/v2既有科学边界、CPU4/48吞吐和192GB驻留缺口均未改变。
