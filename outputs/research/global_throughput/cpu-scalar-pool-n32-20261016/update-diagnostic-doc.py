"""Replace current diagnostic entry with captured terminal evidence; no model run."""
from pathlib import Path
root = Path(__file__).resolve().parents[4]
target = root / 'docs/research/global_throughput/CPU_PHYSICAL_BINDING_DIAGNOSTIC.md'
target.write_text('''# CPU物理核绑定诊断：n24 allocation本身只有3物理核

更新：2026-10-16。唯一cnall无模型诊断 **job15895364，ibc11b02n24，COMPLETED0:0/6秒**；batch、current-cores、unbound的CLI exit0均不等于模型准入通过，其`physical_model_admission.status`全为`failed`。unbound-selected exit2、selector blocked。证据已回传，原package/core硬门保持；不采用none作为生产修复。

## 本次真正补齐的因果边界

同job allocation cpuset `/sys/fs/cgroup/cpuset/slurm_ibc11b02n24/uid_10341/job_15895364` 的cpuset/effective均为`[18,64,74,81]`。batch、step、cores和none task均继承此mask，故问题已在allocation层存在；task解绑不能制造缺失的第四核。

| Linux logical CPU | sysfs package/core_id | SMT siblings |
| --- | --- | --- |
| 18 | 0/20 | 18,74 |
| 64 | 0/9 | 8,64 |
| 74 | 0/20 | 18,74 |
| 81 | 0/28 | 25,81 |

实际仅`(0,9)/(0,20)/(0,28)`三个物理keys。selector因exact4 allocation证明失败，在改变affinity前正确阻断。证据见[因果分析](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/diagnostic-causal-analysis.json)及[batch原JSON](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/diagnostic-15895364/batch.json)。

本次whole-system hwloc命令status0，完整112PUs。Slurm抽象`CPU_IDs=17,36-37,51`作为该全机视图的PU L#，分别映射P#64、18、74、81，与实际allocation逐项一致。这是本job捕获的精确对应；“Slurm在OS SMT可见时如何解释CPU编号”的内部配置/plugin机制未被独立插桩，仍是解释假设。`lscpu CORE`和hwloc L#可能是归一化编号，sysfs core_id可以稀疏，比较成员/相等关系，不直接互换数字标签。

原失败pilot15869035仍只保存task mask`[24,25,79,80]`及其3个lscpu物理keys，原job/step cpuset缺失；新job不能追认旧job allocation的具体成因，也不能推广为全部cnall节点有问题。n32当前4worker模型pilot单独按实际pre-JAX exact4门验证，见[独立结果入口](CPU4_N32_PILOT_REVIEW.md)。

## 授权、终态与完整费用

| 项目 | 实际值 |
| --- | --- |
| pin/ref | `e5d4d858a7fa760b2739da47489f01222bead021` / `codex/global-cpu-physical-binding-v2` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-cpu-physical-binding-v2` |
| 唯一入口 | `bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/PROPOSED_CNALL_DIAGNOSTIC.sh` |
| 提案SHA256 | `886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d` |
| allocation | cnall / ibc11b02n24 / 1node / 1task / 4billable CPUs / 0GPU；nonexclusive、no-requeue、no mem |
| 时间（UTC+8） | Submit09:56:13，Start11:03:44，End11:03:50；ElapsedRaw6秒，ExitCode0:0 |
| 完整父费用 | 4×6/3600=0.006666667 allocated-core-hours；未核实费率0.05/0.07→CNY0.000333333/0.000466667 |
| 生命周期 | 独立grant已关闭，submission1/remaining0；无retry/cancel/延长/第二job |

父allocation只计一次，不加step或n32模型父费用。该诊断未import JAX、未加载科学数组、未编译物理模型，没有模型吞吐/RSS/科学验收结论。原先排队快照仍保留原路径；pending的0:0不是终态，现由新终态收据替代当前状态。

新原始证据在[本轮目录](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/)：19份raw按[source manifest](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/diagnostic-source-manifest.json)逐个核bytes/SHA，[完整sacct](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/diagnostic-terminal-sacct.psv)、[终态结果](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/diagnostic-result.json)、[原子registry终态收据](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/diagnostic-registry-terminal-receipt.json)单独保存；没有复制整份registry。仅更新自身诊断record，其余53项（含独立n32 grant）在此操作中原值保持。

免费15878262/cntest/ibtest01的机制结果和36raw、v2 whole-system/三核fixture修正与15tests沿用。selector仍须在明确同job allocation及current cgroup交集中证明恰有预算数不同物理核；宽mask、缺核或不完整拓扑均拒绝。不改系统Slurm，不放宽生产核门，不把解决所有节点作为主线前置。本次仅收集已授权诊断和文档更新，无生产源码修改，无需重跑已有15/14/81/18回归或参考加载。
''', encoding='utf-8', newline='\n')
print(target)
