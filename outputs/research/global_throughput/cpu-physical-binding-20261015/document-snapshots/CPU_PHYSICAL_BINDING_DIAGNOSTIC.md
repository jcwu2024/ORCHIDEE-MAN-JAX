# CPU物理核绑定诊断：免费机制验证与待审同节点复现

更新：2026-10-15。**免费job15878262已验证同job allocation/step cpuset取证、受限四核选择和四个标准库子进程绑定；尚未复现或解决cnall/ibc11b02n24的OS112绑定失败。** 生产launcher、物理核准入、科学代码和数值门未改。下一对象仅是本文列明的待审无模型cnall诊断，未提交任何新paid作业，也未重提模型pilot。

## 已执行结果与证据范围

执行pin `766423b7762ee9ad42ea2bdc9cadb6d805c9ec47`，ref `codex/global-cpu-physical-binding-v1`；候选相对研究base `b35d55f2066520157c8133d28494dfb9df171683`只增加独立诊断模块、launcher和15项轻量测试。服务端不可变checkout：

```text
/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-cpu-physical-binding-v1
```

免费cntest/ibtest01、1node/1task/4allocated CPUs/0GPU，限时300秒，实际完整父作业**COMPLETED0:0/6秒**。同一allocation内依次运行三段短步骤：

| 变体 | srun绑定 | 实际进程affinity | 不同(package,core)数 | 单独退出码 |
| --- | --- | --- | --- | --- |
| current-cores | `--cpu-bind=cores` | 0–3 | 4 | 0 |
| unbound | `--cpu-bind=none` | 0–3 | 4 | 0 |
| unbound-selected | none，再作受限选择 | 0–3 | 4 | 0 |

batch和step_0/1/2的同job路径均为`/sys/fs/cgroup/cpuset/slurm_ibtest01/uid_10341/job_15878262`及其子目录，`cpuset.cpus`与`cpuset.effective_cpus`均0–3，四个物理key为(0,0)至(0,3)。selected变体的四个短命标准库子进程各自重新核实job/current cgroup归属，再分别绑定[0]、[1]、[2]、[3]。本节点OS公开28logical CPUs，不能代替目标OS112节点证据。没有JAX导入、模型、性能计时或驻留测量。

**cntest的`physical_model_admission`明确为not attempted。** 三变体退出0只是诊断完成；未来cnall上的cores/none也是观测命令，CLI退出0或batch COMPLETED不代表`admit("pool",4)`通过。必须分别审查JSON中的`physical_model_admission.status`、实际物理keys和各变体退出码。

## 原失败与历史对照

原paid pilot15869035仍为cnall/ibc11b02n24/4allocated CPUs、FAILED1:0/4秒、pre-JAX失败及0worker，详见[v3终态](CPU_SCALAR_POOL_PILOT_V3_RESULT.md)。Slurm抽象CPU_IDs47–50不能直接当Linux CPU编号；其真实task affinity为[24,25,79,80]，同次lscpu映射依次为(socket0,core24)、(0,25)、(0,23)、(0,24)，只覆盖3核。原job/step cgroup masks未保存，不能从task mask断言父allocation只有3核。

选定历史元数据的对照见[historical-comparison.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/historical-comparison.json)：

- scalar15820467/ibc11b09n32当时OS公开56CPU，CPU0的SMT_siblings为单元素`0`；父48CPU mask为0–23、28–51，实际scalar步骤使用`--cpu-bind=cores`，没有hint/TPC flag。
- v5 job15857765/ibc12b03n02当时确实通过48不同物理核准入，同样使用cores。该选定收据不建立其完整OS logical CPU数，其科学strict FAIL保持。
- 失败节点当时OS为112logical CPUs、24/80同核；当前scheduler三个节点都宣称56CPU/TPC1，单看scheduler count不能辨别这一差异。

双PU按core排序可在算术上解释抽象47–50对应Linux79/24/80/25，但没有原hwloc CPU映射与job/step masks支持，只是待验证假设，不能写成根因。免费v1的默认hwloc视图受job cpuset过滤，只见4个PU，其过滤后L#不能验证此假设。免费节点的成功不验证该假设，也不验证`none`为生产修复。

## 可运行的安全取证与选择方案

诊断默认只读，分别记录Slurm allocation抽象ID、同job allocation cpuset、current step及所有祖先约束、task affinity、`/proc/self/status`、sysfs package/core/SMT siblings、lscpu和可用hwloc表。待审v2在原受限视图之外增加`lstopo-no-graphics --whole-system --no-io --of console`全机只读视图及独立stderr/status，不改变affinity或分配其他CPU。若命令不存在或失败，仍须披露映射证据缺口，不能从受限L#推断。cgroup v1/v2、mount root偏移与转义路径均按实际membership解析。生产`(package_id,physical_core_id)`精确预算硬门保留。

可选selector要求**明确属于当前job的allocation约束恰有预算数4个物理keys**，且allocation与当前cgroup交集中仍含这4核；每核选一个logical CPU。宽泛根mask、缺同job证明、拓扑不完整、只有3核或step缺第四核均拒绝。不扩大cgroup，不改父mask，不在allocation/current cgroup以外设置affinity；四个子进程再次独立验明同一边界。`none`只取消task绑定，绝不授权越过cgroup。

后续若同节点证据证明父job/current step确实含4核、只有task cores绑定丢核，才可提出最小生产选项：取消该task绑定并在已证明的交集内每物理核选一个CPU，随后仍运行原准入。若allocation只有3核，软件不能创造第四核；若step丢核或billing映射未明，继续拒绝并审查Slurm映射/资源请求。本文未采用任何hint/TPC flag，未承诺4billable CPUs必为4physical cores。

## 待审cnall诊断：尚未批准或执行

为复现原OS112故障，提案明确固定`ibc11b02n24`；这是复现要求，可能延长排队。只运行与免费job相同的三段无模型诊断，不重试物理pilot。

| 审批项 | 精确提案 |
| --- | --- |
| 代码pin | v2 `e5d4d858a7fa760b2739da47489f01222bead021` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-cpu-physical-binding-v2` |
| 资源 | cnall；nodelist ibc11b02n24；1node/1task/4billable CPUs/0GPU |
| wall | 300秒；nonexclusive、no-requeue；不请求mem |
| 最坏用量 | 4×300/3600 = 0.333333核时 |
| 未核实费用情景 | CNY0.05/0.07每allocated-core-hour → CNY0.016667/0.023333 |
| 提案SHA256 | `886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d` |
| 状态 | 目标Bash语法与实际`--dry-run`参数展开已检查；paid submissions=0 |

精确未来命令（**未获执行批准**）：

```bash
bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/PROPOSED_CNALL_DIAGNOSTIC.sh
```

原文见[PROPOSED_CNALL_DIAGNOSTIC.sh](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/PROPOSED_CNALL_DIAGNOSTIC.sh)，实际展开见[cnall-target-proposal-dry-run.txt](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/cnall-target-proposal-dry-run.txt)。所有旧paid授权均关闭；本提案没有恢复余额，也不包含48worker/模型执行。

## 验证、身份与交付

本地15项标准库测试通过，覆盖v1/v2解析、mount路径、祖先交集、跨socket key、SMT重复、缺第四step核、宽mask/未证明job拒绝与不完整拓扑。新launcher Bash语法通过，免费目标实际执行三变体；未重复81/18项模型接口回归或科学预检。

免费执行仍固定v1。之后封存的待审v2/ref `codex/global-cpu-physical-binding-v2`仅增加可选全机hwloc元数据，并修正测试fixture：原`0,1,4,5`实际含2个keys，改为`0,1,2,4`使其确含3keys；核心算法不变，15项通过。v2 module/launcher/test与当前源码逐字节一致，v2未在compute node执行。最终测试SHA为`321e8089c5e2f83eeb60dba0d1e04f811836ca008ea591ee83685ad71d0e83c3`，v1测试SHA仍为`bfbf777612943e9e904c54573a63c58ebd7534e4790dcb900006e0104ecca27f`；module两版一致，launcher差异仅为上述可选采集。旧pin/raw证据不改、不重跑免费job。v1旧付费提案另存`PROPOSED_CNALL_DIAGNOSTIC.v1.sh`，不再是当前待审对象。

精简证据均在[本次目录](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/)：

- [result-summary.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/result-summary.json)：实际job/变体/四子进程/身份/限制和待审提案。
- [free-sacct-all.psv](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/free-sacct-all.psv)、[唯一父行](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/free-sacct-parent.psv)、[free-monitor-001.log](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/free-monitor-001.log)：完整终态。最后补采scontrol时job已aged out，空文件/错误/非零状态保留，不伪造终态；inside-job与先前terminal monitor仍在。
- [free-source-manifest.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/free-source-manifest.json)：36份原始文件SHA；[free-v1/batch.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/free-v1/batch.json)及三个变体JSON可直接核阅。
- [免费v1 pin](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/execution-code-pin.json)、[v1部署](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/deployment-receipt.json)与[待审v2 pin](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/execution-code-pin-v2.json)、[v2部署](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/deployment-receipt-v2.json)：不可变checkout与前50/51项registry记录分别保持；没有复制整个registry。
- [local-validation.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/local-validation.json)、[integrity-verification.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/integrity-verification.json)：针对性检查、最终source/target字节与候选checkout校验。

本次免费机制结果不产生CPU4/48模型吞吐、RSS/HWM、cache、760 strict/reset或科学接受结论；192GB是否支持48worker仍未证明。原v3失败与历史费用各保留一次。
