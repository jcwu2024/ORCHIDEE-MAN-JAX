# 全球物理模型吞吐研究

最新[CPU48单次执行终态](CPU48_EXECUTION_RESULT.md)：唯一批准job15916204已FAILED2:0/1秒；实际cnall12nodes/48allocated与billingCPU/0GPU正确，但launcher只解析AllocTRES=、真实scontrol返回TRES=，在RUN_ROOT/srun/JAX前误拒，0rank/0worker。submission1/remaining0，已关闭、不retry/resume/requeue。完整父仅0.013333333核时，未核实CNY0.000666667/0.000933333，steps不另加。本次没有760数值门、cache/驻留、first/warm或2048同量性能结果；原pin/proposal不变。下一最小修正仅建议字段兼容及非dry-run startup fixture，未实施、未授权新作业；原[准备合同](CPU48_PREPARATION.md)与n32证据保留。

更新：2026-10-16。**当前CPU目标是在48核allocation内并发调度成熟独立单点程序，测完整任务吞吐和单位成本。停止推进64点vmap大程序路线。** GPU实用配置仍为已测B1024；不要求CPU凑相同batch形状，不把历史B64末位差异归因闭合作为前置。

最新先读[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)：唯一无模型诊断15895364已COMPLETED0:0/6秒；同job allocation cpuset[18,64,74,81]只有3个sysfs package/core keys，cores/none准入均FAIL、selector blocked。none不能补回第四核；内部Slurm/plugin机制仍未独立证明。

最新[n32模型pilot终态](CPU4_N32_PILOT_REVIEW.md)：新独立授权的n32模型pilot15897520已COMPLETED/0:0，完整父3371秒、4allocated CPUs；真实pre-JAX exact4门PASS，4/4 worker ready。CPU内部strict：1/1 PASS，0 FAIL，leaves=[760]；reset：1/1 PASS，0 FAIL，leaves=[760]。5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s。GPU门和scientific false单列；不把stage strict聚合与CPU strict混同。submission1/remaining0、已关闭，不retry或扩48。

[v3单次pilot终态](CPU_SCALAR_POOL_PILOT_V3_RESULT.md)仍是job15869035/ibc11b02n24/4allocated CPUs、FAILED1:0/4秒；affinity`[24,25,79,80]`仅3个不同(socket,core)，物理门在JAX前阻断，0worker。所有编译/cache/内存/760 strict/reset/first/warm指标not reached；该paid授权remaining=0，不重提。[遥测修复与免费验证](CPU_SCALAR_POOL_TELEMETRY_FIX.md)、旧[首次pilot结果](CPU_SCALAR_POOL_PILOT_RESULT.md)、81项接口检查及参考加载15866448均复用。另读[服务器合同](SERVER_BENCHMARK.md)及[主管交接](SUPERVISOR_HANDOFF.md)。

## 当前可复用内容与缺口

- `SingleRunner`已有一次编译B1后串行遍历点的成熟执行路径；`PoolRunner`已有spawn持久worker、独立状态、单核绑定、轮转分配与完整唯一点汇总。本次扩展这条pool路径，按实际allocation限制worker数，分批启动编译，保留完整输出和严格门。
- 旧scalar job15820467的FULL64串行热core/wrapper中位127.074984/121.382450秒，896 point-days。它是一核探索记录，具有原GPU有限容差失败与科学接受false，不能称48核扩展结果。
- 该进程postcompile RSS约5.18GB、warm约5.57GB、HWM约19.94GiB；包含编译和整组输入/输出。持久化复用能摊薄启动，本次四worker各有cache MISS且无hit，不承诺跨worker共享收益。没有证据保证48个进程能装进单个192GB节点。
- 首次job15866488止于launcher遥测；v3 job15869035止于pre-JAX物理核准入。两个RUN_ROOT均只有launch-context，无物理worker。Slurm计4CPU但task affinity仅3物理key，原job/step masks未知，不能把billable CPU数当已验证物理核数。免费诊断只证机制；本次v2诊断已证新job allocation只有3核，n32模型pilot独立执行并在终态报告单列，不实施hint/TPC或模型重试。192GB是否支持48worker仍证据不足。

## 已保存证据

| 证据 | 可用结论与边界 |
| --- | --- |
| [物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md) | 免费15878262验证机制；15895364已COMPLETED0:0/6s，同job allocation仅3核，none/selector不能修复；独立n32模型结果另列。 |
| [n32模型pilot终态](CPU4_N32_PILOT_REVIEW.md) | 新独立授权的n32模型pilot15897520已COMPLETED/0:0，完整父3371秒、4allocated CPUs；真实pre-JAX exact4门PASS，4/4 worker ready。CPU内部strict：1/1 PASS，0 FAIL，leaves=[760]；reset：1/1 PASS，0 FAIL，leaves=[760]。5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s。GPU门和scientific false单列；不把stage strict聚合与CPU strict混同。submission1/remaining0、已关闭，不retry或扩48。 |
| [v3单次pilot终态](CPU_SCALAR_POOL_PILOT_V3_RESULT.md) | job15869035 FAILED1:0/4s，ibc11b02n24/4CPU，资源准入阻断且零worker；完整父0.004444444核时，未核实CNY0.000222222/0.000311111只计一次。 |
| [pool4首次终态](CPU_SCALAR_POOL_PILOT_RESULT.md) | job15866488 FAILED1:0/1s，ibc11b04n04/4CPU；物理worker与所有数值门均not reached。完整父0.001111111核时，未核实费用¥0.00005556/¥0.00007778，旧scalar不重复计费。 |
| [v5保存数组短分析](CPU48_V5_SAVED_ANALYSIS.md) | 760叶全树复核；CPU内部3个有限超差元素/2点，无额外结构、dtype、离散值或非有限问题；strict FAIL与科学false保留。v5是单CPU JAX进程/device的64点vmap，未取得warm吞吐。 |
| [v5终态](../../../outputs/research/global_throughput/cpu48-b64-execution-v5-20261014/CURRENT_RESULT.md) | job15857765 FAILED1:0/819s；48核父10.92核时，费用情景CNY0.546/0.7644，已关闭。旧scalar父2197s的CNY1.464666667/2.050533333另计一次。原输出、pin和失败原因不改。 |
| [GPU B1024终态](../../../outputs/research/global_throughput/gpu-capacity-2048-preparation-20261009/CURRENT_RESULT.md) | job15671732的B1024×2：64真点×32重复、28672 lane-days；wrapper中位95.848153921秒，299.139825 lane-days/s。容量背景，非2048异质点或独立member验收。 |
| [既有CPU1/GPU背景比较](../../../outputs/research/global_throughput/cpu-gpu-b1024-comparison-20261011/CURRENT_RESULT.md) | 不同总工作量的归一化参考；其历史B64下一步已被本方案替代。费率0.05/0.07元allocated-core-hour与GPU2.20元/card-hour均保留为未核实情景，GPU辅助CPU另计。 |
| [碳核心同步](../../../outputs/research/global_throughput/carbon-core-sync-20261011/CURRENT_RESULT.md) | 研究分支保留两项碳修复；历史性能/物理对照pin不随分支HEAD改变，不将旧验收转授新科学版本。 |

严格同量CPU/GPU B1024比较仍缺：CPU相同有序2048任务、输入分布/时间窗的实测及来源/完整输出审查；n32已完成64真点/896 point-days，本次CPU48未启动模型。不同分块合法；现有GPU重复样本不能证明真实669点或集合成员扩展。CPU48扩展、年度/50年、同机Fortran加速、10×、训练/AD及普遍科学验收均未取得。

## 范围与保留合同

本线面向论文669个独立PFT14网格的完整物理正向效率；原时间递推、48半小时步/天、native dtypes、760完整输出与masks、`atol=1e-8/rtol=1e-10`保持。x64不等于全算术FP64。静态Fortran分支ledger与运行科学验收仍分开；不能省过程、改容差或减少科学有效输出来提速。详见[精度边界](PRECISION_BOUNDARY.md)、[执行审计](EXECUTION_AUDIT.md)和[Fortran科学验收政策](../../source_audits/paper_scientific_acceptance_policy.md)。

固定cwd `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput`、branch `research/global-throughput`；开工核对top-level/branch/实际import，不写main或daily树。[工作树管理](../../WORKSPACE_MANAGEMENT.md)和[共享部署入口](../../../../../../docs/deployment-explore1000.md)仍有效。全部旧及v3 paid额度关闭；本轮免费诊断已完成，不自动重复。新cnall诊断及独立n32模型pilot均已终态关闭，各submission1/remaining0；不重提或扩48。交付后不联系、轮询或自动唤醒主管，不建替代聊天或自动任务。

历史原始制品和专门报告原样保留；本页及另外三份入口压缩前全文可从Git `8fac02c1d5ac67d9a7e829a8d3f47fbf73f29ad6` 对应路径恢复。历史工作单不自动恢复授权。
