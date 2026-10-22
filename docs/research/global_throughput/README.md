# 全球物理模型吞吐研究

**2026-10-22阶段收口：先读[阶段总结](PHASE_SUMMARY.md)。本轮GPU B1024与CPU48同量性能基准已完成；已测负载下沿用GPU B1024，CPU48保留为对照。当前没有待执行实验，所有既有额度关闭。以下历史诊断不再是当前工作单。**

最新[CPU48启动修复单次执行终态](CPU48_STARTUP_FIXED_EXECUTION.md)：job15941055已COMPLETED0:0，12node真实exact4物理核门、48worker与父+12rank清理终态均完整。相同有序2048任务/28672 lane-days：CPU strict及reset各2048/2048 PASS、每task760叶；GPU实际1952 PASS/96有限超差，来源6/11/37各32次，scientific_acceptance=false。5次warm core/wrapper中位102.696600/118.583894秒，wrapper241.786630 lane-days/s；完整父4609秒×48CPU=61.453333核时，未核实CNY3.072667/4.301733。新额度CLOSED1/0，旧job15916204原样保留；不retry/requeue/延时或扩大资源。

2026-10-18完成测量：成熟独立单点程序已在48核allocation内完成同量任务吞吐和单位成本测量；CPU64点vmap路线已停止。GPU实用配置仍为已测B1024，不要求CPU凑相同batch形状。2026-10-22主管整理阶段结论，不新增实验。

历史资源问题按需查[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)：唯一无模型诊断15895364已COMPLETED0:0/6秒；同job allocation cpuset[18,64,74,81]只有3个sysfs package/core keys，cores/none准入均FAIL、selector blocked。none不能补回第四核；内部Slurm/plugin机制仍未独立证明，不作为当前结项前置。

最新[n32模型pilot终态](CPU4_N32_PILOT_REVIEW.md)：新独立授权的n32模型pilot15897520已COMPLETED/0:0，完整父3371秒、4allocated CPUs；真实pre-JAX exact4门PASS，4/4 worker ready。CPU内部strict：1/1 PASS，0 FAIL，leaves=[760]；reset：1/1 PASS，0 FAIL，leaves=[760]。5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s。GPU门和scientific false单列；不把stage strict聚合与CPU strict混同。submission1/remaining0、已关闭，不retry或扩48。

[v3单次pilot终态](CPU_SCALAR_POOL_PILOT_V3_RESULT.md)仍是job15869035/ibc11b02n24/4allocated CPUs、FAILED1:0/4秒；affinity`[24,25,79,80]`仅3个不同(socket,core)，物理门在JAX前阻断，0worker。所有编译/cache/内存/760 strict/reset/first/warm指标not reached；该paid授权remaining=0，不重提。[遥测修复与免费验证](CPU_SCALAR_POOL_TELEMETRY_FIX.md)、旧[首次pilot结果](CPU_SCALAR_POOL_PILOT_RESULT.md)、81项接口检查及参考加载15866448均复用。另读[服务器合同](SERVER_BENCHMARK.md)及[主管交接](SUPERVISOR_HANDOFF.md)。

## 可复用执行路径与历史限制

- `SingleRunner`保留一次编译B1后串行遍历点的路径；`PoolRunner`保留spawn持久worker、独立状态、单核绑定、轮转分配与完整结果汇总。CPU48已完成12节点各4worker扩展，按实际allocation限制worker数，分批启动编译，保留完整输出和严格门。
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

CPU48现已取得相同有序2048任务、64真点×32重复、28672 lane-days的探索吞吐及完整输出审查；CPU strict/reset通过，GPU96有限超差保留。既有GPU同量warm wrapper95.848154秒/299.139825 lane-days/s，本次CPU118.583894秒/241.786630 lane-days/s；GPU观察吞吐约1.2372×，CPU wrapper另含跨节点完整序列化与shared-FS汇集，边界有差异。CPU48单位warm wrapper费用情景2.757252e-6/3.860153e-6元/lane-day，高于GPU2.228612e-6/2.302899e-6；完整启动父费用另列。现有重复样本不能证明真实669点或集合成员扩展；年度/50年、同机Fortran加速、10×、训练/AD及普遍科学验收均未取得。

## 范围与保留合同

本线面向论文669个独立PFT14网格的完整物理正向效率；原时间递推、48半小时步/天、native dtypes、760完整输出与masks、`atol=1e-8/rtol=1e-10`保持。x64不等于全算术FP64。静态Fortran分支ledger与运行科学验收仍分开；不能省过程、改容差或减少科学有效输出来提速。详见[精度边界](PRECISION_BOUNDARY.md)、[执行审计](EXECUTION_AUDIT.md)和[Fortran科学验收政策](../../source_audits/paper_scientific_acceptance_policy.md)。

固定cwd `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput`、branch `research/global-throughput`；开工核对top-level/branch/实际import，不写main或daily树。[工作树管理](../../WORKSPACE_MANAGEMENT.md)和[共享部署入口](../../../../../../docs/deployment-explore1000.md)仍有效。全部旧及v3 paid额度关闭；本轮免费诊断已完成，不自动重复。新cnall诊断及独立n32模型pilot均已终态关闭，各submission1/remaining0；不重提或扩48。交付后不联系、轮询或自动唤醒主管，不建替代聊天或自动任务。

历史原始制品和专门报告原样保留；本页及另外三份入口压缩前全文可从Git `8fac02c1d5ac67d9a7e829a8d3f47fbf73f29ad6` 对应路径恢复。历史工作单不自动恢复授权。
