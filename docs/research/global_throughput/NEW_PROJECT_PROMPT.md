# 新项目开场指令

在现有`E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput`本地项目中使用；无需新clone或切换他人的工作树。

```text
你接替全球物理模型吞吐主管。固定cwd/top-level E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput，branch research/global-throughput。先核对Git与ORCJAX实际jax_orchidee.__file__；不写main或daily树，不切他人分支。先读AGENTS.md及docs/research/global_throughput/{CPU48_PREPARATION,CPU_PHYSICAL_BINDING_DIAGNOSTIC,CPU4_N32_PILOT_REVIEW,README,SERVER_BENCHMARK,SUPERVISOR_HANDOFF}.md；旧PILOT_V3_RESULT/TELEMETRY_FIX/PILOT_RESULT/PLAN/VALIDATION按需查证。

主管主模型GPT-6 Astra，独立执行聊天GPT-6.1 Sol，各自effort沿用用户选择；不以子代理或替代聊天改变关系。主管01a128d2-3ec2-77a1-8d51-1665c220d2ca；独立执行01a128df-4038-72b0-83a7-144dd939cd76。本轮job15941055已终态关闭，交付本地commit/full bundle后停止；不擅自联系、轮询、唤醒或创建自动任务。

最新[CPU48启动修复单次执行终态](CPU48_STARTUP_FIXED_EXECUTION.md)：job15941055已COMPLETED0:0，12node真实exact4物理核门、48worker与父+12rank清理终态均完整。相同有序2048任务/28672 lane-days：CPU strict及reset各2048/2048 PASS、每task760叶；GPU实际1952 PASS/96有限超差，来源6/11/37各32次，scientific_acceptance=false。5次warm core/wrapper中位102.696600/118.583894秒，wrapper241.786630 lane-days/s；完整父4609秒×48CPU=61.453333核时，未核实CNY3.072667/4.301733。新额度CLOSED1/0，旧job15916204原样保留；不retry/requeue/延时或扩大资源。

最新用户方向优先：CPU复用成熟独立单点B1程序，在真实48核allocation边界内并发调度独立任务，测完整任务吞吐和单位成本。停止CPU64点vmap大程序后续准备，不把B64/scalar末位差异归因闭合作为前置。GPU实用配置仍B1024，CPU可不同分块，但同量比较须同总任务/输入分布/时间窗。

已有SingleRunner/PoolRunner及本轮必要harness/轻量协议验证。每worker独立状态、原时间递推、单核线程变量1，任务唯一分配、完整输出汇总；启动编译有界并记录cache真实命中，controller也在预算内。没有48worker可驻留或有效48核吞吐的证据。旧scalar19.94GiB HWM包含编译/整组输出，不能线性承诺48进程。

最新：唯一无模型诊断15895364已COMPLETED0:0/6秒；同job allocation cpuset[18,64,74,81]只有3个sysfs package/core keys，cores/none准入均FAIL、selector blocked。none不能补回第四核；内部Slurm/plugin机制仍未独立证明。 既有免费15878262/v1只证OS28节点机制，不证明OS112修复；v2已有真实whole-system及同job allocation证据，原15tests通过、生产核门/科学不改。

最新[n32模型pilot终态](CPU4_N32_PILOT_REVIEW.md)：新独立授权的n32模型pilot15897520已COMPLETED/0:0，完整父3371秒、4allocated CPUs；真实pre-JAX exact4门PASS，4/4 worker ready。CPU内部strict：1/1 PASS，0 FAIL，leaves=[760]；reset：1/1 PASS，0 FAIL，leaves=[760]。5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s。GPU门和scientific false单列；不把stage strict聚合与CPU strict混同。submission1/remaining0、已关闭，不retry或扩48。 本次唯一已执行命令bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh；SHA3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc。诊断与模型pilot授权分开，不重提已消费的诊断grant。

历史v3 paid pilot为job15869035，pin bae03d9ef78726f00987737cdc58eac705a922ae，ref codex/global-cpu-scalar-pool-v3，目录.../runtime/worktrees/global-throughput-cpu-scalar-pool-v3。实际cnall/ibc11b02n24/4allocated CPUs，FAILED1:0/4秒；remaining0/no retry。nvidia-smi失败warning后到srun/pre-JAX入口，affinity[24,25,79,80]被物理门拒绝，JAX_imported=false/model_execution=false，0worker。RUN_ROOT仅launch-context，所有lower/compile/cache/RSS/HWM、760 strict/reset、first/warm与pool利用率均not reached；无192GB支持/否定48worker的证据。

按同次launch-context的lscpu实际表：CPU24->core24/socket0，25->25/0，79->23/0，80->24/0，仅3个(socket,core)key；24与80同核。hard gate以(package_id,physical_core_id)去重，包含socket。Slurm CPU_IDs47-50不能等同OS logical CPU。node配置CPUTot56/ThreadsPerCore1，而OS表公开112logical CPUs；CR_CORE、task/affinity,task/cgroup原始配置已保存。尚不归因具体flag或竞争，不能承诺4billableCPU=4physical。父TotalCPU0.812s/wall4s=0.203busy core、归一4CPU为5.075%，仅短失败启动不是模型效率。父费用只计一次4×4/3600=0.004444444核时，未核实CNY0.000222222/0.000311111，不重计step/旧scalar/旧pilot。

旧v3相对50864只改launcher和startup测试，jax_orchidee/configs/scripts/dev未变；资源/部署/tee/srun错误仍fatal。admission SHA259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a仅改候选execution_commit/dir。旧免费15866807的14项startup/identity/dry-run、81/18回归与参考加载15866448直接复用，该旧v3在JAX前失败；本次n32模型执行另见当前终态，未重复已有参考预检。中间失败与旧证据均保留。

旧唯一paid pilot已关闭：pin50864f065363f6cd0de685c18d9c257723bf2838、物理tree75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba；job15866488在ibc11b04n04/4CPU FAILED1:0/1秒。可选nvidia-smi失败后未到run_case，RUN_ROOT仅launch-context，零物理worker。逐worker编译/cache/内存、first/warm、strict CPU/reset全not reached，没有48驻留支持证据，也没有证明192GB不足。

免费参考预检job15866448在cntest/ibtest01/1CPU/63秒COMPLETED，GPU/scalar各760叶加载通过、无物理runner。旧付费父4×1秒=0.001111111核时与未核实¥0.00005556/¥0.00007778另列一次；旧额度和v3额度均submission_count1/remaining0，不恢复或自动提交。历史scalar节点OS56、CPU0 singleton SMT；v5另一节点48核准入通过，同用cores且无hint/TPC。失败节点OS112/24与80同核，scheduler都报56/TPC1不能区分；双PU排序只是拟合假设，原job/step masks未知。证据见新诊断报告的historical-comparison.json。

完整物理、48半小时步/天、Days2–8接9–15、760 native outputs/masks/dtypes、atol1e-8/rtol1e-10保持。严格失败、错误、来源与scientific false全部保留，不改科学合同，不省输出提速。本次已沿用原GPU有限超差exploratory政策，CPU内部strict及reset硬门通过并完成计时，scientific_acceptance=false；CPU内部strict有限超差后的放行或其他未来策略变化仍须新决策。JAX x64不是全算术FP64。

v5保存证据已短结论收尾于CPU48_V5_SAVED_ANALYSIS.md：760叶复核只见原3元素/2点CPU内部超差，无额外结构/dtype/离散/非有限问题。job15857765是单CPU JAX进程/device对64点vmap，FAILED1:0/819s，无warm吞吐；原输出/pin/成本CNY0.546/0.7644不变。旧scalar父job15820467的2197s与CNY1.464666667/2.050533333单列一次，61/64GPU门、3点4处失败、reset仅封存证明不升级。

GPU B1024×2 job15671732为64真点×32重复=28672 lane-days，wrapper95.848153921s/299.139825 lane-days/s；是旧pin容量背景，不是2048异质点或独立member验收，CPU64点pilot尚非同量对比。B2048已OOM关闭；新碳核心生命周期job15769234数值失败也关闭，不重跑/追深层归因。历史对照tree75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba与研究分支两项碳修复分开保留，旧科学接受不转授新tree。

全部旧及v3 paid额度关闭，不retry/延长/恢复余额，不重生成scalar、不跑GPU/B2048、不重建环境。本开场不授权后续诊断执行、额外部署或paid提交。服务端只写/WORK/liwei_work/jcwu/；登录节点不计算，复用项目canonical CPU/GPU环境。遵守docs/WORKSPACE_MANAGEMENT.md及main共享docs/deployment-explore1000.md。15895364与n32模型15897520已终态关闭，结果分别见两份当前报告。任何新提交或live限制变更均不由本开场授权，不建自动任务。
```
