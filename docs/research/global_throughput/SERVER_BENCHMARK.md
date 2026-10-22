# 服务器吞吐合同：独立单点CPU worker与GPU B1024

**2026-10-22：本合同对应的CPU48/GPU B1024同量性能基准已完成，阶段结论见[总结](PHASE_SUMMARY.md)。本页保留执行合同与历史来源，不作为待运行任务；当前没有新增作业或诊断授权。**

最新[CPU48启动修复单次执行终态](CPU48_STARTUP_FIXED_EXECUTION.md)：job15941055已COMPLETED0:0，12node真实exact4物理核门、48worker与父+12rank清理终态均完整。相同有序2048任务/28672 lane-days：CPU strict及reset各2048/2048 PASS、每task760叶；GPU实际1952 PASS/96有限超差，来源6/11/37各32次，scientific_acceptance=false。5次warm core/wrapper中位102.696600/118.583894秒，wrapper241.786630 lane-days/s；完整父4609秒×48CPU=61.453333核时，未核实CNY3.072667/4.301733。新额度CLOSED1/0，旧job15916204原样保留；不retry/requeue/延时或扩大资源。

历史资源说明（2026-10-18）：按需读[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)。唯一无模型诊断15895364已COMPLETED0:0/6秒；同job allocation cpuset[18,64,74,81]只有3个sysfs package/core keys，cores/none准入均FAIL、selector blocked。none不能补回第四核；内部Slurm/plugin机制仍未独立证明。

最新[n32模型pilot终态](CPU4_N32_PILOT_REVIEW.md)：新独立授权的n32模型pilot15897520已COMPLETED/0:0，完整父3371秒、4allocated CPUs；真实pre-JAX exact4门PASS，4/4 worker ready。CPU内部strict：1/1 PASS，0 FAIL，leaves=[760]；reset：1/1 PASS，0 FAIL，leaves=[760]。5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s。GPU门和scientific false单列；不把stage strict聚合与CPU strict混同。submission1/remaining0、已关闭，不retry或扩48。

CPU路线仍为成熟B1程序并发调度独立任务，48核独立B1路径已取得本次同量探索测量，CPU48/B64 vmap路线关闭。[v3单次pilot终态](CPU_SCALAR_POOL_PILOT_V3_RESULT.md)：job15869035，pin`bae03d9ef78726f00987737cdc58eac705a922ae`，cnall/4CPU/ibc11b02n24、FAILED1:0/4秒；affinity`[24,25,79,80]`只3个(socket,core)，pre-JAX门阻断、0worker，额度关闭。[遥测修复与免费验证](CPU_SCALAR_POOL_TELEMETRY_FIX.md)、[首次pool4终态](CPU_SCALAR_POOL_PILOT_RESULT.md)、[原方案](CPU_SCALAR_POOL_PLAN.md)与[验证记录](CPU_SCALAR_POOL_VALIDATION.md)保留。

## 不变的科学与任务合同

每个任务独立持有自身状态、forcing和参数，先按原序完成Days2–8，再把该任务第一块末态传入Days9–15；每日48半小时步、日STOMATE更新不变。不得把时间段当独立任务，不得广播另一点状态、漏任务、重复完成同一task_id或用多点vmap替代B1 worker。

原生输出为两块共760叶，保留全部状态、日输出、masks和dtype；整数/布尔精确比较。浮点保持`atol=1e-8, rtol=1e-10`；只允许合同声明的bare-soil roughheight matched-NaN。结构、shape、dtype、非有限、任务隔离和冻结初态reset为硬门。原始误差、strict状态、参考来源及科学false均保留。当前CPU对旧scalar的strict gate不放宽；已存在的GPU有限差异探索策略不等于科学通过。未来如需单列有限超差后的探索计时，须另作明确门策略决定，本次未实现。

x64开启，地理payload/solar等原生FP32仍保留；不能声称全算术FP64。完整Fortran科学与分支覆盖另按[政策](../../source_audits/paper_scientific_acceptance_policy.md)，[精度边界](PRECISION_BOUNDARY.md)与[冻结输入准入](FROZEN_ARGUMENTS_ADMISSION.md)不变。

## CPU执行与资源边界

复用`benchmark_global_server_cpu.py`的`SingleRunner`/`pool_worker`/`PoolRunner`。每个spawn worker只编译B1可执行，持久复用处理分配的点；一个worker内部顺序处理任务。controller按唯一任务索引收齐完整输出，core计时包含派发/完成屏障；wrapper另包含输入传输、完整host输出及IPC。不能用controller CPU time替代worker CPU总和。

真实Slurm allocation、精确CPU预算和sysfs物理核去重先于JAX准入；48预算要求48个不同物理核。每worker固定一核，OMP/MKL/OPENBLAS/NUMEXPR为1，controller也留在同allocation内，若共享worker0核则明确记录。线程数量和affinity只证明边界，不能当有效核利用率或吞吐。

worker数显式受allocation预算和任务数约束；48核模式不会默认开48个进程。启动并发默认1，避免同时冷编译。持久cache只在专用namespace启用，逐worker记录StableHLO、cache事件、lower/compile与ready wall；不能因shape相同宣称cache hit或共享内存可执行。正常退出与失败均回收本pool的子进程。

总RSS采样abort、host MemAvailable入场、启动/命令超时提供受限停止边界；采样阈值不是Slurm/OS内存reservation，不能保证截获瞬时峰值。没有依据为JAX强制任意虚拟地址空间上限，RLIMIT_AS默认不设。

## 已知内存与启动证据

旧scalar job15820467一次B1 lower55.8773秒、compile684.2656秒；64点串行first137.3622秒。postcompile RSS5,180,694,528B、warm5,565,206,528B、Linux HWM21,406,240,768B（19.94GiB）。这些包含进程编译残留、全组输入与输出，既不是单点状态大小，也不是48份实际并发测量。该节点当时OS56、CPU0 singleton SMT；v5另一节点48核准入也已通过，同样用cores。原失败节点OS112且CPU24/80同核；scheduler都报56/TPC1不足以辨别。hwloc PU排序只是假设，v1受限L#不证明映射，详见新诊断报告。

每个spawn仍独立调用lower/compile；本次磁盘cache真实事件见n32终态，不能因共用namespace宣称命中。持久worker可以摊薄启动但不会消除既有编译成本。48倍RSS/HWM仅能作风险算术。首次及v3 pilot均未启动物理worker，192GB支持48worker仍证据不足。物理门以package/core双key去重，未放宽。原job/step cpusets未保存，不能从task三核推断父allocation三核。新selector仅可在明确同job allocation及current step交集中证明恰好预算数物理核后，选择每核一个CPU；证据不足或只有三核须拒绝。该机制在free节点成立，生产采用须另有同目标节点证据。

本次n32实际启动/cache、四worker内存、CPU strict/reset、GPU门及first/warm完整数据以[当前终态](CPU4_N32_PILOT_REVIEW.md)为准。历史前两次零worker不再代表本次运行；192GB支持48worker仍未经实测。

## 工作量与GPU比较

| 项目 | 既有可用证据 | 当前缺口 |
| --- | --- | --- |
| CPU1 FULL64 | job15820467，64真点×14天=896 point-days；core127.074984秒、wrapper121.382450秒；有原GPU有限差异和scientific false | 不是CPU4/48结果，不能乘48当实测 |
| GPU B1024×2 | job15671732，64真点×32重复=2048任务，28672 lane-days；core81.772918770秒，wrapper95.848153921秒（299.139825 lane-days/s） | 是重复容量样本，不代表2048异质点/独立member；历史pin验收不能转授当前研究科学树 |
| CPU48独立B1 | job15941055，12节点各4worker，完成相同2048任务/28672 lane-days；core102.696600秒、wrapper118.583894秒（241.786630 lane-days/s）；CPU strict/reset各2048/2048 PASS | CPU wrapper另含跨节点全量汇集；GPU96有限超差保留；不证明单节点48worker、独立成员或长期运行 |
| 旧GPU B64 | job15579869，64真点/896 point-days；wrapper6.222332641秒 | 可作同量小工作量背景，已被B1024实用选择取代为主问题；不重跑 |
| 本次n32 CPU pool4 | job15897520，COMPLETED，已完成64真点/896 point-days每次；5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s | CPU strict/reset与GPU门分列见当前终态；无48worker或GPU B1024同总量结果 |
| 首次CPU pool4 pilot | job15866488，计划64真点/896 point-days；launcher遥测失败，零物理worker | 无完成工作、数值门或性能数据，不构成B1024同总量比较或48核结果 |
| v3 CPU pool4 pilot | job15869035，计划同为64真点/896 point-days；pre-JAX物理核准入失败，零worker | Slurm4CPU不等于本次4物理核；760 strict/reset、first/warm、cache/驻留全not reached |

正式CPU/GPU吞吐比较允许不同分块，但总任务数、真实点分布、初态、forcing/参数和时间窗口须匹配；重复任务要分别记task_id与source point index，不能当独立member。若使用GPU现有64×32背景，CPU也需相同有序2048任务实测与来源审查；既有pilot接口以64真实点为边界；本次CPU48已完成相同有序2048任务及实际task/source全树审查，GPU保留96有限超差任务，科学接受false；GPU复用既有结果。真正669异质点、不同成员或长期运行须另定义输入并验证。

## 指标与成本

逐次记录完成任务数、完成point-days、总wall、first-call与至少5个同步warm样本的中位/范围，完整输出checksum/门状态、逐worker CPU user/system、affinity、启动负载和cache证据。总RSS采样峰值与各进程Linux HWM分列；各HWM峰值可能不同时，不能求和冒充同时RSS峰值。core与wrapper是独立计时边界，不能相减中位数估算开销。

费用用完整父allocation的实际ElapsedRaw和allocated CPU/GPU计一次，含启动、编译、门、IO与失败；warm单位成本另算`allocated CPUs × warm wall/3600 × CPU rate / completed point-days`。GPU另加辅助CPU，资源请求量不等于实际busy-core数。记录CPU核时/GPU卡时及完成工作，费用情景CPU CNY0.05/0.07每allocated-core-hour、GPU CNY2.20/card-hour，账单均未核实。不得把编译当热速度、不同总量冷/热混比，或按worker数线性外推。

历史v3完整父4CPU×4秒=0.004444444核时，未核实费用CNY0.000222222/0.000311111，只计一次。父TotalCPU0.812秒/wall4秒=0.203 busy-core equivalents、4CPU归一5.075%，仅为pre-JAX失败启动，不是pool利用率。无完成工作、warm单位成本或模型RSS。旧首次pool4父4CPU×1秒费用¥0.00005556/¥0.00007778保留单列；免费15866448/15866807与旧scalar均不重计。原始sacct全部行与唯一父行见各终态报告。

## 历史与来源

[v5分析](CPU48_V5_SAVED_ANALYSIS.md)和[v5原终态](../../../outputs/research/global_throughput/cpu48-b64-execution-v5-20261014/CURRENT_RESULT.md)保留单进程vmap失败，所有旧授权均关闭。已有server-cost-results只包含GPU B16/B64 accepted和CPU1 B16 exploratory，未收录本次n32结果；本次pool4的达成边界、数值门和计时见独立终态报告。

历史对照物理tree为`75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`、science SHA`11b6db89c467c25bee347528838844c5ca7e1c36dd1adb5bbdc082b5513fc2f5`。研究分支另保留NPP/leaf-fraction两项碳修复；新CPU方案必须用精确对照物理pin加明确harness，不能隐式用HEAD科学树借旧参考通过。当前源码与执行pin分开见[方案](CPU_SCALAR_POOL_PLAN.md)。

固定工作树和共享部署规范见[入口](README.md)。没有年度/50年、匹配Fortran、10×或普遍科学接受结论。压缩前合同可从`8fac02c1d5ac67d9a7e829a8d3f47fbf73f29ad6`的本路径恢复；历史命令不构成新授权。
