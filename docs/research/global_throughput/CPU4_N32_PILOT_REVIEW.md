# n32四worker模型pilot终态

更新：2026-10-16。**新独立授权的n32模型pilot15897520已COMPLETED/0:0，完整父3371秒、4allocated CPUs；真实pre-JAX exact4门PASS，4/4 worker ready。CPU内部strict：1/1 PASS，0 FAIL，leaves=[760]；reset：1/1 PASS，0 FAIL，leaves=[760]。5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s。GPU门和scientific false单列；不把stage strict聚合与CPU strict混同。submission1/remaining0、已关闭，不retry或扩48。** 本对象由独立明确授权执行一次，原先“待审/未提交”状态已由本终态替代。n24诊断与本模型grant、输出和费用分开。

## 实际执行与工作边界

| 项目 | 实际值 |
| --- | --- |
| job / node | 15897520 / ibc11b09n32 |
| 终态 / report | COMPLETED / 0:0；completed_exploratory_server_CPU_bounded_forward |
| UTC+8 Submit / Start / End | 2026-10-16T12:40:45 / 2026-10-16T12:40:46 / 2026-10-16T13:36:57 |
| pin/ref | `bae03d9ef78726f00987737cdc58eac705a922ae` / `codex/global-cpu-scalar-pool-v3` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu-scalar-pool-v3`；终态pin不变且clean |
| 授权与实际资源 | cnall、固定ibc11b09n32、1node/1task/4billable CPUs/4独立B1 workers/0GPU；5400秒上限；nonexclusive/no-requeue/no mem |
| 原限制 | 启动并发1、每worker1200秒、命令300秒、RSS abort64GiB、host guard64GiB、RLIMIT_AS unset；未改变 |
| wrapper SHA | `3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc` |
| 完整父费用 | 4×3371/3600=3.745555556 allocated-core-hours；未核实0.05/0.07→CNY0.187277778/0.262188889 |

唯一实际提交入口（不是新执行指令）：`bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh`。独立attempt/registry在唯一sbatch前落盘，submission1/remaining0；终态仅关闭自身record，没有取消、重提、延长或更改live限制。

实际pre-JAX admission证明所选4核`[0,1,2,3]`，controller绑定`[0]`并与worker0共享该核，线程变量均1。每worker保留轮转分配的16个点（现有pickle暂时加载64点后释放其余）；每任务完整Days2–8后把自身末态传入Days9–15，共896 point-days/complete run，48半小时步/天、760 native leaves/masks/dtypes和原物理顺序不变。

## 启动、cache与内存

| worker CPU | ready | startup wall/CPU-s | lower/compile秒 | postcompile RSS GiB | 进程HWM GiB | 记录cache hits |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | True | 761.511/753.920 | 54.861/698.608 | 4.468 | 19.616 | 0 |
| 1 | True | 725.027/722.950 | 29.897/687.168 | 4.453 | 19.615 | 0 |
| 2 | True | 718.557/716.430 | 29.861/680.664 | 4.453 | 19.616 | 0 |
| 3 | True | 706.119/704.090 | 29.684/668.574 | 4.453 | 19.616 | 0 |

pool全部ready为controller recorder elapsed 2919.881855秒；本次四worker均有真实persistent cache MISS、无hit，各有不同StableHLO SHA/key。逐worker StableHLO SHA、真实cache events、pre-import/precompile/postcompile/first/warm内存与affinity见[紧凑结果](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-result.json)。不同进程仍各自lower/compile，只有真实hit事件才成立缓存复用；不能因共用namespace宣称命中。实际采样aggregate RSS峰值33.643GiB，包含controller及当时存活worker；各进程HWM不同时，不能把HWM相加冒充同时RSS。采样阈值不是OS硬RSS限制或Slurm内存reservation；4worker证据不承诺192GB可驻留48worker。

## 数值门与计时

- CPU内部strict（相对原scalar）：1/1 PASS，0 FAIL，leaves=[760]。
- 冻结初态reset repeat：1/1 PASS，0 FAIL，leaves=[760]。
- GPU参考门：61/64 PASS，3 FAIL，leaves=[760]；既有有限差异exploratory政策保持，scientific_acceptance=false。stage的strict_numerical_passed=False是包含GPU门的聚合，不能改称CPU strict结论。
- 第一轮core：35.332383秒。first-wrapper **missing**：当前harness先core后collect，没有独立first-wrapper timer，不能把first core或首个warm wrapper改名填入。
- 5次warm core/wrapper中位35.202924/36.553777秒，wrapper 24.511831 point-days/s。core包含dispatch/barrier和全输出完成同步，排除完整host物化/IPC；wrapper包含新传输、完整计算、host输出物化/IPC。中位数不可相减当纯开销。
- core范围35.013743–35.274336秒，wrapper范围35.735561–36.671327秒；各5个原始wall/CPU样本完整保存在结果JSON。
- warm core/wrapper每次controller+worker CPU-time/wall所算busy-core中位3.737708/3.738971，4allocated CPU归一利用率中位93.442704%/93.474277%。 warm wrapper单位费用情景为CNY0.000002266479/0.000003173071每point-day（费率0.05/0.07未核实）；不另加到完整父费用。
- 第一轮已完成64真点/896point-days；完整raw输出远端保存=True；measurement_status=complete，all_required_stages_complete=True。

全部阶段是否完成由真实stage manifest及上述数值门分列证明；scientific false不升级。

完整父费用含启动、四worker编译、科学门、IO和退出，只计一次，不再加step。n24诊断15895364父6秒/4CPU的0.006666667核时与CNY0.000333333/0.000466667另列，旧scalar费用不重复计。完整父TotalCPU=4435 CPU-s（01:13:55），4435/3371=1.315633 busy cores，4CPU归一32.890834%；这包含串行编译，与上面warm约93.5%分开。逐次warm的worker+controller CPU样本见结果。

## 不变的身份与证据

| 身份 | SHA/tree |
| --- | --- |
| jax_orchidee物理tree（不是commit） | `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba` |
| 原认证science SHA | `11b6db89c467c25bee347528838844c5ca7e1c36dd1adb5bbdc082b5513fc2f5` |
| actual science source SHA | `b33450cae9cd8c9b2d5f7c6075fe270f461887edc09c77417c5e820a5c18fab8` |
| prepared FULL64 | `be83763773c2e515bc15743befa3f26beee885ccbcb14f387e15b13c387a4dc7` |
| GPU参考 | `a3a871e69d8bcb06565f463da43f864938aa5cedeb998cd61c2f1224c14555b6` |
| CPU scalar stage | `1cddeaf80c2fc36f173835a5ff1bd4d8d520b144d4c96289ef6fe86dde898dfa` |
| scalar admission | `259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a` |

原始参考路径沿用[原review](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/pilot-review.json)。不借研究分支碳修复tree，CPU strict/reset、结构/dtype/离散/非有限/隔离门与atol1e-8/rtol1e-10不变。GPU B1024背景28672重复lane-days不是本次896真点point-days的同总量对比；无48worker实测、年度/50年、同机Fortran、10×或训练接受结论。

本轮[新source manifest](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-source-manifest.json)、[完整sacct](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-terminal-sacct.psv)、[唯一父行](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-terminal-parent.psv)、[终态receipt](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-terminal-receipt.json)、[registry收据](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-registry-terminal-receipt.json)、[本地逐文件核验](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-recovery-verification.json)保留。科学数组仍在远端，未为分析下载/反序列化，未重新bulk hash旧参考。诊断和模型两个自身record分别关闭，其余52个无关registry原值保持，不复制整表。

本次production源码diff0，复用既有14startup/18launcher/81interface与参考加载15866448，不重跑full preflight/compile/model。后续paid提交、改资源/限制或扩48均需新的明确授权；本终态不产生余额或自动任务。
