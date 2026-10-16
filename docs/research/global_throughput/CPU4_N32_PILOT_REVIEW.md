# 历史成功节点上的4worker模型pilot：仅供独立审阅

更新：2026-10-16。**准备完成，未批准、未提交模型pilot。** 本对象可独立审阅；n24的诊断job15895364仍PENDING、没有新因果结论，但不要求先跑完该诊断或解决所有集群节点。

## 最小改变与真实证据边界

复用已部署`bae03d9ef78726f00987737cdc58eac705a922ae` / `codex/global-cpu-scalar-pool-v3`和原launcher/resource/admission；生产源码diff为0，无新execution pin、重绑参考或新环境。[差分](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/pilot-submission-diff.patch)仅为提交wrapper注释与`--nodelist=ibc11b09n32`。

选择n32的依据是历史job15820467在该节点的真实单核准入、当时OS56/CPU0 singleton SMT，及本次2026-10-16T02:04:07Z scheduler IDLE/CPUAlloc0/load0.01快照。该快照不预约节点，56/TPC1不证明当前OS topology，单核历史也不证明未来4物理核或4worker成功。另一历史48核准入节点ibc12b03n02同次已分配56CPU。固定n32为了绕开已观测异常拓扑的n24并复用已证路径，可能排队；不请求exclusive或额外CPU。新allocation必须由原pre-JAX package/core精确4核门实证，失败仍fatal。见[当前可用性](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/historical-candidate-nodes-current.txt)及[原pin/小准入记录核验](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/pilot-asset-verification.json)。

## 精确审阅对象

| 项目 | 待审值 |
| --- | --- |
| execution pin/ref | `bae03d9ef78726f00987737cdc58eac705a922ae` / `codex/global-cpu-scalar-pool-v3` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu-scalar-pool-v3`，已核clean |
| 资源 | cnall、nodelist ibc11b09n32、1node/1task/4billable CPUs/4workers/0GPU |
| wall | 5400秒（90分钟）；nonexclusive/no-requeue/no mem |
| 限制 | 启动并发1、每worker启动1200秒、命令300秒、RSS abort64GiB、host guard64GiB、RLIMIT_AS unset |
| 最大成本 | 4×1.5=6 allocated-core-hours；未核实0.05/0.07费率→CNY0.30/0.42；完整父allocation只计一次 |
| 提案SHA256 | `3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc` |
| 状态 | 目标Bash语法与真实`--dry-run`参数展开通过；submission0 |

精确未来命令（**未授权执行**）：

```bash
bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh
```

[完整wrapper](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh)保留全部原环境/参考/限制；[目标实际展开](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/pilot-target-dry-run.txt)包含原4core launcher路径。SBATCH_*先清除，输出按新job ID独立；controller及每个spawn worker都在本allocation中，worker独立状态、线程变量1。compile/cache/内存收益未经4worker实测，不能保证192GB装48worker。

## 不变的物理与参考身份

| 身份 | SHA/tree |
| --- | --- |
| jax_orchidee物理tree OID | `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`（tree，非新commit） |
| 原认证science SHA | `11b6db89c467c25bee347528838844c5ca7e1c36dd1adb5bbdc082b5513fc2f5` |
| actual science source SHA | `b33450cae9cd8c9b2d5f7c6075fe270f461887edc09c77417c5e820a5c18fab8`，与原准入记录一致，不借当前研究碳修复tree |
| prepared FULL64 | `be83763773c2e515bc15743befa3f26beee885ccbcb14f387e15b13c387a4dc7` |
| GPU参考 | `a3a871e69d8bcb06565f463da43f864938aa5cedeb998cd61c2f1224c14555b6` |
| CPU scalar stage | `1cddeaf80c2fc36f173835a5ff1bd4d8d520b144d4c96289ef6fe86dde898dfa` |
| 原scalar admission | `259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a`，cpu-internal，scientific_acceptance=false |

精确路径和身份见[pilot-review.json](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/pilot-review.json)，沿用原canonical prepared、GPU及15820467/scalar路径；本次只核路径存在和小准入记录SHA，不打开科学数组或重算bulk hashes。既有参考加载15866448、startup15866807及81/18/14项回归复用。

64真点，各自连续Days2–8后把末态传入Days9–15，共896 point-days；每日48半小时步、日STOMATE顺序、两块760 native leaves/masks/dtypes、离散精确、`atol=1e-8/rtol=1e-10`保持。CPU内部strict/reset和结构/dtype/非有限/隔离硬门不放松；原GPU有限超差探索政策和scientific false保持。保留FULL64完整输出、first与5次warm、逐worker编译/cache真实事件/RSS/HWM/CPU与完整父费用；不把旧scalar速度乘4/48或GPU重复样本当独立member验收。

本对象没有模型结果、当前4核证明或吞吐结论；批准此对象需另有明确资源/时间/成本授权，不能使用已消费的诊断grant或任何旧pilot余额。
