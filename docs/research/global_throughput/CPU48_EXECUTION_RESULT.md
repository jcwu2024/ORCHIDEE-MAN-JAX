# CPU48独立B1单次执行终态

更新：2026-10-16。**job15916204已FAILED2:0／1秒，停在launcher对Slurm allocation字段的解析，未启动srun/rank/JAX/worker。** 实际父allocation为cnall、12nodes、48allocated/billing CPUs、0GPU，资源数量正确；本次不是48worker容量失败、数值失败或吞吐结果。单次授权submission1/remaining0，已关闭，不retry/resume/requeue/扩大/加时。

[原准备方案](CPU48_PREPARATION.md)、[授权账本](../../../outputs/research/global_throughput/cpu48-execution-20261016/authorization-ledger.json)、[终态机器分析](../../../outputs/research/global_throughput/cpu48-execution-20261016/terminal-analysis.json)和[完整原始记录目录](../../../outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204)保留。用户原话“那边好像准备好了。你看没问题可以让他跑。”经主管对精确对象审阅后批准本次唯一submission；没有恢复任何历史grant。

## 精确对象与实际执行

| 项目 | 记录 |
| --- | --- |
| 批准资源 | cnall12nodes×1rank/node×4CPU，总48；0GPU、nonexclusive、no-requeue、无mem/RLIMIT_AS；90min，最坏72corehours，未核实CNY3.60/5.04 |
| 执行pin/ref | `2b44546da83ebdda11c2f0071744b22e14d028d3`／`codex/global-cpu48-independent-20261016` |
| 执行目录 | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu48-independent-20261016`，独立clone，终态clean |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX` |
| 原proposal SHA | `9efd4ac017a892b8392fb060fe11a8e7b769a83796aa54644c03efae3b993775`，字节未变；清SBATCH_*并显式CLI固定资源 |
| admission SHA | `f729c04c00be5aeb6e0cf49d27b5e571972fb5b45644e1ea6fd2b846bf0762b5`，字节未变 |
| 旧科学身份 | base `bae03d9ef78726f00987737cdc58eac705a922ae`，jax_orchidee tree `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`；当前研究碳修复不进入历史性能对象 |
| 唯一提交 | `bash .../cpu48-preparation-20261016/PROPOSED_CPU48_INDEPENDENT.sh`；远端永久atomic mkdir lock及sbatch/jobID receipt已保存 |
| 实际节点 | `ibc11b08n[12-23]`，BatchHost `ibc11b08n12`，Slurm自动选择，无ReqNodeList/ExcNodeList |
| scheduler本地时间 | Submit2026-10-16T23:25:18，Start23:25:19，End23:25:20（UTC+8）；查询窗口以remote时间为准 |
| 实际终态 | FAILED，ExitCode2:0，ElapsedRaw1，AllocCPUS48，NNodes12，AllocTRES=`billing=48,cpu=48,node=12`；Restarts0 |

远端实际默认Git1.8.3.1，`git -C`会退出129；在付费提交前已发现。执行负责人为保持原pin/proposal不变，采用仅本次进程的runtime兼容处理：在本次runtime输出建立私有 `compat-bin/git`，处理实际前导-C为cd后exec既有`/usr/bin/git`，其余参数和真实输出原样转发，无eval/伪造版本。目标shell上HEAD/status与`(cd CODE && /usr/bin/git ...)`逐项相同，真实版本仍1.8.3.1；原proposal及pinnedlauncher实际参数展开均通过，没有在login节点运行模型或编译。

adapter SHA `f08921665d1feae0800c58c785dee68edfa697a29df759fe6810976cb02bc4f7`，PATH前缀仅 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu48-execution-20261016/compat-bin`。没有修改镜像、canonical venv、全局环境或旧执行树；本次没有重封pin。该兼容处理已通过且不是本次失败原因，见[部署收据](../../../outputs/research/global_throughput/cpu48-execution-20261016/deployment-receipt.json)。首次只读SSH脚本遇到Windows text-stdin CRLF传输错误，原log保留；改bytes stdin后的完整成功记录才作为兼容性证据。

## 失败边界与未到达项

stdout唯一错误为 `requires parent48 CPU/12node exact allocation`。完整真实[scontrol -o](../../../outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204/scontrol-one-line.txt)返回 `TRES=cpu=48,node=12,billing=48`，没有 `AllocTRES=`；同时NumCPUs48、NumNodes12、NumTasks12、CPUs/Task4均正确。[pinned startup](../../../outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204/pinned-startup-parser.txt)只匹配`AllocTRES=*`，令allocated_tres保持空，因而误拒。

这一门位于RUN_ROOT mkdir和srun之前；终态只读检查确认RUN_ROOT不存在，0rank、0worker、无protocol或worker report。sacct全部行只有parent、`.batch`和`.extern`，没有srun step。没有GPU/scalar/n32/model预检或重跑。

| 科学/性能边界 | 本次状态 |
| --- | --- |
| 12node真实exact4物理核与全局admission | not reached；48allocated CPU不证明本次48物理核准入 |
| 48worker ready／cache／RSS/HWM/PSS | not reached；没有48worker容量或cache hit证据 |
| 2048同序任务、两段7days、760完整native叶 | 未执行；任务仍定义source=i%64、repeat=i//64，不得报告完成 |
| CPU strict／frozen-reset逐task760门 | not reached，不能写PASS/0误差 |
| GPU逐task/unique-source实际门 | not reached；旧61/64与3失败source只属历史，不预填新结果 |
| first core／首次wrapper／5+5warm global wall | not reached；没有2048 CPU/GPU吞吐、加速比或单位完成工作费用 |
| 科学接受 | false |

本地28项stdlib协议检查、AST和此前dry-run是准备证据，没有覆盖本次非dry-run startup字段解析分支，不能替代真实启动准入。完整first/reset/current科学数组均未产生；本次未搬运或批量重hash科学数组。远端immutable clone、永久submission lock和必要元数据保留。

## 完整父allocation成本

使用[全部sacct原始行](../../../outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204/sacct-all-rows.psv)中JobIDRaw精确为15916204的父行一次：48×1/3600＝**0.013333333核时**；费率未核实CNY0.05/0.07分别为 **0.000666667／0.000933333元**，GPU0。`.batch`与`.extern`不另加，不重复计旧scalar/n32/GPU或历史失败作业。

该父行TotalCPU0.263秒，user0.041、system0.222；短启动busy-core0.263，除48allocated CPUs为0.5479167%利用率，仅解释1秒失败启动，不能当模型效率。`sacct -X`仅allocation表的TotalCPU为0，不能替代包含step累计信息的全部行精确parent TotalCPU；两份原始输出均保留。父行MaxRSS为空，batch/extern的0不是物理模型零内存证据。

## 下一最小修正（未实施、未授权新作业）

只需后续新审阅对象让launcher优先识别`AllocTRES=`、兼容真实`TRES=`，明确记录字段来源，并继续保持exact CPU48/billing48/node12/无GPU及所有资源/科学硬门。使用本次完整scontrol raw作为fixture，覆盖**实际非dry-run startup分支**、两种字段、缺失/冲突及错误预算；避免只验证提前退出的dry-run。此处仅给建议，没有修改pin/proposal、补提或创建新grant。

[n32已完成模型证据](CPU4_N32_PILOT_REVIEW.md)和[原GPU B1024终态](../../../outputs/research/global_throughput/gpu-capacity-2048-preparation-20261009/CURRENT_RESULT.md)原样复用；本次没有新性能证据可作2048同量比较。后续动作需新的精确审阅与授权，当前执行owner已完成终态收集并停止。
