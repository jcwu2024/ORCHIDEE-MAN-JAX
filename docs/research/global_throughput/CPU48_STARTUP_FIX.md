# CPU48启动兼容修复与新候选

本页记录2026-10-17候选准备阶段；后续用户“继续。”与主管精确新授权已进入[单次执行job15941055](CPU48_STARTUP_FIXED_EXECUTION.md)。以下未提交状态只对应准备阶段，冻结proposal字节不改。

更新：2026-10-17。已修复job15916204暴露的Slurm allocation字段兼容问题，完成本地与test01真实非dry-run启动机制检查。**本阶段只准备候选，未授权或执行sbatch；旧job15916204及所有历史grant保持CLOSED、submission1/remaining0。** 本次无模型、JAX import/lower/compile或新性能/数值结果。

## 修复与实际控制流证据

launcher接受`AllocTRES=`，否则采用实际平台返回的`TRES=`；两者存在时独立核对同一cpu48/billing48/node12/无GPU预算，输出来源`AllocTRES+TRES`。重复字段/分量、缺失、非整数、预算错误、GPU TRES及非空Slurm GPU环境均硬拒。`ReqTRES`从不作为分配证据；PENDING、NumNodes12-12范围或空NodeList不构成实际allocation。该规则保留了失败终态的实际资源记录可作为解析fixture的语义，不把终态fixture当作当前运行环境。

Git调用改为`(cd CODE_DIR && git ...)`，原生兼容1.8.3.1，无runtime adapter。HEAD/status查询的非零退出保持fatal；launcher还在dispatch前核对admission路径及SHA、config存在、clean精确pin和全新RUN_ROOT，mkdir原子占用继续阻止并发或隐式恢复。

实际[test机制源码](../../../tests/unit/test_global_cpu48_startup.py)仅在临时launcher副本替换PROJECT/SLURM_BIN。Git操作真实临时提交repo；scontrol返回完整原始或明确派生的fixture；srun只记录argv/exports，不调用Python、time、模型或真实scheduler。冻结的[终态TRES原件](../../../outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204/scontrol-one-line.txt)与[PENDING原件](../../../outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204/initial-scontrol.txt)SHA分别保持`80b9d9f440e27b3b61d26eb953e2f4542a784db1364856ad641a78ca292f1062`、`56339f4ff0460be48b2210beaa31bec2e0a1d62325d5b0d54547b578b68fd0f1`。

| 实际分支 | 结果 |
| --- | --- |
| 原终态TRES、仅AllocTRES、两者一致 | exit0、srun各1次；来源分别TRES/AllocTRES/AllocTRES+TRES；精确12rank参数、临时fixture pin/admission路径SHA和导出环境已核对 |
| 原PENDING/12-12，派生PENDING、错误/重复NumNodes等 | exit2、srun0；没有把请求范围当节点分配 |
| TRES缺失/重复/非整数、CPU/billing/node错误、两者冲突、仅ReqTRES、GPU TRES/Slurm环境 | exit2、srun0 |
| pin/clean/admission SHA或路径、缺失config/admission、RUN_ROOT占用或越界 | 硬拒、srun0 |
| git HEAD/status查询失败、scontrol失败 | 原非零退出传播、srun0 |
| record-only srun退出47 | launcher退出47、srun1，不伪造成功 |

[本地逐case原始记录](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/launcher-local.json)使用Bash5.2.37/git2.47；[test01逐case原始记录](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/launcher-remote.json)实际hostname`ibtest01`、**Bash4.2.46(2)/Git1.8.3.1**。两端同一51case均PASS；每例stdout/stderr/exit/srun次数/argv/exports、fixture及源码SHA、真实runtime版本均保存。远端只在新unique runtime目录执行轻量机制测试，不在login计算，不修改旧执行树；目录见[receipt](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/remote-fixture-receipt.json)。

## 入口屏障、首次连接与清理

`admit_rank`只接受上述三种allocation来源标签，缺失或ReqTRES来源拒绝。全局12个不同hostname的exact4物理核准入和精确scalar admission在Recorder/LocalPool之前；真实物理核和数据准入未在本阶段执行。

LocalPool继承的close在回收前设置closed；若回收异常，原finally重试可能直接返回。新最小override在异常时恢复可重试状态并继续传播错误，不改共享PoolRunner科学执行。入口机制用实际main/Exchange/validate_admissions/LocalPool.close与轻量进程/通道替身，检查准入失败阻断首次连接、正确顺序、close失败写failure、finally再次回收owned children且没有成功terminal。candidate_identity/reference validator/Recorder/worker响应在这部分为替身，不能据此称真实reference、JAX或科学准入通过。详见[源码路径审计](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/startup-path-audit.md)和[入口机制报告](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/entry-mechanism-report.json)。

source_identity使用Git cwd的ls-files及科学字节证书，不含`git -C`；新clone另核对真实科学字节身份。环境wrapper的实际连接边界与验证证据单列在路径审计中，不以record-only srun冒充已经执行wrapper。

## 不可变候选与待审资源

新对象从旧execution pin `2b44546da83ebdda11c2f0071744b22e14d028d3`出发，只叠加本轮最小launcher/protocol/entry和对应机制tests。新pin为`d47ecd91870b1f4d88c70758c8da7e3e341690bb`，ref为`codex/global-cpu48-startup-fix-20261017`；差分清单、独立local clone、精确admission见[execution-code-pin.json](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/execution-code-pin.json)。新admission SHA为`d7a831105bc2c4df6333014cb64535c463626fc50e9b689b8c7d5a0e70429c1a`，proposal SHA为`c008067c04ba6152db4e6050482cc78db5d32854585f9be56c6718a302fab8e3`。远端新执行路径只是提案，尚未部署。

执行科学tree固定`75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`；research保留碳修复tree`62e90547ee8eadab387713397bb111c399c81b6c`，不混入历史性能对象。两边configs tree均`bbfdd1648f1378daec29ddf0dc3e055c057a95d3`。算法、760输出、masks、native dtypes、容差和prepared/GPU/scalar参考不变；旧pin/ref/clone/历史证据和账本不改。

[新proposal](../../../outputs/research/global_throughput/cpu48-startup-fix-20261017/PROPOSED_CPU48_STARTUP_FIXED.sh)明确待主管验收及新的精确付费授权：cnall自动12nodes×1rank/node×4CPU=48allocated/billing CPUs、0GPU、90min、nonexclusive、no-mem、no-requeue；最坏72核时，未核实CNY0.05/0.07对应3.60/5.04元。清除继承SBATCH_*，原生Git无需PATH适配。proposal只执行参数展开dry-run，不执行sbatch。

本次检查证明启动机制和候选身份；真实12node物理准入、通信、worker/JAX启动、cache/RSS/PSS、2048任务各760叶strict/reset/GPU门、first/warm吞吐和单位完成费用均仍未测，scientific_acceptance=false。[旧失败终态](CPU48_EXECUTION_RESULT.md)、[n32已有模型证据](CPU4_N32_PILOT_REVIEW.md)及原GPU结果保留各自边界。
