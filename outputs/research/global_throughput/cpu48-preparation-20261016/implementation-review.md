# CPU48 独立 worker 入口：有界只读实现审阅

审阅日期：2026-10-16。范围：`scripts/dev/global_cpu48_protocol.py`、`scripts/dev/benchmark_global_cpu48_independent.py`、`scripts/hpc/slurm_global_cpu48_independent.sh` 与 `benchmark_global_server_cpu.py::pool_worker` 的 task/source 映射扩展；为核对继承边界，定向阅读了既有 PoolRunner.receive/records/close、resource admission/bind、child environment、reference comparator 的相关源码。本审阅没有执行测试、dry-run、模型 import、lower、compile、远端或作业，也未修改生产文件。初次发现后只定向核对以下两项修复，没有重复全范围审阅。**两项P2均已静态关闭；无未关闭的本次发现。** 修复的运行验证交原owner的focused checks，本文不声称它们已经执行或通过。

图证据采用主代理提供的 Tier2 Verify：project `E-ORCHIDEE-MAN-JAX`，ready、12156 nodes/72234 edges、generation `2026-10-16T04:15:46Z`。相关 worktree 源码均因 ancestor `runtime/worktrees` excluded/not_tracked；父搜索与 coverage 分页已完成，故使用 exact-source fallback，没有从图零结果推断代码不存在或重建索引。

## 已修复发现与关闭确认

1. **[P2，静态已关闭] 原子占用 RUN_ROOT，避免并发协议串线。** 初版的存在检查与 `mkdir -p` 有TOCTOU窗口，协议filename/sequence也未绑定fresh run。修复后 [slurm_global_cpu48_independent.sh:74](E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput/scripts/hpc/slurm_global_cpu48_independent.sh:74) 只对parent mkdir-p，目标RUN_ROOT使用原子 `mkdir`，失败即拒绝；随后写job/token/commit的run-owner并将token传给rank。入口 [benchmark_global_cpu48_independent.py:355](E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput/scripts/dev/benchmark_global_cpu48_independent.py:355) 在任何protocol写入前调用 [global_cpu48_protocol.py:54](E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput/scripts/dev/global_cpu48_protocol.py:54) 的claim_rank，验证owner schema、非空token、job和rank范围，并以open('x')独占持久rank claim；重复入口或已运行旧root不能重入。rank0还在第373行核对actual candidate commit与owner。消息本身未重复存token，但fresh目录的独占launcher claim和不可重复rank claim已封闭本次普通并发/旧root误用问题；不把它当针对恶意修改共享文件的认证机制。

2. **[P2，静态已关闭] 先确认回收 owned workers，再发布 terminal complete。** 初版先发布成功而清理仅在finally，清理失败可能遗留错误完成文件。修复后 [benchmark_global_cpu48_independent.py:200](E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput/scripts/dev/benchmark_global_cpu48_independent.py:200) 的close_and_publish_terminal先pool.close，失败先写abort并重抛，只有成功才发布该rank terminal；第423行调用位于main try内，异常继续进入统一failed报告路径。rank0第427行收齐所有已清理rank的terminal后才写全局complete。finally第441行再次close在成功路径因既有PoolRunner.closed标识直接返回，不会再清理一次而产生“先成功后清理失败”的旧顺序。若首次close未能回收而抛错，closed标识也已置位、finally不会重试，但已写failure且不会发布该rank complete；实际无法kill的OS/Slurm清理由运行环境边界承担，不伪称本地已回收。

## 静态核对中未发现的新问题

- launcher固定cnall、12node/12rank/每rank4CPU、90m、no-requeue，无GPU/mem/RLIMIT_AS/exclusive请求。rank admission同时核对父NumCPUs=48、AllocTRES cpu=48/billing=48/node=12且无GPU，localid=0；sysfs `(package,core)` 恰好4个。rank0收齐12个不同hostname的admission并全体验证release后才有JAX导入边界。静态条件不等于实际scheduler已给足48物理核或12个host。
- 2048task映射为source=i%64、repeat=i//64、global worker=i%48、rank=worker//4。worker_tasks按48步长唯一覆盖全域，完成列表检查重复/遗漏。pool_worker保留每task对应source的原始两块arguments；同source重复任务可以共享不可变初始数组，run_two只在本task内把第一块末态带入第二块，没有全局回写另一task初态或把12份FULL64冒充2048任务。无donation或显式输入突变出现在该扩展中。
- first/full-output 与 reset对每个实际task执行完整760叶比较；CPU strict与reset失败为致命，GPU仅明确有限容差失败允许探索计时，结构/dtype/离散/非有限失败仍阻断。失败task数与唯一source数从实际gate计算，sciencefalse固定保留，不预填96个GPU失败task或61/64结论。
- rank0同一monotonic自atomic command dispatch前开始，等全部同步完成receipt；wrapper还含每rank完整host输出/IPC、共享文件pickle写入与hash、rank0校验hash/size、unpickle并逐rank读完原生输出。比较科学gate位于计时之外。完整first/reset分片保留，warm每次完整输出均写读且最终current分片保留；未要求把所有warm重复额外保留一份数组。
- 每rank本地启动并发1、worker1200s、global startup3600s、command300s。LocalPool复用已有限定的接收线程监控，blocking大输出接收与新分片IO期间持续检查RSS、MemAvailable、abort与deadline；64GiB采样阈值和host64GiB入场值均未伪称硬内存reservation/OOM保证。失败路径关闭本pool持有的子进程，没有节点范围kill或重试。

上述静态正面核对不证明实际12node/JAX运行、scientific acceptance、760叶数值通过、缓存命中、48worker内存容量或吞吐。新harness仍需另行授权才可实际运行。cache审计仍单独冻结于 `80802b0efd481581c557b5b5d4842df91f47016b` 的历史边界，本审阅不改写它。
