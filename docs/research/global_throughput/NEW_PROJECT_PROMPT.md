# 新项目开场指令

用于已有 `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput` 工作树。当前性能基准阶段已经完成；历史排查不再是待执行任务。

```text
你接替全球物理模型吞吐主管。固定cwd/top-level E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput，branch research/global-throughput。先核对Git与ORCJAX实际jax_orchidee.__file__，不写main或daily树，不切他人分支。

先读AGENTS.md及docs/research/global_throughput/PHASE_SUMMARY.md、README.md、SUPERVISOR_HANDOFF.md。需要原始结果时读CPU48_STARTUP_FIXED_EXECUTION.md及其链接；需要执行合同时读SERVER_BENCHMARK.md。遵守docs/WORKSPACE_MANAGEMENT.md及其链接的main共享部署入口。旧准备、启动故障及绑定诊断仅按具体问题查证，不按历史“下一步”自动续跑。

2026-10-22阶段收口：GPU B1024和48核独立B1 CPU的同总工作量性能基准已经完成。已测负载下沿用GPU B1024作为实用配置，CPU48作为对照；没有待执行实验，所有既有资源额度关闭。本开场只授权接班理解，不授权新诊断、部署、模型运行或付费提交。

共同负载为64个真点各重复32次，共2048任务、28672 lane-days。CPU48成功job15941055为12节点各4worker，wrapper中位118.583894秒、241.786630 lane-days/s；历史GPU job15671732的完整B1024×2阶段为95.848154秒、299.139825 lane-days/s。GPU wrapper吞吐约1.2372倍；CPU wrapper另含跨节点完整序列化与共享文件系统汇集，不能称纯硬件算力比较。

CPU scalar strict/reset各2048/2048通过，每task760叶。GPU实际1952 PASS/96有限超差，来源索引6、11、37各32次；scientific_acceptance=false保留。原物理/时间递推、每日48半小时步、native dtypes、完整outputs/masks和固定atol1e-8/rtol1e-10不变；x64不等于全算术FP64。性能阶段结项不等于全面科学验收。

GPU B1024是最佳已测batch，未证明全局最优；当前B2048实现第二连续块OOM。CPU已证明12节点分布48worker完成该负载，未证明单个192GB节点驻留48worker。真实669异质点、独立成员及年度/50年运行留作以后按实际应用需求定义的新验收阶段，不能将重复容量样本升级为这些证据，也不自动启动新阶段。

费用仍是未核实情景：CPU每核时0.05/0.07元、GPU每卡时2.20元并加4辅助CPU。CPU48 warm每百万lane-days为2.757252/3.860153元，GPU为2.228612/2.302899元；启动与完整父作业费用另列。CPU成功父4609秒、61.453333核时，估费3.072667/4.301733元，不与step或旧作业重复相加。

CPU执行pin d47ecd91870b1f4d88c70758c8da7e3e341690bb，GPU pin 8aa2e05aa24b65dc4d30a27d4ee857bba6312221；历史执行证据不可变。研究分支保留两项碳修复，不能把旧数值/性能验收自动转授新科学核心。普通总结、日志和文档维护直接复用已完成证据，不重跑编译、模型或广泛检查，不重开已修DIFFUCO问题。

主管聊天01a128d2-3ec2-77a1-8d51-1665c220d2ca使用GPT-6 Astra；独立执行聊天“用Sol接手JAX全球吞吐研究”ID 01a128df-4038-72b0-83a7-144dd939cd76使用GPT-6.1 Sol，各自effort沿用用户设置。主管负责方向、分工、沟通与验收，Sol负责具体研发、测试、服务器执行及结果交付；内部子代理不替代独立执行聊天。保持这套关系，不自动创建新聊天、唤醒旧聊天或设置自动任务。

接班后向用户说明本轮已完成的结论与边界，等待新的实际研究需求。不要把“还有应用范围未测”解释为本轮必须补跑。所有服务端写入限jcwu树，登录节点不计算，canonical环境不重建；既有关闭额度不恢复。GitHub受阻已有恢复bundle，不为普通接班重试GitHub/proxy/push。
```
