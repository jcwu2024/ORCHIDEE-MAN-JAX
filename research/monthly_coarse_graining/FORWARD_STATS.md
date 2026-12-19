# 48 年预报与原参数回代的独立读回

[固定方案](FORWARD_PROTOCOL.md) · [执行](FORWARD_RUN.md) · [指标定义](FORWARD_METRICS.md) · [读回程序](forward_stats.py)

程序要求原 16 站的输入签收、三个任务种类的全部批次、64 个站点与参数组合的最终记录、两组完整六年估计及其[独立统计](CONFIRM_SUMMARY.md)。已签收的科学失败与未运行分开。没有记录的批次、未结束的运行、对应关系不明的目标或散列错误会中止统计。审查时不补选站点，不重估参数，也不运行新预报。

1. 重读选择、输入、标签、权重、协议、两个解及其审计。相同的站序、干预、观测噪声和计算源码须可追溯。实际执行批次、命令、逻辑核和 Git 身份逐条核对。
2. 核对同一初态、ARJV、四个实值与倍率、源历和数值包。每条成功轨迹回读 17,520 日和最终重启，核对 6 个逐日碳量与具名字段、所有时钟、原活体碳和 NPP 闭合。物理路径另重核水热闭合和存档的六年前缀，混合路径重核日有效性与 16 段连续推演记录。不能从汇总文件证明未记录的中间量没有误差。
3. 按原分母分别汇总物理回代、同参数混合误差、干预方向、零光合日和短期改善长期退化。按各项所需的完整轨迹取交集。各臂调用与失败费用保留，成对执行比只取同一站、同一参数两种模型都成功的同步执行。编译、批次开销、输入与优化器耗时分开。一个站点多个参数组合的成本可累加，科学评价仍以站为单位。
4. `report.json` 的 `ledger` 留下每个失败原因、参数来源、文件及成本，`sites` 与 `summary` 对应分站和汇总结果。主窗为 `1969-2010`。`primary.csv` 便于核查 16 站是否全部进入原分母。`*_physical_rms` 为原物理回代对干净物理真值的标准化残差 RMS，`*_hybrid_vs_physical` 为同参数六量归一化 RMSE 的平均。缺值留空，零是实测结果。两份输出均在 `complete.json` 中给出 SHA-256。

延用 [FORWARD_RUN.md](FORWARD_RUN.md) 的 PowerShell 路径与单线程设置。在新结果目录运行以下命令。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.forward_stats `
  --cache tmp/horizon_20261219/cache --cpu 18 --root "$root" `
  --panel "$x/confirmation/panel" --training-panel "$b/compact_20261219/panel" `
  --fit "$x/cohort/roots_joint" --freeze "$x/decision/frozen.json" --metric "$x/error/roots_joint" `
  --inputs "$x/forward/inputs" --trajectories "$x/forward/trajectories" `
  --audit "$x/confirmation/audit/report.json" --output "$x/forward/audit"
```

ORCJAX 单逻辑核 18 下，合成的签收、日时钟和碳字段、分母和费用、缺值与零值四项测试连同长期执行和指标测试共 14 项通过。程序在首两个已有站上另行回读了两种路径和两个臂，覆盖成功、仅一条路径成功和两条路径都失败，未修改原始记录。
