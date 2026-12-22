# B18 原开发站及长期预报评价

本入口执行 [B18 登记方案](BRIDGE_DIRECTION_PROTOCOL.md) 第 2 项后半。只读取两种子 43、71 完成训练后的第 232 步权重，核查与 B10 joint 相同的历史 M48 起点、34,512 参数网络、58 站及 9,840 站臂年。收据同时保存预先封存的站点名册、补采教师、实际轮换站、原、新训练顺序和 B10 joint 权重摘要。

沿用 [B10](BRIDGE_PAIR_PROTOCOL.md) 普通 M48 严格及有符号预报、开发站三个配置、三选一原物理回代和后续三年拟合效果。原八长期站自 1963 年初态连续推演至 2010 年末，未来 24 年的 T 和 2010 年末地上、地下生物量绝差用于评价。保存 163、321 的逐站误调，原物理失败 229、083，额外 249，及其他所有计划轨迹和失败。

## 执行与读回

使用 ORCJAX CPU 双精度。各命令需在登记的研究树执行。输出限定在 `bridge_644ca7bf/direction/assess/`。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_direction_assess `
  --root E:/ORCHIDEE-MAN-JAX --cache <cache> --cpu <cpu> `
  --output <assess>/43/validation --seed 43 --kind validation
```

每个种子分别执行 `validation` 和 `long`。之后调用 `bridge_direction_readback` 指定相同的 root、cache、cpu 和 seed，输出 `<assess>/<seed>/summary`。逐条重新核对原日值、时钟、终态、物理输入、入口一致性及三配置选择，封存原 B10 评分 TSV 和实际读回计数。

最后调用 `bridge_direction_summary --root ... --cache ... --cpu ... --output <assess>/summary`。它读取两份 B18 独立读回、两份 B10 joint 和两份已冻结的历史 M48 评估。输出 `BRIDGE_DIRECTION_ASSESS_*.tsv` 包括逐站和配对分数、两种子站点均值、绝差、生物量有符号误差、三配置实际物理后果、完整分母和计算费用。

## 判据

对于 historical 和 joint 各自判断每个种子、每种入口。需要全部七开发站、八长期站完整，A、B 不增，D 均值下降且至少四站下降，真参数不变的误调不增，未来 24 年 T 均值下降且至少五站下降，末年 AGB、BGB 两库绝差均值均不升。两组分别要求两个种子均严格达标且有符号支持。完整交集及两种子合成仅为诊断。

最终记录 `candidate.forecast_eligible` 仅代表第 2 项后半的两组判据。整体候选还须满足登记的原普通五臂训练域和未训练单参方向评价，尤其分配下限的两组收益。

开发时仅使用合成报告、合成评分及原计算入口的静态检查。未启动真实预报或空间检验。
