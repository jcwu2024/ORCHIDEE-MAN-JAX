# B17 开发站及 48 年推演评价

本入口执行 [B17 登记方案](BRIDGE_LAG_PROTOCOL.md) 第 2 项。两个模式和两个种子均读取各自完整的第 232 步权重，核对原 M48 第 1,450 步起点、B10 joint 同种子参照、58 站五臂训练名册、六年归一化、四轮更新顺序和训练时间窗。网络权重身份要求 43,267 个参数以及 water 或 canopy 模式。预报末态同时保存原 48 维记忆与附加 48 维跨日记忆。

预报沿用 [B10](BRIDGE_PAIR_PROTOCOL.md) 原严格和有符号入口及原物理参考。开发站的三个配置各自从同一初态完整预推六年。评价原三年窗的三选一配置时，将选择对应的原物理拟合及后续三年偏差一并记录。长期站从 1963 年初态连续预推至 2010 年末。原八长期训练站的后 24 年误差 T 和末年 AGB、BGB 绝差用于判据。229、083 的原物理失败，249 的额外长期站，所有模型入口失败及 163、321 参数回代逐站保留。

## 执行入口

使用 ORCJAX 双精度 CPU。下面的各项占位参数由执行者填入，运行目录固定在已登记的 `bridge_644ca7bf/lag/assess/` 下。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_lag_assess `
  --root E:/ORCHIDEE-MAN-JAX --cache <cache> --cpu <cpu> `
  --output <assess>/water/43/validation --mode water --seed 43 --kind validation
```

每个模式与种子分别完成 `validation` 和 `long`，运行结束后使用 `bridge_lag_readback` 指定相同的 root、cache、cpu、mode 和 seed，输出为 `<assess>/<mode>/<seed>/summary`。独立读回原日值、终态、物理输入、各门限和两种入口的一致性，校验每次成功预测的 96 维记忆。读回使用原 B10 的逐站评分、物理回代和训练碳量核查，封存全部成功与失败收据及 TSV。

四份结果均有封存后调用 `bridge_lag_summary`，参数为 root、cache、cpu 和 `--output <assess>/summary`。它读取四份 B17 评分、两个 B10 joint 评分和与其同种子的原历史评估。最终的 `BRIDGE_LAG_ASSESS_*.tsv` 包括五项对照、逐站误差、完整交集和两种子站点均值、选择及其物理后果、费用和失败。末年两库的有符号误差保存在 endpoints 表，绝差用于配对指标。

## 评价判据

water 和 canopy 分别与 historical、B10 joint 比较，另外比较 canopy 与 water。单种子单入口需要全部七开发站和八长期训练站完整，A、B 不增加，D 均值下降且至少四站下降，真参数不变的误调次数不增加，T 均值下降且至少五站下降，两库末年绝差均值不增加。每种模式与每份参照均需要两个严格种子达标以及两个有符号种子支持。两种子站点均值与交集只作为诊断。

`CANDIDATES.tsv` 与最终运行记录中的 `forecast_eligible` 是第 2 项的结果，要求同一模式分别通过 historical 和 B10 joint 两份参照。canopy 对 water 的直接对照单列。完整候选还应等待登记方案第 3 项的导数和耗时核验。

开发期间仅做本地合成收据、预测身份、终态形状与比较判据检查。原资料不参与这些合成测试。
