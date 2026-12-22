# 十六站同站长记录迁移配对

按 [同站迁移登记方案](BRIDGE_TRANSFER_PROTOCOL.md)，逐次比较两个普通 M48 模型及种子 43、71。参考组固定为 B15a 已封存的新增十二站 new12 和 B1 四站 transfer4，分别保留严格和有符号入口。两组均有至少前六年训练暴露，各次的实际 6 年或 24 年训练窗口逐站保存。

## 执行

在登记的研究树中使用 ORCJAX 单逻辑核双精度。以下为例。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_trial_compare `
  --root E:/ORCHIDEE-MAN-JAX --cache <cache> --cpu <cpu> `
  --name joint --baseline historical --output <bridge>/trials/joint_vs_historical
```

每次指定一对不同模型，输出固定为 `trials/<name>_vs_<baseline>`，并且必须是新目录。对于 historical 和 expand，复用已封存的 B15b 年表、时间读回及最终模型收据。其他普通 M48 读取 `bridge_trial_transfer.load_summary` 已封存的逐站结果。工具核对原物理参照、训练年数、权重、全部站点入口、年钟、逐年误差和原 T 归约。无需重新运行预报或打开逐日预测、气象及独立检验资料。

## 输出口径

全部文件以 `BRIDGE_TRIAL_COMPARE_` 为前缀。

- ATTEMPTS、TRAJECTORIES、SITE_PERIODS 保留两模型各自的全部名额状态、逐年预测与物理值、训练暴露、原 T、收支及四窗口误差。
- PAIRS 和 PAIR_SITES 表列出两种子分别以及同站双种子齐全的结果。每站先算 1987–2010 年的库存及年通量 MAE 和有符号 bias。两库另列 2010 年末有符号误差、绝差及每站改善情况，并列 T。双种子汇总先在站内平均两个种子的误差，再对共同完成的站等权平均。对于 bias 和末年误差，有符号均值与站级绝对量均值分别报告，改善按绝对量计算。零参照时降幅百分比留空。
- LOO 在两入口和各种子统计中列出每个名额剔除后的共同站指标、原指标变化与方向变化，供判断单站影响。
- ANNUAL_MEANS 在两个模型共同完整的同站集合上逐年等权平均，单种子及双种子完整交集分列。
- GATES 和 DECISIONS 分别保存每种子、每入口的登记判据以及站组结论。

稳定生物量改善要求在对应站组每个种子全部站点均完成。AGB、BGB 逐年 MAE 均下降且各自过半站下降，new12 至少七站，transfer4 至少三站。两库末年绝差均值均不增加。两个种子的严格入口全部通过并有有符号入口同样支持才给出肯定结论。两种子合成值、轨迹图值和剔除单站结果均为诊断，失败的名额继续计入相应分母。

本报告评估同站生物量时间迁移，原 B15b 加长对照的冻结判据及其他开发、回代与独立检验结论另行保持原口径。库存单位为 Mg 干物质 ha⁻¹，年累计通量为 g C m⁻² yr⁻¹，有符号误差为模型减物理。
