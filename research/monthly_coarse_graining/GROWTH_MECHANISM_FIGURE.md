# 过程诊断图　典型站能代表其他站吗

[PNG](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-mechanism-01/mechanism.png) · [矢量 PDF](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-mechanism-01/mechanism.pdf) · [图源与重绘](growth_figure.py)

同一 M96，种子 43，联合训练 9 轮，原参数。**湿度重算取水在三个预选站都有收益，但其余站的等权均值反向。** 图中只有橙线是混合模型自主推演。黑线是物理参照，其他替换均使用物理模型的逐半小时结果。[读图所需的干预范围](GROWTH_SWAP_PROTOCOL.md)和[碳账核查](GROWTH_BUDGET.md)。

- a–c 使用三个预选训练站的 1961–2010 年末 AGB。上排逐站检验三个不同的偏差形态，293 偏迟、301 连续过快、305 后期过快。物理、自主、湿度配合物理取水和只换土温四条原始轨迹共 600 年值，均无平滑。301 的自主与土温线几乎重合，另两站差异清楚。各轴从零开始，量级因站而异。
- d–e 分别检验其余 63 个长训练站的地上和地下库存。两项湿度通路、土温、地表比湿和直接供水是五个待比较的单项干预。联合替换只作闭合对照，见[全表](GROWTH_SWAP_PANEL_RESULTS.md)。每站先得 1996–2010 年逐年年末绝差的均值，再按站配对。点为各站改善量的均值，线为逐一剔除一个有效站后的均值全范围。没有拟合置信区间或显著性检验。湿度仅供生长、地表比湿各一站未过严格检查，分母独立配对，前者排除 227.0-081.0，后者排除 319.0-073.0。两库的供水替换范围对零线的位置不同，故均展示。
- 原图包为 `growth_a9103e80/figure-mechanism-01`。表 `trajectories.tsv` 保留图示四轨迹及地下逐年值，`contrasts.tsv` 保留十项点值、分母、改善数及去站范围。所有来源有摘要，`mechanism.json` 的 SHA-256 为 `ba392ad4b8c29dcb5fbc0f1b104a6bdb99a086b2a7bd2b0e95cd04f2fd99cc2c`。
- 183 × 131 mm，Matplotlib 3.10.9，PNG 300 dpi、TIFF 600 dpi、可编辑 PDF/SVG。五图共用图例或行标签，逐面检查数据范围、文字及线型。源码 21 项通过，五项布局核对通过，无豁免。PDF 检查 59 段文字，最小字号 7 pt，无重叠或裁切告警。配套核验文件随图保留。

在研究树根目录执行，`PYTHONPATH` 加入已安装的 nature-figure 技能的 `scripts` 目录，供布局检查使用。输入是已核收据，输出须为新目录。

```powershell
$stage = "E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80"
conda run -n ORCJAX --no-capture-output python -B -u -m research.monthly_coarse_graining.growth_figure --budget "$stage/budget-01" --output "$stage/figure-mechanism-recheck"
```
