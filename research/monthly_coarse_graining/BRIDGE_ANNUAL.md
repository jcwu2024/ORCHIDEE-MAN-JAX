# 原八长期训练站的跨阶段逐年读回

本工具只读已经封存的原八个 24 年训练站在同原参数下的 1963–2010 年连续预报。分别保留种子 43、71、严格与有符号入口。历史 M48 混合模型和 B10 joint 是共同参照。pair 另含 grouped，lag 含 water 与 canopy，direction 含 rotate，expand 含 expand，rain 含 today、weather 与 living。不同阶段分别出表。1963–1986 年有训练时间暴露，1987–2010 年为后 24 年时间外推。

原物理 48 年失败的 083 以及已有额外六年训练站 249 单列为原方案的排除项，参见 [WINDOW_PROTOCOL.md](WINDOW_PROTOCOL.md)。工具不打开它们的逐日文件，也不读取其他新增长期站、开发站或独立检验资料。

## 调用

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_annual `
  --root E:/ORCHIDEE-MAN-JAX --cache <cache> --cpu <cpu> `
  --group pair --output <bridge>/annual/pair
```

在已验证的研究树中为每个所需组分别运行。输出目录必须是该组的新目录。除了长预报自身及对应的最终训练收据，工具核对历史 M48 固定摘要或已经封存的独立读回摘要。只计算检查点文件的 SHA-256，不加载权重或重新执行预测。逐站流式核对参考、预测、终态及尝试记录，验证完整日钟及有效状态，重算原窗口评分、四个窗口和逐年的 T、六分项、末年库存及日值总量，与原收据比对。相同站点的物理参考、参数和来源在所有模型及种子之间必须一致。

## 输出表

- TRAJECTORIES 保留每站每种子每入口每年末 AGB、BGB 和年累计 GPP、NPP、维持呼吸、生长呼吸，各量均列物理值、模型值和有符号偏差。
- SITE_PERIODS 对 first6、middle18、future24、full 分别在单站计算逐年 MAE、RMSE、平均有符号偏差 bias、窗口末年的误差。
- PERIOD_MEANS 对各模式、种子、入口、窗口及变量的单站值等权平均，列出计划八站、实际完成站数及缺失站。
- PAIRS 和 PAIR_SITES 保留同站共同完成的配对及全部计划站。由站级指标等权平均，另给配对变化、降幅百分比、改善和退化站数。bias 和末年误差保留有符号值，并以各站绝对量计算改善和降幅。零参照时降幅百分比留空。
- ANNUAL_MEANS 先在每站平均两个完整种子，再在完成的站之间等权平均每年值。每模式与入口单列两种子完整站数及缺失站。
- ORIGINAL_SCORES 保存重算后与原收据一致的 T、各量归一化分项及 AGB、BGB 窗末误差，作为既有评分的对应核对。
- ATTEMPTS 和 EXCLUSIONS 保留完整尝试、权重与档案摘要及失败原因，并说明原八站以外的两项固定排除。

所有库存单位为 Mg 干物质 ha⁻¹，所有年累计通量单位为 g C m⁻² yr⁻¹。有符号误差为预测减物理。主时间窗为 1987–2010 年。配对使用两个模型共同具备的站点，缺失值不补零，原计划站数始终保留。输出为描述性读回，用于判断逐年偏离程度和时间外推表现。
