# B15 额外十六站逐年预报读回

本工具补充 [B15 登记方案](BRIDGE_EXPAND_PROTOCOL.md) 中已经完成的长期预报。只读取 `expand/times/report` 的封存独立读回、两种子原历史和新增模型的对应预报以及已封存的原物理参照。不读取原八长期站、额外空间结果或独立测试包。

四个原六年迁移站按原名额列为 transfer4，十二个新增名额列为 new12。逐站保留原 B15b added、other_control 或 unavailable 身份。若新增名额含未获标签准入的站，也单列其子组以便区分实际加长训练与未加长站。每组及严格、有符号入口分别计算。

## 调用

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_expand_annual `
  --root E:/ORCHIDEE-MAN-JAX --cache <cache> --cpu <cpu> `
  --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/expand/annual `
  --reference-sha <B15a release SHA-256>
```

与原时间读回一样，reference-sha 可指定封存的 B15a 发布摘要。必须在正确研究树及 ORCJAX 双精度 CPU 环境执行，输出目录为新目录。

核对原报告和 SITES 表摘要及完整的 128 个站点尝试。原物理参考每站读取一次，与各成功预报的参考档案逐日核对。复用原年度工具的逐日及终态检查和旧 T 等量重算。独立读回的失败仍作为失败留存，没有预测值或物理值时保留空项和计划分母。

## 输出

文件以 `BRIDGE_EXPAND_ANNUAL_` 为前缀。TRAJECTORIES 保存每站、每种子、每入口、每年 1963–2010 的末年 AGB、BGB 和四项年累计碳通量，分别列物理值、模型值及有符号误差。SITE_PERIODS 在每站分别计算 first6、middle18、future24 和 full 的逐年 MAE、RMSE、bias、窗末年误差及其绝对量。PERIOD_MEANS 按站等权汇总。

PAIRS 和 PAIR_SITES 保存同站历史对新增模型的配对变化及改善站数，bias 和末年误差的改善按站绝对量比较。有符号均值和变化继续列出。ANNUAL_MEANS 提供同一组共同完成站的逐年均值，每个种子和两个种子齐全的交集分别输出。两种子汇总先取共同站中的站内种子均值，再对站等权平均。主时期为 1987–2010 年。ATTEMPTS 保留所有原名额、原始和独立读回状态、参考及预测摘要、训练年数和失败原因。

库存单位为 Mg 干物质 ha⁻¹，年累计通量单位为 g C m⁻² yr⁻¹。有符号误差为模型减物理。工具仅作事后轨迹描述和配对统计，沿用已封存的 B15b 评价状态。
