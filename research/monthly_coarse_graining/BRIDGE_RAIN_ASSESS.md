# B20 开发及长期预报评价

本入口执行 [B20 登记方案](BRIDGE_RAIN_PROTOCOL.md) 的开发七站和原八长期训练站评价。三个模式 today、weather、living 分别读取种子 43、71 的完整第 232 步权重，核对历史 M48 第 1,450 步起点、B10 joint 对应检查点、58 站五臂、原六年归一化、固定训练顺序和时间窗。模型均有 37,704 个参数，保存原 48 维及新增 12 维降雨记忆。

使用 [B10](BRIDGE_PAIR_PROTOCOL.md) 原严格和有符号预报入口，从同一初态推演各独立配置。开发站原三配置选择同时考察对应原物理未来三年后果。长期站连续推演 1963–2010 年，评价后 24 年 T 和 2010 年末地上、地下生物量绝差。保存 163、321 的误调，原物理失败 229、083，额外 249 及全部入口失败。

## 运行与读回

使用 ORCJAX 单逻辑核双精度，在登记的研究树中执行。输出位于 `bridge_644ca7bf/rain/assess/`。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_rain_assess `
  --root E:/ORCHIDEE-MAN-JAX --cache <cache> --cpu <cpu> `
  --output <assess>/living/43/validation --mode living --seed 43 --kind validation
```

每模式和种子分别完成 `validation` 与 `long` 后，调用 `bridge_rain_readback`，使用相同 root、cache、cpu、mode、seed，输出为 `<assess>/<mode>/<seed>/summary`。独立核查原日值、时钟、终态、物理参考、配置选择及入口一致性。每个成功预测还检查 60 维记忆的有限性、降雨记忆非负以及 today 尾部全零。封存评分和实际读回计数。

六份读回完成后调用 `bridge_rain_summary`，参数为 root、cache、cpu，输出为 `<assess>/summary`。它读取六份 B20、两个 B10 joint 和两个冻结历史模型的评分，输出 `BRIDGE_RAIN_ASSESS_*.tsv`。九组配对分别包含三模式对两份参照，以及 living 对 weather、weather 对 today 和 living 对 today。输出包括原逐站结果、配对交集、两种子站点均值、完整分母、失败、物理后果、费用和判据。

每种模式与每份参照的判据要求两种子各自七开发和八长期站完整，A、B 均值不增，D 均值下降且至少四站下降，原参误调不增，T 均值下降且至少五站下降，两库末年绝差均值均不升。两个严格种子均须通过，并有两个有符号种子支持。

汇总中的 `candidates.forecast_eligible` 表示对 historical 和 B10 joint 两份参照的开发与长期评价均通过。三个模式之间的配对另行提供。整体候选仍须通过登记方案的训练域供水、梯度核查与耗时判据。开发时仅运行合成收据与合成评分测试，未启动实际预报或新的独立检验。
