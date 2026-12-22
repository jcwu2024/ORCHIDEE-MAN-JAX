# B21b 48 年根权干预读回

程序依据 [B21b 冻结方案](BRIDGE_ROOT_LONG_PROTOCOL.md)，逐站核对两个种子的封存物理控制与原 B10 长期日碳及原参数。两种子须有相同的参考根权、时钟、碳量和物理初态。对所有成功的严格及有符号预测读取日值，重新计算 `window_long.periods` 的 T、各分量和原时窗统计，与封存预报收据核对。

逐年通量 GPP、NPP、维持呼吸、生长呼吸和总呼吸 Ra 对 365 个日值求和，AGB、BGB 取每年末日值。主窗口为 1987–2010，同时保留前 6 年、中间 18 年及全 48 年。各站分别计算年累计通量或年末库存误差的 MAE、RMSE、偏差及窗口末年的误差，日末根支持错位以任一层非零掩膜不同的日数占窗口日数的比例表示。

`both`、`network`、`uptake` 各与 `free` 在同种子、同入口的完整站点配对，先站内汇总再等权求组均值。双种子均值仅使用两种子对应模式均完整的站点。各库的后段 MAE 在单种子完整 8 站下降、至少 5 站下降且 2010 年末绝差均值不增加，才通过该次判定。两种子均通过才称稳定收益。严格入口的稳定收益还须有符号入口支持。

## 输出

在研究 checkout 中用 ORCJAX 执行 `bridge_root_long_report.py`，参数为 `--root`、`--cache`、`--cpu`、`--output`。输入为 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/root/long/{43,71}` 和原 B10 封存证据。固定输出为 `root/long/report`，包含绑定输入摘要的 `run.json`、`complete.json` 以及以下以 `BRIDGE_ROOT_LONG_` 开头的 TSV 文件。

|表|内容|
|---|---|
|REFERENCE_CHECKS、REFERENCE_ANNUAL|逐站物理引用及年度真实量|
|ANNUAL、ANNUAL_MEANS、ANNUAL_PAIRS|逐站年度量、站点等权均值及 complete-case 配对|
|WINDOWS、WINDOW_MEANS、WINDOW_PAIRS|四时窗逐站与组平均量及对 free 配对|
|STOCK_GATES|各库长期收益的逐种子判定及有符号支持|
|ATTEMPTS、FAILURES、COST|所有 128 个预测名额和失败原因，逐种子预测成本|

所有干预结果仅作长期敏感性诊断。六项合成测试检查年度统计、原评分核对、不同入口及种子的完整分母、库存门限和物理来源。实际结论须以封存的正式预测和读回报告为准。
