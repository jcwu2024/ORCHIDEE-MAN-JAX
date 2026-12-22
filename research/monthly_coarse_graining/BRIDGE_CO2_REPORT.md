# B22 年度 CO₂ 网络输入干预读回

程序按 [冻结方案](BRIDGE_CO2_PROTOCOL.md) 读取两个种子已封存的三条件长期预测和 B21b 同站物理控制，核对原参数、物理初态及物理日值。对每份成功预测复算原四窗 T 与六分量，另以同一 `window_long.score_period` 对 2001–2010 的事后观察窗重新定标评分。逐年通量求 365 天累计量，AGB、BGB 取年末值。逐日根支持错位定义为任一土层的根权非零掩膜与物理控制不同的日数。

供水使用预报的 `h_mean` 日内平均量，逐年和各窗口等日权平均。报告三组的预测值及相对 full 的差值。原物理供水的后 24 年误差未在本试验计算。

`EXPOSURE` 逐站、种子、入口、条件及年度核对源 CO₂、预期网络 CO₂ 与预报收据记录的实际网络 CO₂。full 完全保留原值，hold 与 half 对前 24 年全部原样保留，后续依方案的两个斜率截断范围外增量。预报程序另已验证原物理 CO₂ 每半小时不变。失效名额仅有源值和计划暴露，实际暴露留空。

主窗为 1987–2010，其余四窗另列。单种子和双种子共同站的 group mean 先按站计算年度误差，再同站等权平均种子，最后等站权平均。hold 及 half 各与 full 在相同入口、种子和站点配对。三条件共同站另报告 half 是否介于 full 与 hold、是否相对 full 呈相反方向，作为幅度和方向诊断。

长期收益按原方案逐种子判定。两库年末 MAE 均下降且各至少 5 站下降、两库 2010 年末绝差均值不增、GPP 与 NPP 年累计量 MAE 均不增，且全部 8 站齐全才通过。两个种子在同一入口通过才形成该入口的稳定收益，严格入口还须有符号入口支持。T、供水、根支持错位及 half 的方向统计单独保留。

## 产物

ORCJAX 单进程单核使用 `--root`、`--cache`、`--cpu`、`--output`。输出固定在物理证据树 `bridge_644ca7bf/co2/report`，包含 `run.json`、`complete.json` 和以下 `BRIDGE_CO2_REPORT_` 前缀的 TSV 文件。

|表|内容|
|---|---|
|REFERENCE_ANNUAL、REFERENCE_CHECKS|物理参考的年度量与原案例绑定|
|ANNUAL、ANNUAL_MEANS、ANNUAL_PAIRS、ANNUAL_DIRECTION|逐站年度量、等权组平均、同站配对和中间响应方向|
|WINDOWS、WINDOW_MEANS、WINDOW_PAIRS、WINDOW_SITE_PAIRS、WINDOW_DIRECTION|五窗逐站及组统计、同站差值和方向|
|GAINS|长期收益判据与有符号支持|
|EXPOSURE|源 CO₂、计划和成功预测实际网络暴露及核对|
|ATTEMPTS、FAILURES、COST|全 96 个名额、失败、控制及成本|

本项仅检验训练范围外网络输入的敏感性。物理 CO₂ 驱动保持原值，干预组结果用于研究诊断。
