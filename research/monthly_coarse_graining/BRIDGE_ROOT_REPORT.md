# B21 根权干预的独立汇总

本程序依据 [冻结方案](BRIDGE_ROOT_PROTOCOL.md) 读取两个种子的已封存先导和正式预测。B10 joint 的对应种子、第 232 步权重、六年物理输入、58 站顺序及五个参数臂均须与干预预测一致。逐站读取原始预测和物理标签，复算 B10 的过程指标以及六种碳量的 A、B、D，核查成功预测的控制回执。`free` 与原 B10 七张过程 TSV 逐字段对照，保留差异和失败原因。

## 统计口径

- 日照半小时的入口供水水平 MAE 先在各臂内计算，再等权平均五臂。供水响应 MAE 以各模型自身原参数的预测为起点，在四个扰动臂等权平均。零响应 MAE 由对应物理响应的绝对值计算，不依赖模型预测。
- A 是五臂归一化轨迹误差，B 是原参轨迹误差，D 是四臂相对原参的归一化响应误差。沿用 B10 的月平均通量、年度末存量及物理原参尺度，保留各碳量分量。
- `both`、`network`、`uptake` 分别对 `free` 做同站配对。每个种子全部 58 站齐全、均值下降且至少 30 站下降才通过该项改善条件。供水水平和响应同时在两个种子通过才称为稳定改善。碳量的 A、B、D 各自保留判定。
- 在四模式均完整的站点上，网络路径贡献为 `0.5 × [(free − network) + (uptake − both)]`，物理取水路径贡献为 `0.5 × [(free − uptake) + (network − both)]`。两项包含可能出现的负贡献，总和须还原 `free − both`。
- 单种子和双种子交集均报告全 58 站、长训练窗 8 站及其余 50 站。双种子汇总先按同站等权平均种子，然后按站等权。失败留档，均值及配对仅使用相应完整站点，并记录缺失站点。

## 读回文件

输入为 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/root/{pilot,probe}/{43,71}` 和冻结 B10 joint 证据。`bridge_root_report.py` 的参数为 `--root`、`--output`、`--cache`、`--cpu`，采用 ORCJAX CPU 单核双精度。输出目录为同一证据树下的 `root/report`，其中包括 `run.json`、`complete.json` 和以下带 `BRIDGE_ROOT_REPORT_` 前缀的 TSV。

|表|内容|
|---|---|
|MEANS、PAIRS、SITE_PAIRS|水平统计、与 free 的配对及主要指标逐站差值|
|GATES、SUPPLY_GATE|各指标及供水联合判定|
|ZERO_RESPONSE、ZERO_SITES|与物理零响应误差的比较|
|CONTRIBUTIONS、CONTRIBUTION_SITES|网络和取水路径等次序贡献|
|SITES、ARM_LEVELS、ARM_RESPONSE|逐站和逐臂误差|
|ATTEMPTS、FAILURES、PILOT_ATTEMPTS、COST|正式预测、失败、先导及成本|
|FREE_CHECKS、FREE_DIFFERENCES、FREE_STATUS|与 B10 封存统计的核对|

任何使用物理真实根权的干预预测仅供诊断，不能替代自主混合模型。程序开发阶段六项合成测试通过，Ruff 检查通过。实际先导、正式预测和读回结论以各自的封存证据为准。
