# M48 注册试验通用评估

`bridge_trial_assess.py` 供 `bridge_trials.py` 登记并验收的 M48 试验使用。复用 B10 的原物理参考、严格及有符号预测入口、三个参数配置与物理回代、日轨迹收支和原 T 评分。沿用原七开发站、上游 229、原八主长期站、083 的物理失败和额外 249。两种子、两入口分别执行和保存。

## 接口

所有阶段使用同一模块，参数为 `--root`、`--cache`、`--output`、`--cpu`、`--name`、`--seed 43|71`、`--kind validation|long|summary`。用 ORCJAX CPU 双精度，单逻辑核，输出为新目录。

| kind | 输出目录（相对注册试验根） | 内容 |
| --- | --- | --- |
| validation | `<name>/assess/<seed>/validation` | 六年开发站三配置 |
| long | `<name>/assess/<seed>/long` | 原长期站 1963–2010 连续预测 |
| summary | `<name>/assess/<seed>/summary` | 同种子两项预报独立读回及基础表 |

入口为 `python -m research.monthly_coarse_graining.bridge_trial_assess`。注册试验根为原物理根下的 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/trials`。需先完成该名称、种子的 fit 验收，再完成 validation 和 long。summary 会读回原日轨迹与末态，核对来源、两入口和物理参考，随后生成封存小表。每个阶段保存 `run.json` 与 `complete.json`。

新增模型在注册器中提供 `accepted(root, name, seed, ident)`，返回已验证的 `(fit_path, meta, active_sites, checkpoint, proof)`。评估入口核对 M48 末步 232、实际 58 站五臂、原八长站，以及 8 或 20 个 24 年训练站的实际窗口。试验自己的训练协议、原始目标、初始权重、最终权重和模型专属 proof 随预报及评分封存。注册器源文件摘要另行留档。注册器新增其他试验后，旧记录可通过当前验收返回的相同模型 proof、权重、训练记录及评分器摘要独立读回。

## 输出

summary 保留原 B10 小表及字段：choices、terms、status、counts、attempts、endpoints、forecast、windows、annual、development、overview、work。三配置选择含原模型回代的拟合期与后续期实际变化。attempts 保留物理限制和模型失败、收支与终止时钟。work 含拟合及两类预测的 CPU、墙钟和峰值内存。

附加四表供逐年长期评价。

- annual_trajectories：主八站、两入口、48 年，共 768 行，包含物理值、预测值及误差。AGB/BGB 为年末库存，GPP/NPP 和两项呼吸为全年累计。失败仍保留物理值，预测值和误差留空。
- annual_periods：每站、入口、变量、原评分窗口的逐年 MAE、RMSE、带符号偏差及末年差。
- annual_original_scores：原 T、组成量及带符号末年地上和地下生物量差。
- annual_attempts：逐站状态、失败原因、参考和预报数组摘要、末步权重、参数、实际训练窗口。

后续比较可调用 `load_summary(root, name, seed, ident)`，返回 `(tables, evidence)`。此接口校验模型 proof、封存预测、评分小表及固定评分源文件摘要，不重复预报。跨模型、跨种子比较和候选判据由对应试验综合模块负责。
