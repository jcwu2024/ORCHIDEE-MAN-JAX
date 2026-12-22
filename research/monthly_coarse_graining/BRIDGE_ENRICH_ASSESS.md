# B23b 原开发站与长期预报评价

本接口实现 [B23 预登记方案](BRIDGE_ENRICH_PROTOCOL.md) 中原七开发站、原八长期站的同站比较。M48 的普通严格入口和有符号入口、原站点及参数、气象、初态和评分规则沿用 B10。新增预报只使用 enrich 的两份第 232 步权重，对照历史权重和 B10 joint 的同种子封存结果。

## 阶段与证据

以下为模块和已登记的输出位置。所有模块均需传入 `--root`、`--cache`、`--output` 和 `--cpu`。在已归档的同一物理根目录下执行，用 ORCJAX CPU 双精度。每条命令的输出目录需为新目录。

| 模块 | 额外参数 | 相对 `bridge_644ca7bf/enrich` 的目录 |
| --- | --- | --- |
| `bridge_enrich_assess` | `--seed 43\|71 --kind validation\|long` | `assess/<seed>/<kind>` |
| `bridge_enrich_readback` | `--seed 43\|71` | `assess/<seed>/summary` |
| `bridge_enrich_summary` | 无 | `assess/summary` |

三个模块均使用 `python -m research.monthly_coarse_graining.<module>` 入口。先对每个种子完成 validation 与 long，再独立读回该种子的日轨迹、末态、物理参考、原 T 和三配置选择。只有两份独立读回完成后才能生成 aggregate。预报和独立读回分别写入 `run.json` 和 `complete.json`，校验末步权重、初始权重、原联合训练的站点顺序和暴露次数、准入名册及浓度暴露记录。聚合还检查历史和 joint 的同种子权重以及封存报告和小表。

主要输出为 `BRIDGE_ENRICH_ASSESS_*.tsv`。原七开发站、上游 229、原八长期站、083 的原物理限制、额外 249 及 strict/signed 的失败均保留在 ATTEMPTS、DEVELOPMENT、ENDPOINTS 等原口径小表。原 T 及 A/B/D、端点三配置配对与物理回代列于 PAIRS、SITES、CHOICES、DECISIONS 和 ORIGINAL_GATES，参与本项判据的字段另见 GATES。

ANNUAL_TRAJECTORIES 覆盖历史、joint、enrich 的两个种子、两个入口及主八站的每一个年份。每年 AGB/BGB 为年末库存，GPP、NPP 和两项呼吸为全年累计。未完成计算的预报值与误差留空，物理值和失败记录仍保留。ANNUAL_PERIODS 列逐站、逐窗口六变量的年度 MAE、RMSE、带符号偏差及窗口末年误差。ANNUAL_PAIRS 和 ANNUAL_PAIR_SITES 保存每种子、入口、窗口的同站配对及样本数。ANNUAL_ORIGINAL_SCORES 保留原 T 和组成量。

## 判据

GATES 对每种参照、种子和入口列出六项长期指标。主窗口为 1987–2010 年，要求原八站均完整。

- AGB、BGB 的站均逐年 MAE 均下降，各至少 5 站改善。
- 2010 年末 AGB、BGB 的绝差均值不增，GPP 和 NPP 的逐年 MAE 均不增。
- 开发须原七站完整，A、B 不升，D 下降且至少 4 站下降。各模型使用自身残差时，原参误调数不增，真改参命中数不减。

ELIGIBILITY 分入口、种子及参照聚合这些判据。CANDIDATE 及 `run.json/candidate` 中 `long_eligible`、`development_eligible` 和 `forecast_eligible` 为两种子、两入口均满足相对 joint 判据的结果。相对 historical 的表现另有列示。CO₂ 响应与普通训练站过程诊断由各自接口完成。B23 完整候选判据仍需结合 1.20 C 两组响应结果。

本模块只在原登记站点运行，适用于原八训练站的时间外推和原开发站诊断。
