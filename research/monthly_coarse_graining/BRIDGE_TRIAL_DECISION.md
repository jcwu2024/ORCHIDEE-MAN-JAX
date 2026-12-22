# M48 注册试验成对评价

`bridge_trial_decision.py` 比较两个已登记模型的两份同种子末步权重。复用 [M48 通用评估](BRIDGE_TRIAL_ASSESS.md)、B10/B18 原七开发站与原八长期站的预报及 [同站长记录迁移](BRIDGE_TRANSFER_PROTOCOL.md) 的年度口径。原开发站 229、原长期站 083 的物理限制以及额外 249 保留在原分母中。

## 接口

通过 `python -m research.monthly_coarse_graining.bridge_trial_decision` 执行。参数 `--name <候选>`、`--baseline <参照>`、`--root`、`--cache`、`--cpu` 和 `--output`。使用 ORCJAX 双精度、本机单逻辑 CPU。每次处理 43 和 71 两种子。

输出位置固定为原物理根下的 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/trials/<name>/decision/<baseline>`，需要新目录。可分别执行 leaf_pair 对 joint、leaf 对 joint、leaf_pair 对 leaf。后续登记的新模型亦可对 historical、joint、expand 或其他已完成普通 M48 评价的试验比较。不同参照的比较独立封存。

每个普通试验须先完成两种子的通用 validation、long 和 summary。historical 采用原 M48 封存预测的原评分读回，joint 采用其原 B10 独立评分小表，expand 采用原 B15 独立评分小表。这三项额外从各自原长预测收据取年度物理值和误差，所有使用的报告、完成标记、末步权重、训练暴露、数值环境和评分表的摘要均保留。无需重新预测。

## 输出与判据

`BRIDGE_TRIAL_DECISION_*.tsv` 中，原 PAIRS、SITES、CHOICES、DECISIONS、ORIGINAL_GATES 分别保留 A、B、D、T、年末两库绝差的原配对方法与逐一去站、三配置选择、原参误调及真改参命中，163、321 和其余五站分别报告。原参数配置实际回代的拟合期及后续期变化、全部失败、工作成本和预测收支仍在原小表中。

ANNUAL_TRAJECTORIES、ANNUAL_PERIODS、ANNUAL_ORIGINAL_SCORES、ANNUAL_ATTEMPTS 保留两模型两种子两入口原八站的完整年份、误差及失败原因。物理值相同方可比较。EXPOSURE 逐站列两模型各自实际训练年数。ANNUAL_PAIRS 与 ANNUAL_PAIR_SITES 对年末库存和累计通量列出年度 MAE/RMSE、带符号偏差及窗口末年误差，主要比较 1987–2010 年。每种子独立比较，并先在同一站平均两种子的误差后作第二种汇总。绝差在种子平均前取绝对值。相对变化和改善站数都在配对共同站上计算，也列各侧可用站、共同站数及逐一去站后的变化。失败站的名额保留，不提供预测误差。

GATES 分种子和入口列三组判据，ELIGIBILITY 保留两种子两入口合并支持结果。

- 原八站生物量稳定改善。AGB、BGB 两生物量库的后 24 年年度绝差均值各降低且各至少 5 站降低，2010 年末两库绝差均值均不升，两模型原八站完整。两种子各自及有符号入口均须支持。
- 后 24 年 GPP、NPP 年 MAE 各不升，原八站完整。两种子及入口分别报告。
- 原七开发站完整，A 和 B 不升，D 降且至少 4 站下降，原参误调不增、真改参命中不减，两种子及入口均须支持。

ELIGIBILITY 同时列出原 B18 开发与 T/端点口径的独立合并判据。上述三组新判据只针对本次原八站和开发站。对于 B24b 登记的三个比较，`b24b_original_scope_eligible` 表示原八站生物量、GPP/NPP 及开发范围均达到对应要求。完整 B24b 候选仍须外部评价原 38 站组两种子自主路径的原参 LAI、错层日率、原参及分配响应年 GPP 绝差四项站均下降且各至少 20 站改善。还须结合 58 站五臂供水、比湿、根系、热湿与响应的过程诊断，以及 B15a 新增 12 站和 B1 四站分组的迁移完整性及两库均值。该比较模块不读取独立空间或确认数据。

最终报告为 `run.json`，与全部小表的摘要一起写入 `complete.json`。其他训练方式的报告保留上述各项配对诊断；其具体候选判据由相应登记方案决定。


