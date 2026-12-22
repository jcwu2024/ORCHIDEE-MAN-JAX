# 通用 M48 普通六年五臂过程预报及独立读回

`bridge_trial_process.py` 读取 `bridge_trials.accepted` 已登记的单模型、单种子末步权重和模型专属证据，支持 232 步和历史 1450 步的 M48。实际 24 年训练站可为原 8 站或已登记的 20 站，全部 58 站均参加同一六年普通物理气象评价。每站的训练年数取自当前模型 `contract.years`。`cohort=long8/other50` 沿用 B10 原物理参考分组，`other50` 也可包含后来获准训练 24 年的站点。

每个种子按 [B10 过程口径](BRIDGE_PAIR_PROCESS.md)复用原 1962 年末状态、1963–1968 年气象、普通五臂和有符号入口。使用 B18 的逐站实现保留 021 站和其它站的所有名额，原 C3、日碳、物理取水及 M48 记忆逐日计算。成功的 021 臂核对原公共有符号入口。每个模型和种子保存 58 × 5 个预测名额，失效照实留档。

单次程序先写出原七张 B10 原始过程 TSV，再独立重读预测与教师、复算全部原指标，逐项核对表值和分母。成功臂核对 48 值记忆和日时钟，五臂齐全站独立复算 A、B、D 与各分量。受光供水、比湿、土温、根支持错位和各参数响应沿用原定义，`response_supply_physical_abs` 同时为供水零响应 MAE。另列 `h_zero_response_mae` 及模型响应 MAE 减零响应 MAE。完整五臂站的整体指标与 B10 SITES 表一致，失效或部分成功站仍保留可用逐臂水平与响应。跨模型和种子的统计在外部统一完成。

## 运行与封存

在研究 checkout 中使用 ORCJAX CPU 单核双精度，传入 `--root`、`--cache`、`--cpu`、`--name NAME`、`--seed 43|71` 及 `--output`。固定输出为 `bridge_644ca7bf/trials/<NAME>/process/<seed>`。输出包含逐站的有符号预测和收据、`targets.tsv` 等原七张过程表，以及以下带 `BRIDGE_TRIAL_PROCESS_` 前缀的 TSV。

|表|内容|
|---|---|
|SITES|固定 58 站名单、原参考组、实际训练年数、完整五臂指标|
|ARM_LEVELS、ARM_RESPONSE|成功臂原水平指标及具备基准臂的扰动响应|
|ATTEMPTS、FAILURES|全部 290 个名额及失败原因|
|READBACK|独立核对的行数、最大数值差及成功臂记忆检查数|

`run.json` 和 `complete.json` 绑定模型专属已验收证据、末步权重、真实训练年数、原六年物理资料摘要、计算源码和两套 TSV 的摘要。`sealed(root, name, seed, ident)` 可重新检查模型证据和表的封存。试验登记表增加新模型时，已登记模型的复核依据其模型专属证据。
