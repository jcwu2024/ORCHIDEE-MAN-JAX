# B5 同输入辅助目标模型评估入口及零改动核查

评价沿用 [追加训练配对试验](BATCH_PROTOCOL.md)、[时间外推](WINDOW_PROTOCOL.md) 和 [三配置选择](RESPONSE_CHOICES_PLAN.md)。原七个可用开发站各三种配置，从 1962 年末自主推演到 1968 年末，前后三年分别用于选择和物理后窗评估。长期主站为原八站，48 年连续预报，1987–2010 年评分 T、六分量和 2010 年末地上及地下生物量。原物理失败 229、083 保留名额，249 单列。有符号、严格两入口分别保留缺项、分母、时钟、活体碳和 NPP 门限。旧物理轨迹用于后验评分。

## 运行

研究分支 `research/efficient-differentiable-hybrid` 的固定工作树内启动 ORCJAX。新模型入口先调 `bridge_train.verify_fit` 核对末步收据，再接原 `seed_assess.predictors`。每个种子与其同种子的历史延长十轮 M48 模型比较。

```powershell
$root="E:/ORCHIDEE-MAN-JAX"
$base="$root/outputs/research/monthly_coarse_graining"
$cache="tmp/bridge_assess/cache"
# 零改动控制，已完成
$fit="$base/batch_581e58bf/fit/extended/expanded/m48/43"
$out="$base/bridge_644ca7bf/assess_control/43"
$fitKind="control"
$cpu=21
foreach ($kind in @("validation", "long")) {
    conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_assess --root $root --cache $cache --fit $fit --output "$out/$kind" --kind $kind --fit-kind $fitKind --cpu $cpu
    if ($LASTEXITCODE -ne 0) { throw $kind }
}
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_assess_summary --root $root --cache $cache --validation "$out/validation" --long "$out/long" --output "$out/summary" --cpu $cpu
```

控制复算在 $base/bridge_644ca7bf/assess_control/ 下选新的输出目录，已存在的结果会保留。新训练组令 `$fitKind="bridge"`，`$fit` 为新方案对应种子的已封存末步目录，`$out` 为本轮新的评估目录。所有组均从原初态起自主预报，固定单核 CPU 双精度。

汇总逐日读回物理参考、日值、终态、时钟、碳收支和评分，验证前后训练的起点、输入合同、归一化年份、站点和样本日程。各表按用途分组。

- `overview.tsv`、`development.tsv`、`endpoints.tsv`、`attempts.tsv`，整体及逐站 A、B、D、T、末年两库误差和失败。
- `forecast.tsv`、`windows.tsv`、`annual.tsv`，逐量、时间窗和逐年明细。
- `choices.tsv`、`terms.tsv`、`counts.tsv`、`decisions.tsv`，原代价与共用物理残差代价、各配置选择、保持正确参数、实际物理拟合及后窗影响。163、321 和其他五站依旧分列。
- `pairs.tsv`、`sites.tsv`，同种子、同站、同入口前后差值，按原七站与八站判据并列。两个种子汇总时，先在同一站内取两个种子的均值，保持各入口的共同成功范围，再等权对站取均值。
- `work.tsv`、`run.json`、`complete.json`，代码与输入报告的指纹、权重、评估和训练耗时、有效分母及小表 SHA-256。

## 种子 43 零改动结果

旧末步权重 SHA-256 `60e1fe68d301470a55aefd1003c265e5bc1f0d9fd2d3d95c3c52cd245154b7d5`。控制结果保存在 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/assess_control/43/`。两个入口共复验 68 个名额，其中成功 60 个（开发 42、长期 18）、原物理失败 8 个。60 份原始日值和终态均逐字段复现，最大绝对差为 0，零光合和负光合标志相等。每次三配置选择、目标代价以及物理后窗后果也相等。

| 入口 | A | B | D | T | AGB MAE | BGB MAE | 真参数保持 | 改参选对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 严格 | .100571 | .101952 | .081254 | .207396 | 11.39055 | 3.65621 | 5/7 | 13/14 |
| 有符号 | .100571 | .101952 | .081254 | .207396 | 11.39055 | 3.65621 | 5/7 | 13/14 |

库存误差单位 Mg dry matter ha⁻¹。真参数误改两站为 163、321。两入口分别记录 7 个开发站、8 个长期主站全部完成，249 两入口也完成。

| 阶段 | CPU 秒 | 经过秒 | 峰值工作集 MiB | 报告 SHA-256 |
|---|---:|---:|---:|---|
| 开发 | 89.109 | 94.727 | 676.98 | `6a5e10fe06317fbe9675d5c16e33d5f5dd9aadfbdf9705b4d5c3de993c28b9cf` |
| 长期 | 191.813 | 199.745 | 1938.55 | `c616485eba756fc2eabe7f503c2224fb9595e84b0a3091916f012a14685e826c` |
| 原始读回与汇总 | 131.828 | 137.067 | 712.93 | `555f9d6f196a8171a5cda059cfb3387f80aa982a99f9a01e00f389cbf4044d41` |

运行中的物理树为 `6219279e75803ed1d36847771e56e18689a55001`。两个预测在研究 SHA `da5d944c10303f1ee43dbdaa04379c88ba93e7a2` 上执行，汇总期间其他研究产出提交后 HEAD 为 `cda8328c63d8f360d22e48110afcecc54e0859d5`。用到的历史依赖及新评估器脚本摘要均封存在报告中。评估器 SHA-256 为 `3b4fbaf021259afb2dab04192c9e2ddeb7460803f0316af06cc6b623def0226c`，汇总器为 `6193ee4213c252e5b3d72e088cebf028c6c1318c5d28c27fea5c52e3e9252f60`。本控制运行旧权重，因此只有零改动结果。

Ruff 检查及格式核对通过。单核 ORCJAX 运行 `tests/test_monthly_bridge_assess.py` 的六项轻量回归均通过，pytest 因停用缓存插件提示 `cache_dir` 配置项未知。
