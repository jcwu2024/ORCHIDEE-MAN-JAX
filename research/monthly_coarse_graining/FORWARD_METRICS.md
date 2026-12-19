# 独立 48 年外推的统计接口

`forward_metrics.py` 实现 [FORWARD_PROTOCOL.md](FORWARD_PROTOCOL.md) 的轨迹统计，计算本身只使用 NumPy。输入轨迹的来源、参数、初始状态、源钟及与六年参考的前缀一致性应先由调用方核验。

## 输入与汇总

```python
from research.monthly_coarse_graining.forward_metrics import (
    PRIMARY_WINDOW,
    site_metrics,
    summarize,
)

row = site_metrics(physical, hybrid)
summary = summarize({site: row})
```

`physical` 和 `hybrid` 为两个独立的字典，键取 `base`、`truth`、`main`、`metric` 中已有完整轨迹的臂。每个值为连续非闰年 1963–2010 年的 `(17520, 6)` 有限数值数组，列依次为 `GPP`、`NPP`、`AGB`、`BGB`、`resp_maint`、`resp_growth`（见 `compact_run.OBS`）。未知键、形状错误和非有限值均报错。每站输出 `status`、逐臂 `availability`、`windows` 及 `short_to_long`。`status` 表示轨迹提供数量（`complete`、`partial`、`empty`）。

应将所有原计划站点传给 `summarize`。未取得任何完整轨迹的站可提交 `site_metrics({}, {})`。原始计划、准入、成功、失败和未开始的原因明细由调用方的记录提供。各项比较独立计算共同有轨迹站数 `common`、缺失站数 `missing` 和共同站名 `common_sites`。`planned_sites` 为传入汇总的站数。每项分布每站只取一个有效数值，包含 `n`、`missing`、`mean`、`median`、`p10`、`p90`、`p95`、`min`、`max`、`worst_site`、`worst_value`。最差站按对应量绝对值最大选取，同值时取输入字典中的第一站。缺少分母、所需轨迹或相应尺度时，该指标为 JSON `null`；有限且为零的指标仍计入分布。

## 固定窗口

| 窗口 | 年数 | 日数 | 名义观测量数 |
|---|---:|---:|---:|
| 1963–1965 | 3 | 1095 | 78 |
| 1966–1968 | 3 | 1095 | 78 |
| **1969–2010** | **42** | **15330** | **1092** |
| 1987–2010 | 24 | 8760 | 624 |
| 2005–2010 | 6 | 2190 | 156 |
| 1963–2010 | 48 | 17520 | 1248 |

键使用 ASCII 连字符，例如 `windows["1969-2010"]`。主要窗口固定为 `PRIMARY_WINDOW`，窗口重叠且站点是空间样本单位。

## 物理回代的三组比较

`row["windows"][PRIMARY_WINDOW]["physical"]["main"]["rms_in_sigma"]` 是该示例站以原估计参数回代主窗的 RMS 标准化残差。对 `base`、`main` 和 `metric` 各自与该站原物理 `truth` 比较。采用 `shared_transfer.project` 的真实非闰年月长，每年 12 个 GPP 月日均、12 个自养呼吸月日均（维持加生长呼吸）、期末 AGB 和 BGB。使用该窗 `truth` 控制量调用 `daily_inverse.normalize`，通量为 5% 时序 RMS 且最低为 0.01，库存为每一年底绝对量的 5% 且最低为 0.25。按观测量计算标准化残差的 RMS 和半平方和 `half_sum_squares`。

`comparisons` 包含 `main_vs_base`、`metric_vs_base` 与 `metric_vs_main`，`difference` 为被评价臂 RMS 减对照臂 RMS，`ratio` 为被评价臂 RMS 除对照臂 RMS。例如 `main_vs_base` 的被评价臂为 `main`，对照臂为 `base`。对照臂分数为零时，比例为 `null`。改善、持平、退化判定沿用 `shared_transfer.direction`，绝对和相对等价带均为 1e−10。`summary["windows"][PRIMARY_WINDOW]["comparisons"]["metric_vs_main"]` 汇总同站配对的分数分布和 `improvement`（`improved`、`same`、`degraded`）。

按 `compact_score.metrics` 计算六量原尺度统计。累计量为 GPP、NPP、维持呼吸和生长呼吸，库存为各窗最后一天 AGB、BGB。`daily.metrics` 提供参考值、预测值、数值差（预测减参考）、有符号百分差和绝对百分差，以及每日 RMSE、bias、最大绝差及窗内最差日（从 1 编号）。参考量为零时百分差均为 `null`。`daily` 同时记录零 GPP 日数量、漏判、多判和两者之和 `zero_mismatches`。单独的 `zero_days` 可报告任何已有完整轨迹的零 GPP 日数量。汇总中的 `fields` 给出原尺度参考值、预测值、差值、百分差、绝对百分差和每日 RMSE 的站间分布，`zero_gpp` 给出零日判定数量的站间分布。

`short_to_long` 在各对比较下记录 1963–1965 年 RMS 改善且 1969–2010 年 RMS 退化的站。`summary["short_to_long"]` 列出共同分母、短期改善数、长期退化数、同时满足两者的数量及站名。

## 相同参数的前向对照与受控响应

`windows[...]["hybrid"]` 按各臂的物理、混合完整轨迹作配对统计，包含原尺度 `daily` 指标及 `normalized_rmse`（按量六个）。各量归一化尺度 `base_scale` 取同一窗原物理 `base` 的 12 月日均通量序列 RMS 或年末库存序列 RMS，下限按 `shared_score.FLOOR` 固定为 `(0.25, 0.20, 1.0, 1.0, 0.10, 0.05)`。沿用 `shared_score.periods` 的月均及年末聚合。该尺度下六量误差的平均为 `mean_normalized_rmse`。没有物理 `base` 轨迹时，已配对的原尺度指标仍可取得。汇总对应项的 `normalized_sites` 给出归一化误差有定义的站名。

`windows[...]["response"]` 将两种模型各自的 `truth - base` 轨迹独立相减，再比较物理响应和混合响应。逐量给出累计通量响应或期末库存响应、两种模型响应之差与百分差、同一物理 `base_scale` 下的响应轨迹 `normalized_rmse` 和方向。方向门为该量物理 `base_scale` 的 1%，累计通量另乘窗内天数。物理响应绝值达到门限且混合响应可得时，`same_direction` 判断两个响应的符号是否相等。`summary["windows"][PRIMARY_WINDOW]["response"]` 保留物理响应、混合响应和共同响应分母，并逐量汇报有门限信号的物理站数、可共同判定方向数、方向一致和错误数、缺混合响应数及未达到门限数。

## 合成测试

`tests/test_monthly_forward_metrics.py` 覆盖六窗日数、1092 个主窗观测尺度、累计与库存、物理回代方向与短长反转、同参数及独立响应、方向门、零光合日、缺失轨迹与零分母、等权分布和可序列化结果。仅运行合成数组，未读取实际轨迹或运行物理/混合模型。

在 ORCJAX、CPU18、单线程 `PJRT_NPROC`/`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS` 环境下执行 `python -B` 调用 pytest（cache_dir 置于单独临时目录并清理），五项通过，1.57 秒，进程峰值工作集 67.21 MiB，未导入 JAX。Ruff 检查与格式检查通过。
