# 一次求导筛选与完整物理模型复核

2026-12-18 · [初版反演工具](FAST_ASSIM.md)的两个可分开使用的改进。第一个试验度量快速模型的优化成本，第二个试验度量回代后的实际误差和成本。二者的耗时和加速比不能合并。

## 10 站生物量观测

沿用 panel_pair 的全部 10 个站、268 站年、57 组拟合数据、36 组较老林龄检查数据。每站独立拟合 ALLOC_MIN、RESIDENCE_TIME，沿用 10% 相对先验、10% 搜索半宽和原观测权重。原基准可能使用过相同观测。

新方法在基准处计算一次全部月份对参数的导数，按观测算子聚合。用带边界和先验的线性最小二乘求相对改变量，再把候选放入非线性快速模型完整推演。若含先验的目标值升高，保留基准并记录 accepted=false。本轮 10 站均接受。求导覆盖拟合期 153 站年，最终前向覆盖 268 站年。独立单站命令默认对整个输入期求导。

| 指标 | 迭代 | 一步 |
|---|---:|---:|
| 求导次数 | 57 | 10 |
| 10 站合计秒，预热后 | 4.159 | 0.836 |
| 拟合段含先验残差平方和 | 352.839 | 352.842 |
| 较老林龄 RMSE，Mg 干物质 ha⁻¹ | 113.617 | 113.660 |
| 较老林龄标准化残差平方和 | 1062.24 | 1064.16 |

每站先预热，交替两方法四轮，按轮累加 10 站耗时后取中位数。包含参数求解和非线性快速前向，排除数据准备、编译、读写及原模型复核。约 4.97 倍只适用于本例的快速版拟合。两法的参数相对改变量最大相差 0.38 个百分点。老龄段原始 RMSE 117.27，标准化残差平方和 1025.32，后者在两种方法下均有上升。一步法主要节约计算。285 单站入口与一步试验给出相同参数，默认迭代入口月表与 a03cd794 版本逐字节一致。

## 用原模型连续跑 90 天

109.0-103.0 站，1962 年前 90 天，VCMAX25 基准 65.1264312。用交付版历史 ±10% 轨迹生成两个无噪声合成目标，每月四项为 AGB、BGB 日末均值和 GPP、NPP 累计值，标准差取绝对值的 1% 与 0.01 中较大者。沿用已在这些案例上开发的稳健拟合。目标已核对原始日表，用于评价方法，不能当作独立站点检验。

1. 共享一次原模型基准。快速模型在 ±15% 内用 Cauchy 损失迭代给出第一组候选。此处没有用上节的一步法。
2. 把候选写入完整运行配置并执行原模型。记基准到候选的原模型输出变化除以标准差为 v，目标减基准除以标准差为 u。把参数改变量乘以 (v·u)/(v·v)，乘数限制在 [0, 1.5]，参数仍受原搜索范围限制。响应接近零则回到基准。
3. 对修正值再执行一次原模型。从基准和实际跑过的候选中按标准化残差平方和最小选择。这个一维修正只用基准、第一候选和目标，无需知道真值。

| 已知变化 | 首次估计 | 修正后 | 原模型残差平方和，基准 → 首次 → 修正 | 两次回代耗时 |
|---|---:|---:|---:|---:|
| +10% | +11.06% | +9.93% | 2329.47 → 31.04 → 0.098 | 93.68 秒 |
| −10% | −11.43% | −9.53% | 1060.37 → 44.32 → 6.336 | 95.98 秒 |

两组均选中修正值。负向试验仍有一个观测项绝差达到 2.31 个设定标准差。含启动准备、共享基准和 4 次新轨迹的进程内部墙钟 420.17 秒，CPU 401.53 秒，峰值工作集约 11.1 GiB。基准含首次编译 224.08 秒，快速版预热 2.81 秒，两次快速拟合分别 0.52、0.18 秒。编译器曾提示代数简化达到迭代次数上限，基准 90 天的日末状态摘要和四项目标逐日与原交付记录相同。五条轨迹日活体碳余额绝差最大 1.95×10⁻¹³ g C m⁻²。没有做相同预算的纯物理优化对照，也未对真实观测站点执行多年参数回代。

### 来源和复算

Windows 单逻辑 CPU，ORCJAX，JAX 0.10.1 双精度，物理包 Git 树 6219279e75803ed1d36847771e56e18689a55001 与 055207b5 相同。复用 [delivery_capture 的初态和配置](DELIVERY_FEEDBACK.md)，1961 年末交付核对过的检查点，k17520 到 k21840，逐日调用 jax_orchidee/driver/orchestration.py 的 paper_1961_driver_restart_year_start_day_result 第 13228–13440 行和 paper_1961_driver_later_day_runtime_result 第 12386–12832 行。每次从相同完整状态开始。基准、气象、四个实际参数、日表和脚本摘要见 run.json。批量对照和回代使用 a03cd794 的 fast_assim.py，随后在原入口增加可选的 --one-step，保留原 solve。新结果位于主目录 outputs/research/monthly_coarse_graining/fast_return_v1。下列复算需已有 fast_assim_v1 和 delivery_20261217，缓存是否预热会影响计时。

```powershell
$Root = 'E:/ORCHIDEE-MAN-JAX'
$Base = "$Root/outputs/research/monthly_coarse_graining/fast_assim_v1"
$Out = "$Root/outputs/research/monthly_coarse_graining/repeat-$(Get-Date -Format yyyyMMdd-HHmmss)"
$Cache = Join-Path $env:TEMP 'orchidee-return-replay'
$M = 'research.monthly_coarse_graining'
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_assim" --baseline "$Base/285" --observations "$Base/panel_pair/285/fit.csv" --fit ALLOC_MIN RESIDENCE_TIME --prior 0.1 --one-step --output "$Out/fit285"
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_linear" --packs $Base --panel "$Base/panel_pair" --output "$Out/linear" --cpu 4 --repeats 4
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_return" --root $Root --packs $Base --output "$Out/physical" --cache $Cache --cpu 6 --observations "$Base/checks_final/dry110_cauchy.csv" "$Base/checks_final/dry90_cauchy.csv"
```
