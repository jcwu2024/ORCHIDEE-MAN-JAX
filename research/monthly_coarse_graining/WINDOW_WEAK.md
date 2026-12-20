# 训练时段对照的七训练站弱方向诊断

沿用 [WINDOW_PROTOCOL.md](WINDOW_PROTOCOL.md) 的短/延长训练设计与
[原弱方向方案](WEAK_DIRECTIONS_PLAN.md) 的固定评估口径。原 8 个补采
训练名额中的七站各自主预测 13 臂，另保留第八站原物理失败。
两模型各用第 730 步最终权重，所有预测均从 1962 年末原始初态
连续积分至 1968 年末。即使延长训练记录覆盖 24 年，也只用已经
冻结的六年物理干预目标。训练的八个长站和弱方向诊断的七站均在
原训练区，未使用确认、测试或独立检验站的数据。

`window_weak` 先由 `window_fit.verify_fit` 核对完整的训练收据、原
训练名册与起点、普通五臂日程、每站训练年份和源码，再调用原
`rooted_assess.Rooted` 及有符号日碳预测入口。两个入口逐臂均独立
预报，保留物理/模型失败、有效性、闭合和负 GPP 日。每站全部预测
后才读取 Teacher 响应。复用 `weak_directions` 的计算和审计函数，
六年预报、原 78 维两窗有限割线、独立固定 ARJV 四方向、联动
ARJV 与慢组三参、六碳量、原基准尺度和符号阈值保持一致。

## 复算

从研究工作树根目录执行。新结果路径需不存在，CPU 按实际可用
单逻辑核指定。训练权重放在本轮 `fit/<mode>`。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$base = "$root/outputs/research/monthly_coarse_graining"
$round = "$base/window29_3ab85a80"
$old = "$base/scaling_round1_3fed736e/weak/checked_control"
$cache = Join-Path (Get-Location) 'tmp/window29/weak'
$env:PJRT_NPROC = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:JAX_ENABLE_X64 = $env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT = $root
$m = 'research.monthly_coarse_graining.window_weak'
conda run -n ORCJAX python -B -c "import sys,jax_orchidee as j; print(sys.executable,j.__file__)"
$cli = @('--root',$root,'--cache',$cache,'--cpu','10')
foreach ($name in @('short','extended')) {
    conda run -n ORCJAX --no-capture-output python -B -m $m @cli --fit "$round/fit/$name" --output "$round/weak/$name"
    if ($LASTEXITCODE -ne 0) { throw "window weak $name" }
}
conda run -n ORCJAX --no-capture-output python -B -m $m @cli --checked-control $old --short "$round/weak/short" --extended "$round/weak/extended" --output "$round/weak/compare"
```

默认使用原 `compact_20261219` 和 `shared_20261219/directions`。
可用 `--compact`、`--directions` 指定相同收据对应的位置。比较
只读回三个评估目录，按原物理数据和参数干预身份复算指标，不
追加科学积分。

每份评估的 `run.json` 包含两个入口的所有日轨迹摘要、终态摘要、
逐臂失败、站级响应、`training/site_years`、`summary`，以及独立
`complete.json`。按此前相同的归档格式保存六碳量原始物理和预测
日值、两窗的原观察向量、sigma、割线和矩阵。初末状态及日期不因
窗口训练长度变化。

比较输出中的 `short_repeatability` 逐站逐臂核对历史
`checked_control` 与 `short` 的严格和有符号入口，保持原最大
绝对差 1e-8、离散量及零/负 GPP 日一致的门限。
`short_control_passed` 仅在两个入口各 91 项匹配时为真。
`short_vs_history` 独立报告短组与历史控制的方向误差差异，
`extended_vs_short` 为本轮训练时段效应的直接对照。
每一对的 `report/<入口>/windows/<窗>/<方向>` 记录各模型所有
可用站的 `all_available`、共同可用站的 `pair_common`，以及
`pair_changes` 中逐站中心误差差、严格误差增加及有效反号损失。
`before` 和 `after` 对应该对的 `reference` 和 `candidate`，
中心误差差值为后者减前者。单臂有效性下降另记
`arm_losses`，保留原失败及完整分母。两个入口均报告，比较
所有目录的收据/数组及物理摘要后才落盘。
