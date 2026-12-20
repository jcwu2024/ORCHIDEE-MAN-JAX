# 第一轮七训练站弱方向诊断

[冻结方案](WEAK_DIRECTIONS_PLAN.md) · [原七站响应方法](TRAINING_SECANTS.md)

## 历史研发对照

`checked_control` 第 730 步在 7 个原补采训练站的 91 个六年臂上
均通过原非负日 GPP 入口，也全部通过已有有符号日碳入口。
第八站仍保留原物理失败。两个入口 91/91 臂的日量、终态及离散量
全部符合原 1e-8 容差，最大绝对差 4.093e-12，均无负 GPP 日。
两个入口分别与 V2 原普通五臂 35/35 条轨迹数值一致。
逐站响应归档也已完成独立读回，78 维割线、各期观察、六碳量响应
和原配套几何指标可复算。

下表为严格入口的权重对照预备结果。按站计算 78 维中心半差误差
（乘以 h 后的加权 L2）与中心相对 L2，然后取七站中位。
方向符合率汇总六碳量中 Teacher 半差至少为基准 RMS 尺度（含下限）
1% 的条目。后窗由原六年自由运行的后三年构成。
新两个成对训练权重的结果将在其完成后共同复核。

| 方向 | 前三年半差 L2 | 后三年半差 L2 | 前/后相对 L2 | 前/后符合率 |
| --- | ---: | ---: | ---: | --- |
| VCMAX 固定 ARJV | 5.697 | 6.117 | .300/.258 | 42/42, 41/41 |
| 呼吸斜率 | 2.425 | 4.673 | .706/.932 | 25/27, 28/28 |
| 分配 | 0.352 | 3.755 | .935/1.018 | 8/8, 10/11 |
| 驻留时间 | 0.158 | 3.128 | .961/.903 | 8/8, 15/15 |
| VCMAX 联动 ARJV | 7.695 | 15.560 | .456/.528 | 40/40, 36/36 |
| 慢三参组合 | 1.578 | 6.709 | .707/.954 | 28/30, 30/30 |

历史对照执行 HEAD `baef65b1d36c2c746025aad1ad673d467e96e1ef`，
`weak_directions.py` 源摘要
`c171c6ef87a03b498a176c432126be3c463c33288c4ce43a1fdc9f776ef62709`。
原 `roots_pre` 第 1460 步（摘要 `260af5c1…`）和普通标签训练
路径保留。原模型历史训练收据包含 20 轮普通预训练、10 轮普通联合训练，
各 2,900 与 1,450 个普通样本，未使用额外方向。
本轮预备评估花费 115.02 核秒、130.32 墙秒，峰值 673.05 MiB。
完整目录为 380 个文件、111,080,421 字节，报告 SHA-256
`94dfe0ec21ec442b0cde5b13730b435f7f438102dd857f496da9caa38a8209ee`。

## 复算命令

在研究工作树执行，使用新的输出目录。原报告位于
`outputs/research/monthly_coarse_graining/scaling_round1_3fed736e/weak/`，
以下命令不修改其输入。先核对研究树与环境。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$base = "$root/outputs/research/monthly_coarse_graining"
$x = "$base/shared_20261219"
$v = "$base/v2_20261220"
$round = "$base/scaling_round1_3fed736e"
$fresh = "$round/weak-repeat-$(Get-Date -Format yyyyMMdd-HHmmss)"
$cache = Join-Path (Get-Location) 'tmp/scale1/weak/cache'
$m = 'research.monthly_coarse_graining'
$env:PJRT_NPROC = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:JAX_ENABLE_X64 = $env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT = $root
conda run -n ORCJAX python -B -c "import sys,jax_orchidee as j; print(sys.executable,j.__file__)"
$cli = @('--root',$root,'--cache',$cache,'--compact',"$base/compact_20261219",'--directions',"$x/directions",'--pretrained',"$x/cohort/roots_pre",'--cpu','10')
conda run -n ORCJAX --no-capture-output python -B -m "$m.weak_directions" @cli --candidate checked_control --fit "$v/cohort/checked_control" --baseline-strict "$v/train/checked_control" --baseline-signed "$v/signed_audit/checked_control" --output "$fresh/checked_control"
if ($LASTEXITCODE -ne 0) { throw 'checked_control' }
foreach ($name in @('pair_zero','pair_delta')) {
    conda run -n ORCJAX --no-capture-output python -B -m "$m.weak_directions" @cli --candidate $name --fit "$round/cohort/$name" --output "$fresh/$name"
    if ($LASTEXITCODE -ne 0) { throw "weak directions $name" }
}
conda run -n ORCJAX --no-capture-output python -B -m "$m.weak_directions_compare" --root $root --cache $cache --cpu 10 --checked-control "$fresh/checked_control" --pair-zero "$fresh/pair_zero" --pair-delta "$fresh/pair_delta" --output "$fresh/compare"
```

`weak_directions/run.json` 包含每个站、每个臂的严格与有符号
入口状态、配置、误差、有效性检查和历史重复性审计。每条通过
检查的轨迹保存日输出与终态的 NPZ 摘要。每站每个入口
`*-response.npz` 另存原物理和预测的每日六碳量、两个窗的 78 维
观察向量、sigma、有限割线和响应矩阵。失败臂不含预测数组，
失败原因保留在该臂状态。两条入口同时成功的完整轨迹在运行时
执行全字段数值对照。

`weak_directions_compare/run.json` 绑定三个输入报告的摘要，
复读完整数组重算响应指标、检查相同物理参考后，按入口、时间窗、
方向提供本候选全部可用站、三候选共同可用站、两个成对候选共同
可用站的统计。各项报告极值及站名。逐站精确误差增加记录
`pair_changes/deterioration`，方向退化和有效性丢失另有对应字段。
本工具不进行任何新积分或训练。
