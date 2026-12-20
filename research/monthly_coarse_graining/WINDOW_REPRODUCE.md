# 重算 29 站的时长对照

[预先写下的方案](WINDOW_PROTOCOL.md) · [训练资料准备](SCALE2_REPRODUCE.md) · [顺序和优化检查](window_fit.py) · [逐日读回](window_review.py)

## 工作树和共同输入

Windows PowerShell 7，Conda 环境 ORCJAX，Python 3.11.15，JAX 与 jaxlib 0.10.1，NumPy 2.4.6，Optax 0.2.8。主机为 i7-13700。每个进程只绑定一个逻辑核，数个独立作业并发。工作树必须是研究树。数据与结果根目录在 E 盘，读取器会核对分支、物理代码、包路径、源码、配置和标签。与主模型交付提交 `055207b5` 一致的物理树不作改动。

```powershell
Set-Location -LiteralPath 'C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX'
git rev-parse --show-toplevel
git branch --show-current
git rev-parse HEAD
git status --short --branch
git diff --stat
if ((git branch --show-current) -ne 'research/efficient-differentiable-hybrid' -or
    (git rev-parse HEAD:jax_orchidee) -ne '6219279e75803ed1d36847771e56e18689a55001') {throw 'wrong worktree'}
$root='E:/ORCHIDEE-MAN-JAX'
$b="$root/outputs/research/monthly_coarse_graining"
$p="$b/window29_3ab85a80"
$m='research.monthly_coarse_graining'
$t=Join-Path (Get-Location) 'tmp/window29'
$env:PYTHONUTF8='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT=$root
conda run -n ORCJAX python -B -c "import sys,jax_orchidee; print(sys.executable,jax_orchidee.__file__)"
```

以下相对路径都从 `$b` 起算。所用物理轨迹从 1962 年末 C108 重启，使用原六小时驱动和无闰日历。长短记录在 1963–1968 年逐值相同。训练来源及共同前缀在 `scaling_round2_dbca2c43/catalog/run.json` 中核验，摘要为 `785f91076007d76fe78678ecf19a6abd5626adff15b2ac3eee34387590ed298a`。训练只从原 32 个名额中 29 个已接纳站取数。长期评估使用[两份物理清单](SCALE2_LONG_RESULTS.md)，1987–2010 年只给原参数外推评分。

| 用途 | 起始收据或权重 |
|---|---|
| 共同条件预训练和归一化 | `shared_20261219/cohort/roots_pre` 第 1,460 步，权重 SHA-256 为 `260af5c1f08e09acbd3f9abbc718826f1f80e85f27a943a3778b0acf0777dd9c` |
| 逐次更新核对 | `v2_20261220/cohort/checked_control`，报告 SHA-256 为 `1be0a67487f735a5a8f71783e97f65cecf55a034072d1814a1184ffac6a40681` |
| 六年开发站及原七个训练站 | `compact_20261219/panel`，只用训练和开发划分 |
| 旧弱方向对照 | `scaling_round1_3fed736e/weak/checked_control` |

## 优先核对已有结果

从封存的预报独立重读逐日值、终态、每站评分和碳收支。新结果写到一次性目录。核对时 `run.json` 包含本次计时和提交号，比较科学字段及表格。以下命令不会启动训练或新的物理模拟。

```powershell
$out=Join-Path $t ('readback_'+[guid]::NewGuid().ToString('N'))
foreach ($mode in @('short','extended')) {
  conda run -n ORCJAX --no-capture-output python -B -u -m "$m.window_review" --root "$root" --cache "$out/cache" --cpu 6 --task core29 --mode $mode --output "$out/review/$mode"
  if ($LASTEXITCODE -ne 0) {throw 'daily readback'}
}
conda run -n ORCJAX --no-capture-output python -B -m "$m.scale_summary" --root "$root" --cache "$out/cache" --cpu 6 --scope core --output "$out/summary"
if ($LASTEXITCODE -ne 0) {throw 'comparison'}
conda run -n ORCJAX --no-capture-output python -B -m "$m.response_choices" --root "$root" --cache "$out/cache" --cpu 6 --scope core --output "$out/choices"
if ($LASTEXITCODE -ne 0) {throw 'three configurations'}
foreach ($rel in @('summary/scores.tsv','summary/paired.tsv','summary/sites.tsv','summary/annual.tsv','summary/weak.tsv','choices/choices.tsv','choices/counts.tsv','choices/terms.tsv')) {
  if ((Get-FileHash -LiteralPath "$out/$rel").Hash -ne (Get-FileHash -LiteralPath "$p/$rel").Hash) {throw $rel}
}
```

## 原始运行顺序

下列命令描述生成过程，只适用于尚未创建相应输出的新实验环境。程序拒绝覆盖。已有结果请用上面的读回步骤。原始入口与参数也逐次存放在各自的 `run.json` 的 `command` 中。收据摘要绑定本机路径、耗时和提交，重算不会自动成为旧收据认可的新输入。重新做研究应另建实验结果版本，保留原依赖链。

```powershell
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.window_fit" --root "$root" --cache "$t/fit_short" --mode short --cpu 10 --output "$p/fit/short"
if ($LASTEXITCODE -ne 0) {throw 'baseline'}
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.window_fit" --root "$root" --cache "$t/fit_extended" --mode extended --cpu 12 --output "$p/fit/extended" --short "$p/fit/short"
if ($LASTEXITCODE -ne 0) {throw 'extension'}
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.window_weights" --root "$root" --cache "$t/weights" --cpu 6 --output "$p/loss_scales"
if ($LASTEXITCODE -ne 0) {throw 'loss coefficients'}
foreach ($mode in @('short','extended')) {
  $cpu=if ($mode -eq 'short') {6} else {12}
  $common=@('--root',$root,'--cpu',$cpu,'--cache',"$t/evaluate$cpu")
  foreach ($stage in @('validation','long','review','weak')) {
    $mod=@{validation='window_assess';long='window_long';review='window_review';weak='window_weak'}[$stage]
    $extra=if ($stage -eq 'review') {@('--task','core29','--mode',$mode)} else {@('--fit',"$p/fit/$mode")}
    conda run -n ORCJAX --no-capture-output python -B -u -m "$m.$mod" @common @extra --output "$p/$stage/$mode"
    if ($LASTEXITCODE -ne 0) {throw "$mode $stage"}
  }
}
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.window_weak" --root "$root" --cpu 12 --cache "$t/weakcompare" --checked-control "$b/scaling_round1_3fed736e/weak/checked_control" --short "$p/weak/short" --extended "$p/weak/extended" --output "$p/weak/compare"
if ($LASTEXITCODE -ne 0) {throw 'weak directions'}
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.scale_summary" --root "$root" --cache "$t/reduce" --cpu 12 --scope core --output "$p/summary"
if ($LASTEXITCODE -ne 0) {throw 'summary'}
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.response_choices" --root "$root" --cache "$t/choices12" --cpu 12 --scope core --output "$p/choices"
```

本机运行时，短组通过前十次更新和权重核对后便启动延长组。上面写成串行便于复算。只在完整 730 步校验后比较。长短训练均只在每条轨迹开始时读一次物理初态，每条样本完整求导。20 层 C3、器官日碳、根系规则、有符号训练和严格预测的边界见[时长方案](WINDOW_PROTOCOL.md)。

制图使用 py312 和 Matplotlib。图源保留在输出目录的 `source.csv`。PDF 文本检查与碰撞检查用本机 nature-figure 脚本，校验报告与图一起留存。

```powershell
$env:PYTHONPATH='C:/Users/admin/.codex/skills/nature-figure/scripts'
$env:MPLCONFIGDIR=Join-Path $t 'mpl'
conda run -n py312 --no-capture-output python -B -m "$m.window_figure" --summary "$p/summary" --sites 29 --output "$p/figures/window29_v2" --audit
```
