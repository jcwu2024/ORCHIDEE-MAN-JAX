# 四种网络、站点规模、重复训练与导数核验的复算

[29 站起点](WINDOW_REPRODUCE.md) · [样本规模](SCALE_BASE_PROTOCOL.md) · [加宽](CAPACITY_PROTOCOL.md) · [日内注意力与快慢记忆](ARCHITECTURE_PROTOCOL.md) · [三配置判读](RESPONSE_CHOICES_PLAN.md) · [随机种子](SEED_PROTOCOL.md) · [导数](FORECAST_PROTOCOL.md)

## 只复核已有数值

在 Windows PowerShell 7 进入研究工作树。数据根目录与研究代码路径分开。沿用 ORCJAX 的 Python 3.11.15、JAX 与 jaxlib 0.10.1、NumPy 2.4.6、Optax 0.2.8，i7-13700，双精度。以下核对依赖本机已封存的输入、权重、逐日预报、验证报告和导数，Git 本身只保存实现、协议及小型证据表。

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

下列函数在临时目录从已有证据重建每组科学表，核对旧表、新表及各自的摘要。每次重算使用新的进程号、计时及提交号，故分别校验两份 `run.json`，只要求表格逐字节相同。各项独立从原记录读入，上游重建结果不用于替换下游的原始输入。导数读回与测量使用同一逻辑核。运行前检查该核空闲。

```powershell
$out=Join-Path $t ('reconcile_'+[guid]::NewGuid().ToString('N'))
$g="$b/scale_base_a58df547"
$h="$b/capacity_8d512934"
$a="$b/architecture_526334f9"
$n="$b/network_comparison_2add5858"
$z="$b/seed_d83a828f"
$fp="$b/forecast_c5bbd43a"
$forecastCpu=(Get-Content -Raw -LiteralPath "$fp/model/m48/run.json" | ConvertFrom-Json -AsHashtable).cpu
function Test-OrchideeEvidence {
  param([string]$Module,[string]$Original,[string[]]$Extra=@(),[int]$Core=16)
  $result=Join-Path $out ([IO.Path]::GetRelativePath($b,$Original))
  conda run -n ORCJAX --no-capture-output python -B -u -m "$m.$Module" --root "$root" --cache "$out/cache" --cpu $Core --output "$result" @Extra
  if ($LASTEXITCODE -ne 0) {throw "failed to recalculate $Module"}
  $expected=Get-Content -Raw -LiteralPath "$Original/complete.json" | ConvertFrom-Json -AsHashtable
  $actual=Get-Content -Raw -LiteralPath "$result/complete.json" | ConvertFrom-Json -AsHashtable
  if ((Compare-Object @($expected.Keys) @($actual.Keys))) {throw "changed table list in $Module"}
  foreach ($name in $expected.Keys) {
    $file=if ($name -eq 'run') {'run.json'} else {"$name.tsv"}
    if ($expected[$name] -ne (Get-FileHash -LiteralPath "$Original/$file").Hash -or
        $actual[$name] -ne (Get-FileHash -LiteralPath "$result/$file").Hash -or
        ($name -ne 'run' -and $expected[$name] -ne $actual[$name])) {throw "$Module $file"}
  }
  Write-Output "Checked $Original"
}
Test-OrchideeEvidence scale_summary "$g/summary" @('--scope','all')
Test-OrchideeEvidence response_choices "$g/choices" @('--scope','all')
Test-OrchideeEvidence capacity_summary "$h/summary" @('--scope','all')
Test-OrchideeEvidence response_choices "$h/choices" @('--scope','wide')
foreach ($family in @('attention','timescale')) {
  Test-OrchideeEvidence architecture_summary "$a/$family/summary" @('--variant',$family,'--scope','all')
  Test-OrchideeEvidence architecture_choices "$a/$family/choices" @('--variant',$family)
}
Test-OrchideeEvidence network_comparison "$n/summary"
Test-OrchideeEvidence seed_summary "$z/summary" @('--scope','all')
Test-OrchideeEvidence forecast_summary "$fp/summary" -Core $forecastCpu
```

- `$g/summary` 的资源和配对表覆盖 10 个原结构末步，包含 `$p` 下已有的两组。其余三类的各自对照覆盖 7 个末步和相应的原网络。不要把同一原网络的重复列示累计为多次训练。
- `$n/summary` 的 `overview.tsv`、`decisions.tsv`、`learning.tsv`、`endpoints.tsv` 汇总 31 个联合末步的成本、配对判据、训练过程与长期终点。学习曲线为轮内每条轨迹在当时权重下的训练损失平均值。末步权重不由曲线选择。
- `$z/summary` 汇集 4 类 × 2 种站数 × 3 个种子。逐种子的站点配对、三次先站内平均再作差、缺项和去掉单站后的变化，见 `repeat_pairs.tsv`、`repeat_sites.tsv` 与 `repeat_robust.tsv`。其中种子 17 的八个末步来自前一批，未重新训练。
- `$fp/summary` 中 `sites.tsv`、`arms.tsv` 记录可用性，`differences.tsv` 记录中心差分和开关变化，`timings.tsv` 是分阶段计时。`errors.tsv` 对照有限变化与一阶近似，`choices.tsv` 和 `counts.tsv` 记录按不同起点残差选择的结果。候选包含真值。选定后用原物理同次连续模拟的后三年判读，无新物理积分。

### 只看联合训练期间是否仍有改进

[训练记录读回](training_curves.py)在已知原 29 站结果后增加，作为解释性统计，不影响评分和选步。只读 24 个六年普通组的更新记录，每次在训练当时的权重下记录损失。每个站内对五种参数配置等权，分别报告原 29 站、新增 29 站、全部站点和按 10° 空间块先作均值再等权的结果。每轮全体站的平均损失与重复训练主表核对。分开看前五个碳目标和后十个水热、根系目标，并列出每轮更新时梯度范数超过 1 的次数。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.training_curves" --summary "$z/summary" --output "$out/training_curves.tsv"
if ($LASTEXITCODE -ne 0) {throw 'training history'}
```

完整保留十轮。比较最后两轮与第七、第八轮的平均损失，减少只看一轮起伏的影响。该变化不能说明在新站必然获益，也不能用作延长某个结构的独立依据。归一化仅在本组拟合，跨规模的辅助损失值须谨慎比较。每轮计时只包括记录内的更新部分，完整的进程费用另计。

## 追溯每个作业

初态均来自 C108 对应站的 1962 年末，保留六小时驱动、无闰日历、半小时 C3 与逐日活体碳。六年五组与 8 站前 24 年五组从 `scaling_round2_dbca2c43/catalog` 读入，29 与 58 站清单来自 `scaling_round1_3fed736e/cohorts`。开发及额外单方向教师来自 `compact_20261219/panel` 的原划分与[既有干预](PANEL_DIRECTIONS.md)。长期原配置参考见[长期教师清单](SCALE2_LONG_RESULTS.md)。1987–2010 年仅用于从 1963 年初态连续推进后的评分。测试、独立确认和其余预留空间块不参与。

| 先后 | 入口及运行条件 |
|---|---|
| 数值对照 | `capacity_probe` 的 `--memory 48`、`96`，`architecture_probe` 的 `--variant control`、`attention`、`timescale`。另用 `architecture_predict` 比对旧权重的预报。两类拟合入口分别用 `--control` 或 `--variant control` 回放原 29 站两阶段各十步 |
| 原网络 | 原 29 站见[单独说明](WINDOW_REPRODUCE.md)。其余从 `scale_base_fit` 开始，逐组运行 `scale_base_assess`、`window_review`，主组另运行 `scale_base_weak` |
| 加宽、日内注意力、快慢记忆 | 分别用 `capacity_fit` 或 `architecture_fit --variant attention`、`architecture_fit --variant timescale`。评价用对应的 `_assess` 和 `_weak` 入口 |
| 重复训练 | 每种结构用 `seed_fit --task core29 --seed 17` 复核两个阶段各十步。通过后每个新种子分别执行 `seed_fit` 两阶段和 `seed_assess` 两项评价。技术复核目录 `seed_numeric_c01c919a` 与科学重复分开 |
| 梯度读回 | 四类均用 58 站普通六年种子 17 的联合末步。按 `m48`、`m96`、`attention`、`timescale` 分别执行 `forecast_run --family`，同一核串行，再用 `forecast_summary` 读回 |

每组只做一次 `--mode pre`。以其末步为 `--pretrained`，普通窗用 `--mode short`，有延长配对的组另用 `--mode extended`。独立预测一律从一次初态开始。所有种子 17 的组均评价 `--kind validation`。主组 `core29`、`expanded`、`matched` 另评 `long` 和单方向响应。重复种子 43、71 仅做前两种站数的六年窗、开发验证与长期外推。

以下示例从一个完整训练的记录提取入口、源版本和实际参数。它只显示命令。重算全套需另建实验版本，程序拒绝覆盖已有结果。临时编译缓存不属于科学证据。复算旧结果不能把任何新收据写回原目录。

```powershell
$folder="$g/fit/expanded/short"
$seal=Get-Content -Raw -LiteralPath "$folder/complete.json" | ConvertFrom-Json -AsHashtable
if ((Get-FileHash -LiteralPath "$folder/run.json").Hash -ne $seal.run) {throw 'changed receipt'}
$report=Get-Content -Raw -LiteralPath "$folder/run.json" | ConvertFrom-Json -AsHashtable
$report.git
$report.command
$report.checkpoints[[string]$report.completed]
```

成本按每个进程原始的 CPU 秒、经过秒、峰值工作集和核号列示。训练、汇总与参数求导分开。多个并行进程的经过秒不能直接相加作实际等待时间。预训练被长短两组共用时，单独训练一个模型的预算各自包含预训练，而计算研发总开销时只计一次。不同核和并发负载下的历史耗时不用于判断哪种架构求导更快。
