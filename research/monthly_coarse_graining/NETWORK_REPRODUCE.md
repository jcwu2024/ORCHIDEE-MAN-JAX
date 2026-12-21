# 四种网络、站点规模、重复训练与导数核验的复算

[29 站起点](WINDOW_REPRODUCE.md) · [样本规模](SCALE_BASE_PROTOCOL.md) · [加宽](CAPACITY_PROTOCOL.md) · [日内注意力与快慢记忆](ARCHITECTURE_PROTOCOL.md) · [三配置判读](RESPONSE_CHOICES_PLAN.md) · [随机种子](SEED_PROTOCOL.md) · [导数](FORECAST_PROTOCOL.md) · [按观测追溯误选](SEED_CHANNELS.md)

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
$ch="$b/channel_audit_1769d005"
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
Test-OrchideeEvidence seed_channels "$ch/summary" -Core 20
```

- `$g/summary` 的资源和配对表覆盖 10 个原结构末步，包含 `$p` 下已有的两组。其余三类的各自对照覆盖 7 个末步和相应的原网络。不要把同一原网络的重复列示累计为多次训练。
- `$n/summary` 的 `overview.tsv`、`decisions.tsv`、`learning.tsv`、`endpoints.tsv` 汇总 31 个联合末步的成本、配对判据、训练过程与长期终点。学习曲线为轮内每条轨迹在当时权重下的训练损失平均值。末步权重不由曲线选择。
- `$z/summary` 汇集 4 类 × 2 种站数 × 3 个种子。逐种子的站点配对、三次先站内平均再作差、缺项和去掉单站后的变化，见 `repeat_pairs.tsv`、`repeat_sites.tsv` 与 `repeat_robust.tsv`。其中种子 17 的八个末步来自前一批，未重新训练。
- `$fp/summary` 中 `sites.tsv`、`arms.tsv` 记录可用性，`differences.tsv` 记录中心差分和开关变化，`timings.tsv` 是分阶段计时。`errors.tsv` 对照有限变化与一阶近似，`choices.tsv` 和 `counts.tsv` 记录按不同起点残差选择的结果。候选包含真值。选定后用原物理同次连续模拟的后三年判读，无新物理积分。
- `$ch/summary` 将相同选择的代价差按 GPP、自养呼吸、AGB 和 BGB 分开。原始权重不变，逐次核对封存的 `choices.tsv` 和 `terms.tsv`。

### 只看联合训练期间是否仍有改进

[训练记录读回](training_curves.py)在已知原 29 站结果后增加，作为解释性统计，不影响评分和选步。只读 24 个六年普通组的更新记录，每次在训练当时的权重下记录损失。每个站内对五种参数配置等权，分别报告原 29 站、新增 29 站、全部站点和按 10° 空间块先作均值再等权的结果。每轮全体站的平均损失与重复训练主表核对。分开看前五个碳目标和后十个水热、根系目标，并列出每轮更新时梯度范数超过 1 的次数。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.training_curves" --summary "$z/summary" --output "$out/training_curves.tsv"
if ($LASTEXITCODE -ne 0) {throw 'training history'}
if ((Get-FileHash -LiteralPath "$out/training_curves.tsv").Hash -ne (Get-FileHash -LiteralPath "$z/training_curves.tsv").Hash) {throw "changed training history"}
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

## 重算计算成本

逐进程清单按运行报告去重。先独立读取 29 站、样本量、加宽、两种新架构及汇总的五个目录，包含已在[时长试验](WINDOW_RESULTS.md)中记录的 14 个进程。再把随机种子、技术复算、梯度、[按观测拆分](SEED_CHANNELS.md)与此前已报告过的[日内耗水核查](INTRADAY_RESULTS.md)单独汇总。下列命令把新表放在临时目录，原结果分别存于 `network_costs_2f547de4/all` 和 `network_costs_2f547de4/supplement`。记录的是研究任务本身的开销。核验脚本、编写程序及等候时间另计。

**29 站的八份新种子联合训练曾因应用退出中断。** 按[恢复核验与附账](SEED_RECOVERY.md)读回完整链。原始汇总中这八份的联合 CPU 时间仅覆盖续段。累计费用应再加八份中断前已保存的时间，不能再加原有更新步数。其他进程照旧。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.network_receipts" --root "$root" --scope all --output "$out/all"
if ($LASTEXITCODE -ne 0) {throw 'first ledger'}
$env:PYTHONPATH=(Get-Location).Path
@'
from pathlib import Path
import csv,json,sys
import psutil
psutil.Process().cpu_affinity([16])
from research.monthly_coarse_graining import network_receipts as cost
base=Path(sys.argv[1])/cost.BASE
dest=Path(sys.argv[2])/"supplement"
refs=dest.parent/"all"/"records.tsv"
old=json.loads((refs.parent/"inventory.json").read_bytes())
cost.validate(cost.digest(refs)==old["records_sha256"] and old["scope"]=="all","altered original ledger")
with refs.open(newline="",encoding="utf8") as stream:
    history=list(csv.DictReader(stream,delimiter="\t"))
rows=[]
groups={}
for name,n in [("seed_d83a828f",73),("seed_numeric_c01c919a",2),("forecast_c5bbd43a",5),("intraday_3c2e5191",2),("channel_audit_1769d005",1)]:
    batch,groups[name]=cost.inventory(base,name)
    cost.validate(len(batch)==n,"unexpected process count in "+name)
    rows.extend(batch)
cost.validate(len({r["report"] for r in history+rows})==len(rows)+len(history),"repeat charge")
first=min(r["estimated_start_s"] for r in rows)
last=max(r["end_s"] for r in rows)
for r in rows:
    del r["estimated_start_s"],r["end_s"]
dest.mkdir(parents=True,exist_ok=False)
table=dest/"records.tsv"
with table.open("x",encoding="utf8",newline="") as stream:
    w=csv.DictWriter(stream,fieldnames=list(history[0]),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
summary=dict(groups=groups,base_ledger=cost.digest(refs),records_sha256=cost.digest(table),source=cost.digest(Path(cost.__file__)),approx_span_s=last-first)
(dest/"inventory.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8",newline="\n")
print(summary)
'@ | Set-Content -LiteralPath "$out/supplement.py" -Encoding utf8NoBOM
conda run -n ORCJAX --no-capture-output python -B "$out/supplement.py" "$root" "$out"
if ($LASTEXITCODE -ne 0) {throw 'additional ledger'}
foreach ($group in @('all','supplement')) {
  $prior="$b/network_costs_2f547de4/$group/records.tsv"
  if ((Get-FileHash -LiteralPath "$out/$group/records.tsv").Hash -ne (Get-FileHash -LiteralPath $prior).Hash) {throw $group}
}
```

表中的结束时间取自本机封存文件的修改时间。原目录如经搬迁或还原，文件时间戳、磁盘占用或文件数可能改变，应单独比较每项报告的摘要和计时。完整训练成本另按各组合的预训练与联合进程相加，包括原 29 站复用的历史预训练。

## 重绘图表

在同一工作树用 py312 与 Matplotlib 重绘到临时目录。可用下列命令检查图源 CSV。生成矢量 PDF、SVG、600 dpi PNG 和 TIFF，记录对齐核查。正式版还用 nature-figure 的 `validate_figure.py`、`audit_pdf_text.py --min-pt 5` 与 `audit_figure_collisions.py` 检查源码、文字及重叠。PDF 碰撞记录、对齐检查与原始图源在各图目录下。

```powershell
$env:PYTHONPATH='C:/Users/admin/.codex/skills/nature-figure/scripts'
$env:MPLCONFIGDIR=Join-Path $out 'mpl'
function Test-OrchideePlot {
  param([string]$Name, [string]$Base, [string]$Figure, [string[]]$Extra=@())
  $folder="$out/figures/$Figure"
  conda run -n py312 --no-capture-output python -B -m "$m.$Name" --summary "$Base/summary" --output "$folder" --audit @Extra
  if ($LASTEXITCODE -ne 0) {throw $Name}
  if ((Get-FileHash -LiteralPath "$folder/source.csv").Hash -ne (Get-FileHash -LiteralPath "$Base/figures/$Figure/source.csv").Hash) {throw $Figure}
}
Test-OrchideePlot window_figure $g window58 @('--sites','58')
Test-OrchideePlot scale_figure $g scale
Test-OrchideePlot network_figure $n network
Test-OrchideePlot seed_figure $z strict @('--backend','strict')
Test-OrchideePlot seed_figure $z signed @('--backend','signed')
Test-OrchideePlot forecast_figure $fp choices
```

## 汇总曾在读取长期组名单时中止

`b2618b71` 的日内注意力汇总入口第一次运行在读取第一个长期组时触发 `AttributeError`，未生成正式汇总或配置选择表。原程序把 `LONG_TASKS` 当作 `architecture_assess` 的模块属性。预测入口实际从 `capacity_assess` 读取该名单。已保存命令、错误栈和退出状态至 `architecture_readback_failure_b2618b71/first_attempt.json`，SHA-256 为 `753c665486ffca497032c639d7ae99944fda01b789cf9fa8e9c4420a6c34d2bf`。进程在写入计时前退出，无法恢复 CPU 秒。按启动和收回时间，经过时间保守上界为 910 秒。它不在成功进程费用内。

修复提交 `a25924b5d3de0386b7d3ed62433c6c0062ddad44` 只改动汇总和对应测试。直接引用预测入口使用的名单，核对 29 站长短组、58 站长短组及 58 站等处理量组均须回读单方向干预，两个小组保持原范围。复现故障的回归项先失败，修复后通过。训练、预测、各指标公式、权重和已封存的原始数据都没有变化。复算时请使用含修复的研究树。

## 轻量回归

研究树 `a25924b5d3de0386b7d3ed62433c6c0062ddad44`。在[训练性能检查](SCALE2_REPRODUCE.md)的 49 个文件上加入本轮的 47 个文件，合计 485 项通过。逻辑核 20，进程 CPU 285.594 秒，pytest 计时 286.21 秒，峰值工作集 3,903.25 MiB。94 个新增或修改的 Python 文件均通过 Ruff 检查与格式核对。测试覆盖程序和合成反例，站点预测质量另看实测。

```powershell
$tmp=Join-Path $t "suite_reporting20"
$extra=@(git diff --name-only 3ab85a80..a25924b5 -- 'tests/test_monthly_*.py')
$files=@(git diff --name-only 3ab85a80..a25924b5 -- 'tests/test_monthly_*.py' 'research/monthly_coarse_graining/*.py')
if ($LASTEXITCODE -ne 0 -or $extra.Count -ne 47) {throw "missing test files"}
conda run -n py312 ruff check @files
if ($LASTEXITCODE -ne 0){throw "lint"}
conda run -n py312 ruff format --check @files
if ($LASTEXITCODE -ne 0){throw "format"}
$env:TMP=(New-Item -ItemType Directory -Force -Path "$tmp/pytest").FullName
$env:TEMP=$env:TMP
$env:JAX_COMPILATION_CACHE_DIR=Join-Path $tmp "tests"
$testNames = @(
  'check_order', 'expand_roster', 'expand_teacher', 'independent_response'
  'long_analyze', 'long_panel', 'long_shared', 'negative_gpp'
  'pilot_review', 'process_fit', 'projection_review', 'response_pair'
  'response_review', 'response_summary', 'response_timing', 'rooted_error_budget'
  'rooted_span', 'rooted', 'scaling_cohort', 'scaling_figure'
  'shared_fit', 'shared_score', 'signed_audit', 'signed_rooted'
  'timing_figure', 'weak_directions_compare', 'weak_directions', 'scale2_cases'
  'scale2_long', 'scale2_roster', 'scale2_teacher', 'training_budget'
  'training_catalog', 'training_data', 'training_figure', 'training_mixed'
  'training_parallel', 'training_probe', 'training_replay', 'training_review'
  'training_stream', 'scale2_heat_check', 'training_throughput', 'long_fit'
  'long_labels', 'compact_heat', 'projection_fit', 'daily_boundary'
  'shared_gradient'
)
$testPaths = $testNames | ForEach-Object { "tests/test_monthly_$_.py" }
$testPaths=@((@($testPaths)+$extra) | Sort-Object -Unique)
Write-Output "$($testPaths.Count) test files"
conda run -n ORCJAX --no-capture-output python -B -c "import time,psutil; p=psutil.Process();p.cpu_affinity([20]);t=time.process_time();import pytest,sys;status=pytest.main(sys.argv[1:]);print('CPU',time.process_time()-t,'Peak MiB',p.memory_info().peak_wset/2**20);sys.exit(status)" -q -o cache_dir=$tmp/pytest_cache @testPaths
if ($LASTEXITCODE -ne 0){throw "regression"}
```

## 从三次重复的开发预报提取所有变化量

[六年干预方向表](SEED_SIGNALS.tsv)直接摘录开发预报中各站两种配置相对原配置的变化。累计通量用 g C m⁻²，期末 AGB 和 BGB 用 Mg 干物质 ha⁻¹。每个有效站保留两种联合干预和六个量，不删弱信号。反号计数只在超过或等于门槛时使用。同一站同一入口的三个配置都成功才取，失败另见[状态表](SEED_STATUS.tsv)。先运行本文首段环境准备。已有 `seed_d83a828f/summary` 后，可在新文件中直接复核每份预报、逐项变化方向和总数。完整复算时，临时的 `$t` 目录如果不存在，先创建。

```powershell
$z="$b/seed_d83a828f"
New-Item -ItemType Directory -Path $t -Force | Out-Null
$outfile=Join-Path $t ('signals_'+[guid]::NewGuid().ToString('N')+'.tsv')
@'
import csv, hashlib, json, sys
from pathlib import Path

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):
    return json.loads(path.read_bytes())
def tsv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

source, destination = map(Path, sys.argv[1:])
seal = load(source / "complete.json")
for key in ("run", "overview", "status"):
    assert seal[key] == sha(source / ("run.json" if key == "run" else key + ".tsv"))
summary = load(source / "run.json")
assert summary["scope"] == "all"
records = {}
for folder, sig in summary["proof"].items():
    folder = Path(folder)
    if "validation" not in folder.parts:
        continue
    assert sig == sha(folder / "run.json") == load(folder / "complete.json")["run"]
    report = load(folder / "run.json")
    key = report["fit"]["report"]
    assert key not in records
    records[key] = report["sites"]
limits = {(r["model"], r["backend"], r["site"]):r["status"] for r in tsv(source / "status.tsv")}
assert len(records) == 24 and len(limits) == 384
rows = []
for r in tsv(source / "overview.tsv"):
    model = "_".join(r[k] for k in ("family","task","seed"))
    backend = r["backend"]
    selected = records[r["joint_report"]]
    n = right = complete = 0
    for site, data in selected.items():
        part = data[backend]
        assert limits.pop((model,backend,site)) == part["status"]
        if part["status"] != "ok":
            continue
        complete += 1
        for arm, signals in part["score"]["signals"].items():
            for name, v in signals.items():
                active = abs(v["physical"]) >= v["threshold"]
                same = v["physical"] * v["predicted"] > 0
                assert active == v["informative"] and (not active or same == v["same_direction"])
                n += active
                right += active and same
                rows.append(dict(model=model, backend=backend, site=site, arm=arm, variable=name, **v))
    assert (complete,n,right) == tuple(int(r[k]) for k in ("development_n","eligible_signs","right_signs"))
assert not limits and len(rows) == 12 * sum(int(r["development_n"]) for r in tsv(source / "overview.tsv"))
with destination.open("x", encoding="utf8", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), sha(destination))
'@ | conda run -n ORCJAX --no-capture-output python -B - "$z/summary" "$outfile"
if ($LASTEXITCODE -ne 0){throw "signals"}
if ((Get-FileHash -LiteralPath "$outfile").Hash -ne (Get-FileHash -LiteralPath "$z/signals.tsv").Hash) {throw "changed signals"}
```
