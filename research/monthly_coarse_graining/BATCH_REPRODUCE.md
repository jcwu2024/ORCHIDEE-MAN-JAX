# 追加训练和延长记录怎样复核

[研究入口](README.md) · [登记方案](BATCH_PROTOCOL.md) · [配对结果](BATCH_RESULTS.md) · [历史模型](NETWORK_REPRODUCE.md) · [集群实测](BATCH_RESOURCES.md) · [教师预算](BATCH_TEACHER_BUDGET.md)

## 工作树和材料

研究分支为 `research/efficient-differentiable-hybrid`，物理树为 `6219279e75803ed1d36847771e56e18689a55001`。本地 i7-13700，Windows，PowerShell 7。训练、评价和数值核对均在 ORCJAX，Python 3.11.15，JAX 与 jaxlib 0.10.1，NumPy 2.4.6，Optax 0.2.8，CPU 双精度。每个科学任务绑定单个逻辑核，进程间并行。图形和 Ruff 使用既有 py312。

本次数据根是 E 盘项目目录，研究工作树在另一个目录。以下命令使用已封存的运行目录，只写临时结果。原始气象、物理初态、[教师索引](SCALE2_CATALOG.md)、样本、全部预报和权重依赖本地资产。Git 保存小表、程序和校验依据，单独克隆无法复算。工作树中源文件和协议按字节核验，包括换行。原始回执见[本批数据说明](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/batch_581e58bf/README.md)，[7,089 份结果文件的清单](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/batch_581e58bf/files.tsv) SHA-256 为 `2b2141e469a95d8c4cd26d072f1a0b3b96a73e7d3fba1c5ca18cdd3763ca06a1`，未将清单自身和该说明计入。先核对实际解释器和模块位置。

```powershell
$ErrorActionPreference='Stop'
Set-Location -LiteralPath 'C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX'
git rev-parse --show-toplevel
git branch --show-current
git rev-parse HEAD
git status -sb
git diff --stat
git diff --cached --stat
if((git branch --show-current) -ne 'research/efficient-differentiable-hybrid' -or
   (git rev-parse HEAD:jax_orchidee) -ne '6219279e75803ed1d36847771e56e18689a55001'){throw 'wrong worktree'}
$root='E:/ORCHIDEE-MAN-JAX'
$ba="$root/outputs/research/monthly_coarse_graining/batch_581e58bf"
$m='research.monthly_coarse_graining'
$d='research/monthly_coarse_graining'
$ta=Join-Path (Get-Location) ('tmp/batch_replay_'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $ta | Out-Null
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT=$root
$env:RUFF_CACHE_DIR=Join-Path $ta 'ruff'
conda run -n ORCJAX --no-capture-output python -B -c "import sys,jax_orchidee; print(sys.executable,jax_orchidee.__file__)"
if($LASTEXITCODE -ne 0){throw 'runtime'}
```

## 复核已有预报，不启动训练

[首次读回](batch_review.py)逐份重开预报，复核时钟、日值、终态、原物理参考、碳闭合和签封。历史权重的凭据追溯至原两份汇总。每份新增权重与其训练、开发站预报和长期预报相互绑定。下列示例取其中一份重新查验。换用其他编号可逐份复核。不能把重建的检查计时当成原始计时。要复算正式统计，下一步始终使用原始 60 份检查凭据。

```powershell
$one='more/expanded/m48/17'
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.batch_review" --root "$root" --cache "$ta/cache" --cpu 18 --output "$ta/check" --cases $one
if($LASTEXITCODE -ne 0){throw 'raw prediction'}
$fields=@('key','protocol','physics','source','runtime','checkpoint','receipts','completed','examples','successful','development','temporal')
$original=Get-Content "$ba/review/$one/run.json" -Raw | ConvertFrom-Json -AsHashtable
$repeat=Get-Content "$ta/check/$one/run.json" -Raw | ConvertFrom-Json -AsHashtable
foreach($field in $fields){
  if(($original[$field]|ConvertTo-Json -Depth 50 -Compress) -cne ($repeat[$field]|ConvertTo-Json -Depth 50 -Compress)){throw $field}
}
```

[重新汇总](batch_summary.py)核对 60 个末步与其预报凭据，重新计算选择、训练和配对结果。再次核对每日与终态文件摘要、长期参考和尝试记录，且每个已中断的前段只补进程时间。主汇总依赖原有的逐日核查，不能单独替代它。[报告表](batch_report.py)再从汇总重建不同干预、证据来源和入口的统计，按原方法复核六个分量及末年生物量。下列代码会核验原表、重建表及两份运行记录。复算的进程计时、命令和提交号可以不同，数表必须逐字节相同。

```powershell
function Test-HybridBatchTables {
    param([string]$Stage)
    $folders=@("$ba/$Stage","$ta/$Stage")
    $receipts=foreach($path in $folders){
        $s=Get-Content -LiteralPath "$path/complete.json" -Raw | ConvertFrom-Json -AsHashtable
        if((Get-FileHash -LiteralPath "$path/run.json").Hash -ne $s.run){throw "run $path"}
        foreach($k in $s.Keys){
            if($k -ne 'run' -and (Get-FileHash -LiteralPath "$path/$k.tsv").Hash -ne $s[$k]){throw "$path $k"}
        }
        $s
    }
    if($receipts[0].Count -ne $receipts[1].Count){throw 'table count'}
    foreach($key in $receipts[0].Keys){
        if($key -ne 'run' -and $receipts[0][$key] -ne $receipts[1][$key]){throw "changed $key"}
    }
    Write-Host $Stage ($receipts[0].Count-1) 'tables match'
}
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.batch_summary" --root "$root" --cache "$ta/cache" --cpu 18 --output "$ta/summary" --review "$ba/review"
if($LASTEXITCODE -ne 0){throw 'summary'}
Test-HybridBatchTables 'summary'
conda run -n ORCJAX --no-capture-output python -B -u -m "$m.batch_report" --root "$root" --cache "$ta/cache" --cpu 18 --output "$ta/report" --summary "$ta/summary"
if($LASTEXITCODE -ne 0){throw 'report'}
Test-HybridBatchTables 'report'
```

## 原任务来自哪里

研究起点为 `581e58bf0df290096c66b86825df4658648619be`。在 `104716ea` 登记，并在当时工作树运行原始权重核对。`b076443d` 固定原始权重核对、训练和预测代码，`4eb318ee` 加入逐日复核和配对，`0ae4a3f6` 汇总，`7bb2ea3e` 分组读回。进程启动时分支还在增加报告和测试。作图程序起于 `00cb5988`，`9e3d3c94` 统一两入口轴范围和点距，补充库存诊断为 `d5617a71`，另一套核对程序为 `7d96d9a3`，误调分解为 `18e1394b`。23 份小表为 `cef2ecc5`。各次训练、预测和主汇总的 `run.json` 保存完整提交、实际模块、源文件摘要、CPU、输入和命令。各进程的全局 Git 提交可不同，影响数值的源码、配置和物理树必须逐项匹配。

| 阶段 | 程序与原始目录（相对本批结果根） | 复核要点 |
| --- | --- | --- |
| 起点 | [batch_parents](batch_parents.py) 的 `parents` | [24 组原件](BATCH_PARENTS.tsv)的联合训练末步与 Adam、预训练末步、原十轮与十五轮顺序 |
| 重放 | [batch_fit](batch_fit.py) 的 `control/<网络>/<模式>` | 固定种子 17，29 站短组从 5 至 10 步和 58 站长组从 0 至 5 步，逐项验算 |
| 正式训练 | 同程序的 `fit/<模式>/<规模>/<网络>/<种子>` | 两项试验合计 32 份，读取原训练数据，独立保存每次权重、优化器与完整历史 |
| 预报 | [batch_assess](batch_assess.py) 的 `validation` 和 `long`，后缀同训练 | 两份预报使用同一末步，各算严格和有符号日碳。失败保留原因，不补值 |
| 复核 | [batch_review](batch_review.py) 的 `review`，后缀同训练 | 原 24 份短组、4 份已有长组和新增 32 份。旧六年基准用 `short`，原长组为 `extended` 和种子 17 |
| 结果 | `summary` 与 `report` | 入表只读已核验材料，分开新增、历史、完整组和共同站，分别写出哈希 |

`core29` 是 29 站，`expanded` 是 58 站。网络依次为 `m48`、`m96`、`attention` 和 `timescale`。追加五轮用 `more`，两档站数，各用种子 17、43、71。换用八站 24 年的 `extended` 只用 58 站和种子 43、71。每个任务按同一网络和种子独立运行。

下列命令只打印原作业的命令、核号和提交，便于在现有材料上核查。命令是历史证据。程序会拒绝覆盖原结果，切勿对已封存或科学失败目录发起恢复。每次恢复都要证明技术中断、校验保存点和全部前缀，从原步数和优化器状态开始，单独保留原记录。历史短组中断和成本见[恢复记录](SEED_RECOVERY.md)。同一任务的编译、逐步计时已经计入进程总计。

```powershell
foreach($group in @('parents','control','fit','validation','long','review','summary','report')){
    Get-ChildItem -LiteralPath "$ba/$group" -Recurse -File -Filter 'run.json' | ForEach-Object {
        $r=Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json -AsHashtable
        [pscustomobject]@{Path=$_.FullName; Git=$r.git; CPU=$r.cpu; Args=($r.command -join ' ')}
    }
}
```

## 读表

- [学习曲线](batch_features.py)以样本为单位，各项碳和辅助损失在各自组内等权。29 站每轮最后一个样本单独更新。梯度裁剪率按更新次数算。`learning` 中追加组只列第 11–15 轮，前十轮取同一结构、同一规模、同一种子的 `short`。`loss_change` 对比第 8–10 与 13–15 轮等权均值。
- [配对](batch_compare.py)中 `pairs` 的 `n` 是共同站数，单个种子只有在全部站都完成时才有资格通过相应判据。`sites` 记录每个站的前后误差和去掉该站后的均值差。`robust` 先在每个站求三次训练的均值，缺任何一次就保留缺项。平均值不替代逐种子判决。`stocks` 同列末年绝对误差及带符号偏差。
- [三选一](batch_choices.py)中 `choices` 保留逐站选择，`terms` 分离起点和响应误差，`decisions` 统计可用数、共同数、增加与丢失，以及共同预报上的决策转移。并列时不赋予物理后果。`future_better` 指选定配置在已有物理模型的后窗优于不动参数。`future_improved` 比较训练方案先后两次选择的物理后果。
- [预报文件和费用](batch_evidence.py)中，`work` 每个末步只计一次。历史中断前段已经并入 `training_cpu_s`，不能再加。`budget` 中 `historical` 标记训练和预报的归属。本批重查了全部新旧权重，`review` 的成本计入本批。A1、重放与汇总另列。
- `report` 中 `effects`、`channels`、`biomass` 采用每项所需站点完整的配对。`transfer` 使用同站同目标的共同结果。轨迹图进一步要求同一种子在三种训练方案均完成八个主站。不同分母的平均值不能直接相减。

## 从每日输出独立检查分数

[另一套读回](batch_recheck.py)只用 NumPy 和标准库。以实际天数分别切出 12 个月，先做日差后取均值。另把自养呼吸的两个分量分别求月均后相加，从 1963–1965 年的 78 个量直接重算三种候选的代价。用三套代价之间的差求起点项和响应项，与原来从向量内积得到的分解核对。再从物理输出算 1966–1968 年后果。每站独立核对 A、B、D，48 年核对后 24 年 T 和每年末两项库存。各站三配置或长期缺项沿用原记录。两套计算使用相同的数据与初态，不能检验物理教师本身是否准确。

以下两项是看到阶段结果后的补充诊断，不改变[登记判据](BATCH_PROTOCOL.md)。只用 58 站组、四类结构及种子 43、71 的已有输出。均以原汇总记录的摘要标记来源，须从原始 `summary` 复算。

- [库存和增量](batch_growth.py)保留 8 个训练站及三种训练方式。若 `panel_complete` 为真，同一结构、种子的三个方案均有 8 个主站，和轨迹图一致。`site_matched` 只要求本站三份预报齐全。1987 年净增量用 1987 年末减 1986 年末，依次算到 2010 年。每个站的带符号误差满足 `end_error = start_error + net_error`，平均绝对误差没有这项可加性。年末库存净变化包括死亡和周转等影响，不能当作 NPP。
- [误调分解](batch_projection.py)只查原配置为真值时的两种备选改动。令 $b$ 为混合原配置减物理原配置，$h$ 为混合改参减混合原配置，均按本题合成观测尺度逐项相除。计算 $q=-b^T h/\lVert h\rVert^2$，原有选择的代价差就是 $(0.5-q)\lVert h\rVert^2$。若 $q>0.5$，改动的代价低于原配置，仍按原始代价和容差决定三者的胜者。$q$ 无单位，可负也可大于 1。它是沿已有响应方向的投影，不能当作单个参数的修正比例。
- 分解的对象只包括 $b$。若任何一个原配置的日 GPP 小于零，该日单列。其余日分双方均为正、双方均为零、仅物理为正、仅混合为正。分组时将其他日残差置零，分母仍用全月日数。GPP 与自养呼吸各自投影到完整的 $h$，加上年末两库的贡献，应等于 $q$。这是同一次选择的算术分解，不能说明改动某一物理过程后其他项保持不变。

```powershell
conda run -n ORCJAX --no-capture-output python -B -c "import runpy,psutil; psutil.Process().cpu_affinity([16]); runpy.run_module('research.monthly_coarse_graining.batch_recheck',run_name='__main__')" --root "$root" --summary "$ba/summary"
if($LASTEXITCODE -ne 0){throw 'batch_recheck'}
conda run -n ORCJAX --no-capture-output python -B -c "import runpy,psutil; psutil.Process().cpu_affinity([20]); runpy.run_module('research.monthly_coarse_graining.batch_growth',run_name='__main__')" --summary "$ba/summary" --output "$ta/growth.tsv"
if($LASTEXITCODE -ne 0){throw 'batch_growth'}
conda run -n ORCJAX --no-capture-output python -B -c "import runpy,psutil; psutil.Process().cpu_affinity([20]); runpy.run_module('research.monthly_coarse_graining.batch_projection',run_name='__main__')" --root "$root" --summary "$ba/summary" --output "$ta/projection.tsv"
if($LASTEXITCODE -ne 0){throw 'batch_projection'}
foreach($name in @('growth','projection')){
    $big=$name.ToUpperInvariant()
    $expected=(Get-FileHash -LiteralPath "$ba/$name.tsv").Hash
    foreach($path in @("$ta/$name.tsv","$d/BATCH_$big.tsv")){
        if((Get-FileHash -LiteralPath $path).Hash -ne $expected){throw $path}
    }
}
```

## 重绘与检查

[作图程序](batch_figure.py)复用研究树的 `window_figure` 和 `scaling_figures`。静态检查以实际使用的三个文件为输入，合并文本只供检查，不执行。绘制时通过 nature-figure 的面板对齐核验，再核对每份 PDF 的文字与碰撞。原始图源保留未完成配对的状态。严格入口和有符号入口各自作图，互不填补。两次完整绘制的 CSV、PNG 和 TIFF 均逐字节一致，PDF 提取的文字和同尺寸渲染像素一致，见[逐面板检查](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/batch_581e58bf/figures/README.md)。

```powershell
$qa='C:/Users/admin/.codex/skills/nature-figure/scripts'
$env:PYTHONPATH=$qa
$env:MPLCONFIGDIR="$ta/mpl"
$plotSource=Join-Path $ta 'batch_plot_sources.py'
$plotModules=@("$d/scaling_figures.py","$d/window_figure.py","$d/batch_figure.py")
$plotParts=foreach($p in $plotModules){[IO.File]::ReadAllText((Resolve-Path -LiteralPath $p))}
[IO.File]::WriteAllText($plotSource,($plotParts -join "`n`n"),[Text.UTF8Encoding]::new($false))
conda run -n py312 --no-capture-output python -B "$qa/validate_figure.py" "$plotSource"
if($LASTEXITCODE -ne 0){throw 'combined plot preflight'}
function Write-HybridBatchFigure {
    param([string]$Backend,[string]$Kind,[string]$Destination)
    $path=Join-Path $Destination ($Backend+'_'+$Kind)
    $name=if($Kind -eq 'changes'){'training_changes'}else{'biomass_history'}
    conda run -n py312 --no-capture-output python -B -m "$m.batch_figure" --summary "$ba/summary" --output "$path" --backend $Backend --kind $Kind --audit
    if($LASTEXITCODE -ne 0){throw "render $path"}
    conda run -n py312 --no-capture-output python -B "$qa/audit_pdf_text.py" "$path/$name.pdf" --min-pt 5 --json | Set-Content -LiteralPath "$path/pdf_text.json" -Encoding utf8
    if($LASTEXITCODE -ne 0){throw "text $path"}
    conda run -n py312 --no-capture-output python -B "$qa/audit_figure_collisions.py" "$path/$name.pdf" --json-out "$path/collision.json" --overlay-pdf "$path/collision-overlay.pdf" --strict
    if($LASTEXITCODE -ne 0){throw "collision $path"}
}
foreach($be in @('strict','signed')){
    foreach($kind in @('changes','biomass')){
        Write-HybridBatchFigure $be $kind "$ta/figures"
        $s=$be+'_'+$kind
        $before=(Get-FileHash -LiteralPath "$ba/figures/$s/source.csv").Hash
        if((Get-FileHash -LiteralPath "$ta/figures/$s/source.csv").Hash -ne $before){throw $s}
    }
}
```

## 正推时间口径

只读新增 32 份长期运行，以 `window_long.forecast` 外层的进程 CPU 计时为准。每个任务排除首个 021，避免把首次调用成本算进常规预测。仅报余下七个长期主站的成功调用。计时含从已准备的初态和驱动运行、日时钟与活体碳检查和提取终态，不含站点气象预处理、从文件加载、保存、评分、反向求导或估参。每次整组运行的计时另报，那里包含 021、另列 249、两种入口、读取和写盘。有符号与严格按不同执行路径计时。

```powershell
@'
from pathlib import Path
import json
ba=Path("E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/batch_581e58bf")
from collections import Counter,defaultdict
from statistics import median, fmean
from hashlib import sha256
vc = defaultdict(list)
job = defaultdict(list)
clocks = Counter()
for path in sorted((ba/"long").glob("*/*/*/*/run.json")):
    meta = json.loads(path.read_bytes())
    assert sha256(path.read_bytes()).hexdigest()==json.loads(path.with_name("complete.json").read_bytes())["run"]
    clocks[meta["cpu"]]+=1
    job[meta["variant"]].append(meta["cpu_s"])
    for site, record in meta["sites"].items():
        if record["role"]!="main" or site=="021.0-111.0":
            continue
        for be, r in record["backends"].items():
            if r["status"]=="ok":
                vc[meta["variant"],be].append(float(r["cpu_s"]))
print("CPUs",clocks)
for k,rows in sorted(vc.items()):
    print(*k,len(rows),round(median(rows),4),round(min(rows),4),round(max(rows),4))
for f,v in sorted(job.items()):
    print("full 10-slot job",f,len(v),round(median(v),3))
print("median all jobs",median([s for v in job.values() for s in v]))
for be in ("strict","signed"):
    rows=[s for (f,k),v in vc.items() if k==be for s in v]
    print(be,"pooled",len(rows),round(median(rows),3),round(fmean(rows),3))
'@ | conda run -n ORCJAX --no-capture-output python -B -
if($LASTEXITCODE -ne 0){throw 'forecast timing'}
```

## 轻量回归

在 `18e1394b746206273521592f54f51b29fd93f842` 上完成一次核查，绘图和小表提交后再用 `cef2ecc5ba426616c80f80a674b9ecd9bda101ae` 重跑下列命令。两次均对本批 33 个 Python 文件做 Ruff 检查及格式核对。保留[上轮复算](NETWORK_REPRODUCE.md)的 49 个基础文件，并纳入自 `3ab85a80` 以来的 64 个测试文件。总计 113 个文件，两次均 580 项通过。首次 pytest 计时 252.70 秒，进程 CPU 248.094 秒，峰值工作集 3,954.51 MiB。复查 190.95 秒，进程 CPU 187.125 秒，峰值 3,948.35 MiB。测试覆盖程序与合成反例，无法代替对实际站点的逐日读回和预测检验。

```powershell
$tmp=Join-Path $ta "suite_documented"
$env:RUFF_CACHE_DIR=Join-Path $tmp 'ruff'
$extra=@(git diff --name-only 3ab85a80..cef2ecc5 -- 'tests/test_monthly_*.py')
$files=@(git diff --name-only 581e58bf..cef2ecc5 -- 'tests/test_monthly_*.py' 'research/monthly_coarse_graining/*.py')
if ($LASTEXITCODE -ne 0 -or $extra.Count -ne 64 -or $files.Count -ne 33) {throw "missing test files"}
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
if ($testPaths.Count -ne 113) {throw "unexpected test count"}
conda run -n ORCJAX --no-capture-output python -B -c "import time,psutil; p=psutil.Process();p.cpu_affinity([22]);t=time.process_time();import pytest,sys;status=pytest.main(sys.argv[1:]);print('CPU',time.process_time()-t,'Peak MiB',p.memory_info().peak_wset/2**20);sys.exit(status)" -q -o cache_dir=$tmp/pytest_cache --basetemp "$tmp/basetemp" @testPaths
if ($LASTEXITCODE -ne 0){throw "regression"}
```

## 从 Git 小表独立重算

这一步只需要项目小表和 Python 标准库。重新按站内前后差值检查 72 个逐种子配对的判据，按照七站中共同完成的站点核对选择和后窗后果。再核验日值分解的总和与原始代价、库存恒等式。最后依次输出入口、器官、方案、完整组数、1986 与 2010 年末平均绝对误差、后 24 年净变化误差、逐年变化误差及年末库存误差，后三项也均取绝对值再平均。

```powershell
@'
from collections import Counter, defaultdict
from pathlib import Path
import csv, math
from statistics import fmean

root = Path("research/monthly_coarse_graining")
def rows(name):
    with (root / f"BATCH_{name}.tsv").open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f,delimiter="\t")

def group(r):
    return (r["candidate_mode"],r["task"],r["backend"],r["evidence"],r["family"],r["seed"])

sets = defaultdict(lambda: defaultdict(dict))
for r in rows("SITES"):
    if r["aggregation"]=="seed" and r["status"]=="paired":
        sets[group(r)][r["metric"]][r["site"]]=float(r["after"])-float(r["before"])
assert len(sets)==72
votes = defaultdict(Counter)
for r in rows("PAIRS"):
    if r["aggregation"]!="seed":
        continue
    key=group(r)
    a,b,d,t=(list(sets[key][k].values()) for k in "ABDT")
    dev=len(a)==len(b)==len(d)==7 and fmean(d)<0 and sum(x<0 for x in d)>=4 and fmean(a)<=0 and fmean(b)<=0
    time=len(t)==8 and fmean(t)<0 and sum(x<0 for x in t)>=5
    assert (str(dev),str(time),str(dev and time))==(r["dev_eligible"],r["time_eligible"],r["joint_eligible"])
    values=sets[key][r["metric"]].values()
    assert len(values)==int(r["n"]) and math.isclose(fmean(values),float(r["delta_mean"]),abs_tol=1e-12)
    if r["metric"]=="T":
        votes[key[:4]].update(planned=1,dev_pass=int(dev),time_pass=int(time),joint_pass=int(dev and time))
for r in rows("EFFECTS"):
    key=(r["mode"],r["task"],r["backend"],r["evidence"])
    assert key in votes and all(int(r[k])==n for k,n in votes[key].items())
assert len(votes)==8
for key in sorted(votes):
    print(*key,dict(votes[key]))

each = {(r["mode"], r["task"], r["backend"], r["family"], r["seed"], r["site"], r["target"]):r
        for r in rows("CHOICES")}
for row in rows("TRANSFER"):
    group_key = tuple(row[k] for k in ("mode","task","backend","evidence"))
    cnt=Counter()
    for key, data in sets.items():
        if key[:4]!=group_key:
            continue
        mode,task,backend,_,family,seed=key
        for site in data["D"]:
            area=site[:3] if site[:3] in ("163","321") else "other5"
            if row["band"] not in ("all7",area):
                continue
            for target in (("base",) if row["truth"]=="base" else ("mixed_lo","mixed_hi")):
                cnt["common"]+=1
                for tag,m in (("before","short"),("after",mode)):
                    r=each[m,task,backend,family,seed,site,target]
                    pick=r[row["method"]]
                    cnt[tag+"_correct"]+=int(pick==target)
                    cnt[tag+"_wrong_move"]+=int(pick not in (target,"base","tie"))
                    if pick!="tie":
                        delta=float(r[row["method"]+"_future_delta"])
                        cnt[tag+"_future_better"]+=int(delta < -1e-10)
                        cnt[tag+"_future_worse"]+=int(delta > 1e-10)
    assert all(int(row[k])==n for k,n in cnt.items())
print("all paired choices agree")

P=list(rows("PROJECTION"))
G=list(rows("GROWTH"))
assert len(P)==672 and len(G)==768
terms={(v["backend"],v["family"],v["seed"],v["mode"],v["site"],v["step"]):v
       for v in rows("TERMS") if v["target"]=="base" and v["task"]=="expanded" and v["seed"]!="17"}
for r in P:
    key=tuple(r[k] for k in ("backend","family","seed","mode","site","arm"))
    if r["status"]!="ok":
        assert key not in terms and not r["projection"]
        continue
    saved=terms[key]
    sub=sum(float(v) for k,v in r.items() if k.endswith(("_GPP","_Ra")) or k in ("AGB","BGB"))
    assert sum(int(v) for k,v in r.items() if k.endswith("_days"))==1095
    assert math.isclose(sub,float(r["projection"]),abs_tol=1e-11)
    assert math.isclose(sub,-float(saved["baseline_term"])/(2*float(saved["shared"])),abs_tol=1e-10)
    assert math.isclose((1-2*sub)*float(saved["shared"]),float(saved["own_change"]),abs_tol=1e-9)
    assert r["choice"]!="tie"
for r in G:
    if r["status"]=="ok":
        assert math.isclose(float(r["start_error"])+float(r["net_error"]),float(r["end_error"]),abs_tol=1e-10)
    else:
        assert not r["end_error"] and r["site_matched"]==r["panel_complete"]=="False"
for be in ("strict","signed"):
    for k in ("AGB","BGB"):
        for m in ("short","more","extended"):
            obs=[r for r in G if (r["backend"],r["channel"],r["mode"],r["panel_complete"])==(be,k,m,"True")]
            errors=[fmean(abs(float(r[field])) for r in obs) for field in
                     ("start_error","end_error","net_error","annual_change_mae","stock_mae")]
            print(be,k,m,len(obs)//8,*(round(x,4) for x in errors))
'@ | conda run -n ORCJAX --no-capture-output python -B -
if($LASTEXITCODE -ne 0){throw "paired checks"}
```

## 同时比较三种方案、逐项检查误调与核算训练费用

这一段只用 Git 小表。限定 58 站、种子 43 和 71。先在三种方案共同完成的八站组合上复算[报告](BATCH_RESULTS.md)首表，再以三组在同一个站都完成为较宽的口径。用同一条记录核对误调和正光合日投影是否同时出现。输出中的 `False` 使用各模型本身完整的选择，`True` 要求三方案都有同站选择。`common` 是误调和该备选在双方 GPP 都为正时的通量贡献超过 0.5 的交集。`other` 为超过 0.5 但没有选中的条数。最后将[预训练计时](SEED_OVERVIEW.tsv)与本批通过摘要配对，用相同八组从头训练的费用作比较。追加轮数的总成本包括原十轮。

```powershell
@'
from collections import Counter
from pathlib import Path
from statistics import fmean
import csv

folder = Path("research/monthly_coarse_graining")
def read(name):
    with (folder/f"BATCH_{name}.tsv").open(encoding="utf8") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r.get("task")=="expanded" and r["seed"] in ("43","71"):
                yield r

def trial(r):
    return r["family"],r["seed"]

modes=("short","more","extended")
for be in ("strict","signed"):
    groups={}
    for r in read("ENDPOINTS"):
        if r["backend"]==be and r["role"]=="main" and r["status"]=="ok":
            groups.setdefault((trial(r),r["site"]),{})[r["mode"]]=r
    both={k:v for k,v in groups.items() if set(v)==set(modes)}
    ns=Counter(k for k,s in both)
    full={key:v for key,v in both.items() if ns[key[0]]==8}
    print(be,"eight sites",sorted(k for k in ns if ns[k]==8))
    for name,data in (("full",full),("matched",both)):
        print(name,"n",len(data))
        for m in modes:
            vals=[x[m] for x in data.values()]
            scores=[fmean(abs(float(r[k])) for r in vals) for k in ("T","AGB_error","BGB_error")]
            print(m,*(round(x,6) for x in scores))
    rows=[v["short"] for v in full.values()]
    print("physical mean",*(round(fmean(float(r[k]) for r in rows),4) for k in ("AGB_reference","BGB_reference")))
    for k in ("T","AGB_error","BGB_error"):
        for m in modes[:2]:
            delta={t:abs(float(r["extended"][k]))-abs(float(r[m][k])) for t,r in full.items()}
            per={s:fmean(d for (a,i),d in delta.items() if i==s) for s in {s for a,s in delta}}
            loo=[fmean(d for i,d in per.items() if i!=s) for s in per]
            print("extended vs",m,k,"better sites",sum(x<0 for x in per.values()),
                  "drop one range",round(min(loo),5),round(max(loo),5))

    picks={}
    for r in read("PROJECTION"):
        if r["backend"]==be and r["status"]=="ok":
            picks.setdefault((trial(r),r["site"],r["arm"]),{})[r["mode"]]=r
    for m in modes:
        for require_all in (False,True):
            a=[v[m] for v in picks.values() if m in v and (len(v)==3 or not require_all)]
            bad=[r for r in a if r["arm"]==r["choice"]]
            pos=lambda r:float(r["both_positive_GPP"])+float(r["both_positive_Ra"])
            cross=[r for r in a if pos(r)>0.5]
            common=[r for r in bad if r in cross]
            print(m,require_all,len(a)//2,"wrong",len(bad),"common",len(common),
                  "other",len(cross)-len(common),"remainder_gt_0.5",
                  sum(float(r["projection"])-pos(r)>0.5 for r in bad))
            assert all(float(r["projection"])>0.5 for r in bad)
            if m=="extended" and require_all:
                for code,arm in (("163","mixed_lo"),("321","mixed_hi")):
                    selected=[r for r in a if r["site"].startswith(code) and r["arm"]==arm]
                    print(code,len(selected),sum(r in bad for r in selected),
                          round(fmean(float(r["projection"]) for r in selected),4),
                          round(fmean(pos(r) for r in selected),4))

with (folder/"SEED_OVERVIEW.tsv").open(encoding="utf8") as stream:
    pre={trial(r):r for r in csv.DictReader(stream,delimiter="\t")
         if r["task"]=="expanded" and r["seed"] in ("43","71") and r["backend"]=="strict"}
work={(trial(r),r["mode"]):r for r in read("WORK")}
assert len(pre)==8 and len(work)==24
for m in modes:
    joint=[]
    total=[]
    for k,p in pre.items():
        assert work[k,m]["pre"]==p["pre_report"]
        stage=float(work[k,m]["training_cpu_s"])
        if m=="more":
            stage+=float(work[k,"short"]["training_cpu_s"])
        joint.append(stage/3600)
        total.append((float(p["pre_cpu_s"])+stage)/3600)
    print(m,"joint/including pretraining",round(fmean(joint),4),round(fmean(total),4))
'@ | conda run -n ORCJAX --no-capture-output python -B -
if($LASTEXITCODE -ne 0){throw 'matching, projection and training cost'}
```

## 按原始单位核实两站偏差和微负日

这一步需要本地已封存预报，没有训练或预测。对新增八份长组，分别在双方日 GPP 均为正的日子和整个前三年算日均偏差。每项先在单份模型内部计算，再对同站的组合等权取均值。列按每两项 GPP、自养呼吸一组，依次为双方为正时的物理均值、这些日子的混合减物理、所有日子的混合减物理、所有日子的混合备选减自身原配置。按全部、误选、保持原参数三类打印，单位 g C m⁻² d⁻¹。最后按失败时钟核对严格入口中止和有符号入口首个负值是否相同，按历史和新增分开记录。此处不改变原选择、代价或门限。

```powershell
@'
from pathlib import Path
import re
import json
import numpy as np
from research.monthly_coarse_graining import batch_recheck as audit

base = Path("E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining")
path = base / "batch_581e58bf" / "summary"
seal = json.loads((path / "complete.json").read_bytes())
assert seal["run"] == "bdc590666f2650ba7d0e5b0419994b3f954b8cc88628f36d8abfbd915a8266d3"
meta = json.loads(audit.raw(path / "run.json", seal["run"]))
by_hash = {h:Path(p) for p,h in meta["proof"].items()}
work = audit.index(path,meta,seal,"work",audit.KEY)
choices = audit.index(path,meta,seal,"choices",(*audit.SITE,"target"))
for be in ("strict","signed"):
    for site,arm in (("163.0-101.0","mixed_lo"),("321.0-075.0","mixed_hi")):
        errors=[]
        for key,r in work.items():
            if key[1]!="expanded" or key[2]=="17" or key[3]!="extended":
                continue
            ch=choices[(*key,be,site,"base")]
            assert ch["own"] in ("base",arm)
            digest=r["validation_report"]
            dest=by_hash[digest]
            assert dest.resolve().is_relative_to(base.resolve())
            item=json.loads(audit.raw(dest/"run.json",digest))["sites"][site]
            spans=item[be]["arms"]
            y=audit.obs(base/"compact_20261219"/"panel"/"labels"/site/"base.npz",
                        item["reference"]["base"]["sha256"],6)[:3]
            a,b=[audit.obs(dest/site/be/(k+".npz"),spans[k]["daily"],6)[:3] for k in ("base",arm)]
            valid=(a[:,:,0]>0)&(y[:,:,0]>0)
            def flux(z):
                return np.stack((z[:,:,0],z[:,:,4]+z[:,:,5]),axis=-1)
            err=flux(a-y)
            response=flux(b-a)
            errors.append((ch["own"]==arm,
                           np.array([*flux(y)[valid].mean(0),*err[valid].mean(0),
                                     *err.mean((0,1)),*response.mean((0,1))])))
        assert len(errors)==8
        for category in ("all","wrong","held"):
            subset=[v for flag,v in errors if category=="all" or flag==(category=="wrong")]
            if not subset:continue
            print(be,site,category,len(subset))
            for name,fun in (("mean",np.mean),("min",np.min),("max",np.max)):
                print(name,*(round(float(x),5) for x in fun(subset,axis=0)))

attempts = audit.index(path,meta,seal,"attempts",(*audit.SITE,"domain","arm"))
differences = []
for key,r in attempts.items():
    if r["status"]!="failed":
        continue
    assert r["backend"]=="strict"
    model=work[key[:4]]
    phase="long" if r["domain"]=="long" else "validation"
    digest=model[phase+"_report"]
    dest=by_hash[digest]
    assert dest.resolve().is_relative_to(base.resolve())
    site,arm=r["site"],r["arm"]
    item=json.loads(audit.raw(dest/"run.json",digest))["sites"][site]
    signed=item["backends"]["signed"] if phase=="long" else item["signed"]["arms"][arm]
    assert signed["status"]=="ok"
    values=audit.obs(dest/site/"signed"/(arm+".npz"),signed["daily"],48 if phase=="long" else 6).reshape(-1,6)
    step,gpp=re.search(r"transition at (\d+) gpp=(\S+)",r["reason"]).groups()
    t=(int(step)-35040)//48-1
    assert (t+1)*48+35040==int(step) and 0<=t<len(values)
    assert values[t,0]<0 and not np.any(values[:t,0]<0)
    differences.append((model["historical"],abs(values[t,0]-float(gpp))))
for group in ("True","False"):
    errors=[d for label,d in differences if label==group]
    print("historical",group,len(errors),max(errors))
'@ | conda run -n ORCJAX --no-capture-output python -B -
if($LASTEXITCODE -ne 0){throw 'daily bias and first negative day'}
```
