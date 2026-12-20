# 第二轮训练测量复算

本页对应[测量与数据汇总](SCALE2_TRAINING_RESULTS.md)。研究分支 `research/efficient-differentiable-hybrid`，旧物理树固定为 `6219279e75803ed1d36847771e56e18689a55001`。所有命令从该研究工作树顶层执行。实际物理与教师数据放在 E 盘主目录的忽略区。不同阶段的可执行代码、计时条件及其摘要都记录在原始收据中。

## 已有结果读回

下列命令使用已有数据和摘要。无需再次计算物理轨迹或训练梯度。旧收据记录了各版本通过时的逐值比较结果，临时参数、Adam 和完整梯度向量按约定清理。要重新逐值比较，须重建下面的临时输入和向量。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$b = "$root/outputs/research/monthly_coarse_graining"
$o = "$b/scaling_round2_dbca2c43"
$d = 'research/monthly_coarse_graining'
$m = 'research.monthly_coarse_graining'
$env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT = $root
git rev-parse --show-toplevel
git branch --show-current
git rev-parse HEAD HEAD:jax_orchidee
git status -sb
conda run -n ORCJAX python -B -c "import jax_orchidee,sys;print(sys.executable,jax_orchidee.__file__)"
conda run -n ORCJAX python -B -m "$m.training_review" --root "$o" --ledger "$d/SCALE2_TRAINING_RUNS.tsv"
conda run -n ORCJAX python -B -m "$m.training_budget" --root "$o" --ledger "$d/SCALE2_BUDGET.json"
conda run -n ORCJAX python -B -m "$m.scale2_teacher" --root "$root" --phase audit
```

`training_review` 核对 12 种年份与批量组合的全部 CPU 参照、原始协议和运行源码、输入包、角色、检查覆盖、每次预热后测量和表中摘要。自比的参照行不计为独立数值比较。已失败的运行单列，计资源，不计可用速度。公开表中的运行摘要也提供了一次完整的目录清单。之后改动源码必须先回到对应的历史版本复核。

`training_budget` 对照原训练清单和长期接纳条件，核查统一读取表的所有行、40 对共同前缀与来源。因后续收据复核方法增加了原生中断分类，同一个混合批次的复核脚本摘要从其运行提交的 Git 对象读取，执行方法的其他源码直接按本地摘要核对。还从旧 29 站预训练和联合训练的原始历史重建每轮的实际样本与更新，重查串行和双进程的比较、混合时长的单次更新与完整站集合。未采用预设的“未来运行多少次”来倒推采购规模。[预算文件](SCALE2_BUDGET.json)按每个结构一个种子记录。不能把各进程耗时之和解释成实际并发等候时间。

## 重新测量时的顺序

先按 [48 年计时输入](SCALE2_CASES.md)核对 021、189，再按[长期教师方案](SCALE2_LONG.md)和[双进程回放](SCALE2_REPLAY.md)查看单独的执行方式。48 年原配置资源样本与长期科学标签分开。默认使用已归档的 `$o/bench_inputs` 作为输入。另选全新的测量目录和临时目录，下面以未使用过的 `scale2_repeat` 为例。

```powershell
$out = "$b/scale2_repeat"
$tmp = "tmp/scale2_repeat"
$env:JAX_COMPILATION_CACHE_DIR = Join-Path (Get-Location) "$tmp/bench"
foreach ($y in 6,24,48) {
  conda run -n ORCJAX python -B -m "$m.training_data" --root "$root" --data "$b" --cache "$tmp/main" --output "$tmp/y$y" --years $y --cpu 10
  if ($LASTEXITCODE -ne 0) {throw 'input export'}
  New-Item -ItemType Directory -Path "$out/packets/y$y" -Force
  Copy-Item -LiteralPath "$tmp/y$y/run.json","$tmp/y$y/complete.json" -Destination "$out/packets/y$y"
}
```

接着先产生参照，再跑使用该参照的其他方法。全部 CPU 命令由[原表](SCALE2_TRAINING_RUNS.tsv)的 `mode`、`years`、`batch`、`block`、`repeat`、`cpus`、`oracle` 和 `negative_checks` 决定。1 年使用六年包的首年。两站 6 年参照要求走完整的 `legacy`，即 `checked_control` 原始目标。逐块版本的 `block` 以日为单位。整段计算仍保留原来每日扫描的内部重算。

```powershell
$rows = Import-Csv -Delimiter "`t" -LiteralPath "$d/SCALE2_TRAINING_RUNS.tsv"
$windows = $rows | Where-Object { $_.system -eq 'Windows' -and $_.status -eq 'passed' } | Sort-Object @{Expression='oracle';Descending=$true},run
foreach ($r in $windows) {
  $module = "$m.training_timing"
  $pack = [Math]::Max(6,[int]$r.years)
  $opts = @('--platform','cpu','--years',$r.years,'--inputs',"$tmp/y$pack",'--scratch',"$tmp/vectors",'--output',"$out/timings/$($r.run)",'--block',$r.block,'--repeat',$r.repeat)
  if ($r.mode -eq 'stream') { $module = "$m.training_stream_bench" }
  else { $opts += @('--batch',$r.batch,'--mode',$r.mode) }
  if ($r.oracle -eq 'True') { $opts += '--oracle' }
  if ([int]$r.negative_checks -gt 0) { $opts += '--invalid' }
  $opts += @('--cpus') + $r.cpus.Split(',')
  conda run -n ORCJAX python -B -m $module @opts
  if ($LASTEXITCODE -ne 0) {throw $r.run}
}
conda run -n ORCJAX python -B -m "$m.training_mixed" --root "$out" --scratch "$tmp" --repeat 3
```

CPU 逻辑编号适用于本机。更换硬件时先核对亲和性范围。若只在 CPU 复算，到这里便可做该子集的读回。若测 GPU，等全部跨设备操作完成再运行一次初次归档命令。复算不需重复缺依赖和显存上限过小的失败。

## WSL 的同环境对照

本机 Windows 为 i7-13700，ORCJAX 使用 Python 3.11.15。WSL2 Ubuntu 22.04 使用独立的 Linux Miniconda 前缀 `/mnt/e/ORCHIDEE-MAN-JAX/runtime/envs/hybrid-gpu-wsl`，Python 3.11.18，安装器 `Miniconda3-py311_26.10.0-0-Linux-x86_64.sh` 的 SHA-256 为 `631f4f2545fad0ceddb59600a7c0651f68ecb53d2f38ade21b1a4dbabccff38c`。保留已有环境。两边均为 JAX 与 jaxlib 0.10.1、Optax 0.2.8、NumPy 2.4.6。WSL 使用 JAX 对应版本的 CUDA 13 插件，驱动报告 610.88。已核对解释器和 `jax_orchidee.__file__`。依赖清单保存在 `environment/windows.json` 与 `environment/wsl.json`。

在 Windows 查到当前完整提交并核对运行源码后，将该提交作为 `ORCHIDEE_BENCH_GIT` 传给 WSL。Windows 工作树的 Git 指针含盘符，Linux 进程从启动脚本接收该版本，逐项比对实际文件摘要。原表的 git 列在 WSL 记录每个命令组启动时的提交。任务之间仅新增了独立模块，冻结的执行源码及输入摘要一致。

以下为 24 年逐年传输的例子。先确认同卡其他用户、桌面和剩余显存允许，再按表中实测配置逐项设置内存上限。WSL CPU 只用逻辑核 14，GPU 主机亲和性 16、18、20、22。CPU 对照设 `JAX_PLATFORMS=cpu`、清空 `CUDA_VISIBLE_DEVICES`，并把命令的设备和核号对应替换。

```bash
P=/mnt/e/ORCHIDEE-MAN-JAX/runtime/envs/hybrid-gpu-wsl
export ORCHIDEE_REPO_ROOT=/mnt/e/ORCHIDEE-MAN-JAX
OUT=$ORCHIDEE_REPO_ROOT/outputs/research/monthly_coarse_graining/scale2_repeat
TMPBASE=$PWD/tmp/scale2_repeat
export HOME=$TMPBASE/wsl/home TMPDIR=$TMPBASE/wsl/tmp XDG_CACHE_HOME=$TMPBASE/wsl/cache
export JAX_COMPILATION_CACHE_DIR=$XDG_CACHE_HOME/jax CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda
mkdir -p "$HOME" "$TMPDIR" "$CUDA_CACHE_PATH" "$JAX_COMPILATION_CACHE_DIR"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export JAX_ENABLE_X64=1 PJRT_NPROC=1 JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.12
test -n "$ORCHIDEE_BENCH_GIT" || exit 1
nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv
"$P/bin/conda" run -p "$P" --no-capture-output python -B -m research.monthly_coarse_graining.training_stream_bench --platform gpu --years 24 --cpus 16 18 20 22 --block 365 --repeat 3 --inputs "$TMPBASE/y24" --scratch "$TMPBASE/vectors" --output "$OUT/timings/gpuStream24" --invalid
```

GPU 的完整初始和结束快照及 XLA 变量在每份运行收据的 `initial_gpu`、`final_gpu` 和 `environment` 中。设备活动峰值、分配池峰值和上限分列。全程保持双精度和跨平台数值门限，独立检验继续封存。复算环境改变后，应从头建立新的配对基准，不覆盖原结果。

其余成功 GPU 配置的 `XLA_CLIENT_MEM_FRACTION` 如下。单年 1、2、4、8 站依次为 0.10、0.13、0.16、0.22，六年 1、2 站为 0.15、0.21，逐年传输 6、24、48 年均为 0.12。这些调用不预分配，未手动改变 XLA 命令缓冲。批量为 1 且整段执行用 `serial`，多站同批用 `vmap`。CPU 的 WSL 逐站对照用 `serial`，八站另有相同 `vmap` 与 73 日重算对照。每次重复数和反例开关以原表为准。

六年八站的两个成功运行使用下列额外设置。单独在子进程中执行，以免影响其他命令。沿用上文 WSL 变量和同一工作目录。原始试验用同一套 CUDA 与 XLA 缓存，不能据此比较不同方法的冷启动时间。

```bash
(
  set -euo pipefail
  export XLA_FLAGS=--xla_gpu_enable_command_buffer=
  export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.25
  export PYTHONFAULTHANDLER=1
  for name in gpu6b8noGraph gpu6b8noGraph2
  do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    test "$free" -gt 2336 || exit 4
    "$P/bin/conda" run -p "$P" --no-capture-output /usr/bin/time -f 'exit=%x user=%U sys=%S elapsed=%e peak_kib=%M' python -B -m research.monthly_coarse_graining.training_timing --platform gpu --years 6 --batch 8 --cpus 16 18 20 22 --mode vmap --block 73 --repeat 3 --inputs "$TMPBASE/y6" --scratch "$TMPBASE/vectors" --output "$OUT/timings/$name" --invalid
  done
)
```

两个未指定该 XLA 标志的原生中断均保留最后一次 `run.json`，没有成功封存。各自的 `interrupted.json` 额外保存实际启动命令、退出状态、终端、对应 PID 的内核记录、已完成时间和原 `run.json` 摘要。复核器将其列为失败，核对每一行可恢复的时间。资源总计只归入最后进度加已经完整打印的调用，表中 `lower_bound=True` 表示下界。第一次内核定位到 `libcuda.so.1.1`，第二次只可确认原生信号 11 和编译执行位置。第二次 GNU time 另外记录进程 CPU 95.14 秒、经过 119.49 秒。不要人为触发崩溃来生成旧的两条收据。

## 归档、训练读取与作图

```powershell
conda run -n ORCJAX python -B -m "$m.training_review" --root "$out" --vectors "$tmp/vectors"
conda run -n ORCJAX python -B -m "$m.training_catalog" --root "$root" --extension "$o/long_ext" --output "$out/catalog" --cache "$tmp/catalog" --cpu 10
$env:MPLCONFIGDIR = Join-Path (Get-Location) "$tmp/fig/mpl"
$env:PYTHONPATH = 'C:/Users/admin/.codex/skills/nature-figure/scripts'
conda run -n py312 python -B -m "$m.training_figure" --timings "$out/timings" --ledger "$out/timing_summary/runs.tsv" --output "$out/figures/long_cpu" --audit
```

归档前核对所有 CPU 参照向量的 SHA、字段、维数和有限性。只保存 `control.json` 与计时表，用封存收据再独立读回。读取器来自[训练输入说明](SCALE2_CATALOG.md)，其结果不依赖计时权重。原图由绘图脚本与同目录的 `scaling_figures.py` 共用尺寸、字体和导出方法，静态检查覆盖两份源文件。最终 PDF 另做字体、布局、冲突检查。训练、标签生成和模型选择都不依赖绘图环境。

## 复算两个补充对照

[四任务回放协议](SCALE2_THROUGHPUT.md)和[暖区越界核查](SCALE2_LONG_RESULTS.md)使用独立输出，不写入封存的 `long_ext` 和计时表。在已有教师目录完整的前提下执行。复测硬件吞吐时将两类回放分开顺序执行，同时留意其他作业。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.scale2_heat_check" --root "$root" --cache "$tmp/heat" --output "$out/heat_diagnostic" --cpu 6
if ($LASTEXITCODE -ne 0) {throw 'thermal diagnostic failed'}
foreach ($kind in @('conditional','checked')) {
  conda run -n ORCJAX --no-capture-output python -B -m "$m.training_throughput" --kind $kind --root "$root" --cache "$tmp/throughput/$kind" --extension "$o/long_ext" --output "$out/throughput/$kind"
  if ($LASTEXITCODE -ne 0) {throw "parallel replay $kind failed"}
}
```

各子进程在相同机器上使用独立编译缓存。正式同时运行时，逻辑核 8 已在独立的首步预检中用过相同路径。预检的两次真实更新对应预训练和联合训练的第 1 步，核实过初始检查点、首步变化及程序语法，合计 58.61 CPU 秒。预热和编译都不计入四个任务的稳态对照。每次计时从原第 0 步的内存副本重新开始，按旧顺序连续更新到第 10 步。未重新拟合交付权重。

## 从旧 29 站重建原训练起点

本项独立核对组内全部 145 条六年记录。只比较旧的第 0 步，不产生新权重、归一化包或优化器。以下命令沿用上文的路径，使用全新输出目录。正式结果位于 `historical_normalization/run.json`，SHA-256 为 `0172b61fccf348d08c0bef0f61ca772099d26e46b2d25b4922bd54e5b5509f1e`。

```powershell
$recompute = @'
import sys
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter, process_time
from research.monthly_coarse_graining import training_catalog as cat, training_replay as replay
from research.monthly_coarse_graining import shared_data, rooted_boundary, training_review as rev
from research.monthly_coarse_graining.fit_water import identity, scripts
from research.monthly_coarse_graining.memory_inputs import runtime
from research.monthly_coarse_graining.fit_horizon import write
from research.monthly_coarse_graining.delivery_capture import verify
root, extension, cache, out = map(Path,sys.argv[1:])
args = SimpleNamespace(root=root, cache=cache, cpu=6)
start, cpu = perf_counter(), process_time()
proc, ident = runtime(args)
ids = identity(args)
verify(ids["physics"] == replay.PHYSICS and
       Path(ids["module"]).resolve()==Path("jax_orchidee/__init__.py").resolve(), "checkout")
entries = cat.index(root, extension)
reader = cat.TrainingWindows("core29", entries, ident)
relative, report = replay.ARCHIVES["conditional"]
folder = root/"outputs/research/monthly_coarse_graining"/relative
p, norm, ck = rooted_boundary.load_fit(folder, 0)
verify(ck["report"]==report and ck["network"]==replay.CONFIG, "initial checkpoint")
new = shared_data.normalize(reader.normalization_samples())
checks = dict(normalization=replay.compare_tree(norm, new),
              initialization=replay.compare_tree(p, rooted_boundary.initialize(**replay.CONFIG)))
verify(all(v["pass_all"] and v["max_abs"]==0 for v in checks.values()), "historical mismatch")
record = dict(**ids, runtime=ident, original=ck, cohort=reader.evidence, sites=list(reader.rows),
              source=scripts(cat.SOURCES+("training_replay",)), checks=checks,
              cpu_s=process_time()-cpu, wall_s=perf_counter()-start,
              peak_mib=proc.memory_info().peak_wset/2**20)
out.mkdir(exist_ok=False, parents=True)
write(out/"run.json", record)
write(out/"complete.json", dict(run=rev.read(out/"run.json")[1]))
print(checks, rev.sealed(out)[1], record["cpu_s"],record["wall_s"],record["peak_mib"])
'@
$recompute | conda run -n ORCJAX --no-capture-output python -B - "$root" "$o/long_ext" "$tmp/norm" "$out/historical_normalization"
```

## 回归测试

本轮涉及 49 个测试文件，205 项均通过，单逻辑核 12 的进程 CPU 72.73 秒，pytest 计时 73.70 秒，峰值 3,818.42 MiB。热过程测试仅运行合成输入，不执行其命令行实测。其余测试也不运行额外的验证站或独立站拟合。新增的 34 个 Python 文件均通过 Ruff 检查与格式核对。

```powershell
$env:TMP=(New-Item -ItemType Directory -Force -Path "$tmp/pytest").FullName
$env:TEMP=$env:TMP
$env:JAX_COMPILATION_CACHE_DIR=Join-Path (Get-Location) "$tmp/tests"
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
conda run -n ORCJAX --no-capture-output python -B -c "import time,psutil; p=psutil.Process();p.cpu_affinity([12]);t=time.process_time();import pytest,sys;status=pytest.main(sys.argv[1:]);print('CPU',time.process_time()-t,'Peak MiB',p.memory_info().peak_wset/2**20);sys.exit(status)" -q -o cache_dir=$tmp/pytest_cache @testPaths
```
