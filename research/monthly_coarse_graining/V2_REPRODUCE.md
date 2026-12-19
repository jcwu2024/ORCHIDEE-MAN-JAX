# 第二版先导试验的复算和证据

[训练检查勘误](V2_CHECKS.md) · [观测误差对照](V2_OBSERVATION_RESULTS.md) · [同冠层续训](V2_SIGNED_RESULTS.md) · [完整重训](V2_CHECKED_RESULTS.md) · [逐运行清单](V2_RUNS.tsv)

## 复算条件

- 研究树 `research/efficient-differentiable-hybrid`。训练、正推和复核脚本已收录在 `39584cd3`。主包物理树 `6219279e75803ed1d36847771e56e18689a55001`，与交付 `055207b5` 相同。实际运行时部分控制脚本还没提交，不能只按当时的 HEAD 找代码。下表给出对应脚本的收录提交，各运行的原始 HEAD 和报告摘要在清单内。核对时以报告里的脚本摘要为准。
- Windows、Intel Core i7-13700，ORCJAX 环境，Python 3.11.15、JAX 和 jaxlib 0.10.1、NumPy 2.4.6、Optax 0.2.8。只用本机 CPU，每个主要进程固定一个逻辑核，浮点计算使用双精度。多个进程可同时运行，核秒不能直接当作等待时长。复用了已有编译缓存，首次编译费用与重复执行费用不可混同。
- 继续使用[原面板](SHARED_PROTOCOL.md)。六年段从 1962 年末 C108 初态开始，按源日历自由推进 1963–1968 年。气象输入记录和物理标签见 `compact_20261219/panel`。既有共享模型、长期物理标签和数值包位于 `shared_20261219`。后 24 年为 1987–2010 年，来自一次原配置 48 年自主积分。没有重新生成教师轨迹。
- 全部新增训练、评估、复核及成图在 `outputs/research/monthly_coarse_graining/v2_20261220`。首次 `process_probe` 没有形成签收结果，使用保留有效前缀的 `process_probe_prefix`。最早尝试的长站评估未满足固定核心要求，重新按 CPU20 运行后才计入。早期检验组仅在[第一版真参数误调诊断](NULL_PROJECTION.md)中读取已封存的历史输出，未用于新版本比较。
- 主树的代码图版本早于当前研究树，未覆盖这些研究脚本。变换次序、过程入口和收据绑定均依据研究分支源码及实际报告核查。未改动主树和任何第一版输出。

| 收录提交 | 内容 |
| --- | --- |
| `40bb1fcc`、`f77a9734` | 观测误差协议、`projection_control` 和 `projection_fit` |
| `8aede15b`、`c9d60384` | 过程协议、`process_control` 和 `process_fit` |
| `491a9d67` | [真参数不变对照](NULL_PROJECTION.md)和[逐日误差诊断](ROOTED_ERROR_BUDGET.md)，两份文档附独立命令 |
| `7b5c5510`、`0aa05267` | `process_probe`、有符号日碳协议、`signed_control`、`signed_fit` 和 `signed_rooted` |
| `cc37aff0`、`9c267176` | 完整重训协议、`check_order` 和 `checked_fit` |
| `e02d8a79` | `pilot_review` 和 `projection_review` 复算严格结果 |
| `c8da0f59` | `canopy_readback` 和 `signed_audit` |
| `39584cd3` | `checked_observe` 和 `observe_guard_test` |

## 先复核已有计算

从研究工作树根目录执行。下列命令将冻结的数据和报告视为输入，输出放入单独的新目录。记录里的 `command` 保留实际执行参数。检查脚本有意绑定原失败文件、原控制摘要和预训练起点。有些摘要含路径、时间和当时的 Git 信息。不能用另一轮运行的同名文件覆盖这些输入。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$base = "$root/outputs/research/monthly_coarse_graining"
$x = "$base/shared_20261219"
$v = "$base/v2_20261220"
$panel = "$base/compact_20261219/panel"
$fresh = "$base/repeat-$(Get-Date -Format yyyyMMdd-HHmmss)"
$cache = Join-Path (Get-Location) 'tmp/horizon_20261219/cache'
$m = 'research.monthly_coarse_graining'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = $env:PJRT_NPROC = $env:PYTHONUTF8 = '1'
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT = $root
$cli = @('--root',$root,'--cache',$cache,'--panel',$panel)
$fitargs = $cli + @('--fit',"$x/cohort/roots_joint",'--epochs','4','--rate','0.00005','--batch','2','--case-cache','32','--save-every','36')
New-Item -ItemType Directory -Path $fresh -ErrorAction Stop | Out-Null
conda run -n ORCJAX python -B -c "import sys,jax_orchidee as j; print(sys.executable, j.__file__)"
foreach ($study in @('observation','signed','checked')) {
    conda run -n ORCJAX --no-capture-output python -B -m "$m.pilot_review" --shared $x --pilot $v --panel $panel --study $study --output "$fresh/review/$study" --cpu 16
    if ($LASTEXITCODE -ne 0) { throw "review $study" }
}
```

上一步按原顺序核对五臂、各轮更新、优化器起点、权重、物理参考与逐日输出，再计算各自成功站和共同成功站。原失败保持原失败。它只复核原非负日入口的主表。以下命令另行运行有符号日碳入口，在训练站重算同冠层条件误差，并逐站对照原成功轨迹或首个失败时刻。原始 `roots_joint` 有符号日碳审核使用了单独的临时缓存和 CPU18，以下只重现其计算口径。

```powershell
foreach ($name in @('roots_joint','signed_control','signed_process','checked_control','checked_process')) {
    $src = if ($name -eq 'roots_joint') { $x } else { $v }
    $core = if ($name -eq 'roots_joint') { 18 } elseif ($name -eq 'checked_process') { 6 } else { 0 }
    conda run -n ORCJAX --no-capture-output python -B -m "$m.signed_audit" @cli --cpu $core --preflight "$v/process_control" --fit "$src/cohort/$name" --training "$src/train/$name" --validation "$src/validation/$name" --output "$fresh/signed_audit/$name"
    if ($LASTEXITCODE -ne 0) { throw "signed audit $name" }
}
```

## 先导控制与异常重放

各行独立读取已登记的原输入，按需复算。第一版 `roots_joint` 第 730 步的权重见[交接记录](V1_MILESTONE.md)。`check_order` 使用原损失组第 5 步，`signed_control` 使用中断过程组第 5 步，两份权重不能互换。检查结果在[异常记录](V2_CHECKS.md)中分别说明。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.projection_control" @fitargs --cpu 0 --output "$fresh/projection_control"
conda run -n ORCJAX --no-capture-output python -B -m "$m.process_control" @fitargs --cpu 10 --output "$fresh/process_control"
conda run -n ORCJAX --no-capture-output python -B -m "$m.process_probe" @fitargs --cpu 10 --failed "$v/cohort/process" --output "$fresh/process_probe_prefix"
conda run -n ORCJAX --no-capture-output python -B -m "$m.signed_control" @fitargs --cpu 10 --preflight "$v/process_control" --failed "$v/cohort/process" --probe "$v/process_probe_prefix" --output "$fresh/signed_check"
conda run -n ORCJAX --no-capture-output python -B -m "$m.check_order" @fitargs --cpu 4 --pretrained "$x/cohort/roots_pre" --pilot "$v" --output "$fresh/check_order"
conda run -n ORCJAX --no-capture-output python -B -m "$m.observe_guard_test" @cli --pilot "$v" --output "$fresh/observe_guard" --cpu 14
conda run -n ORCJAX --no-capture-output python -B -m "$m.canopy_readback" @cli --shared "$x" --pilot "$v" --cpu 14 --output "$fresh/canopy_readback"
```

## 重新训练与原严格评估

以下逐组执行，保留原训练预算。十轮两组均从 `roots_pre` 第 1460 步和原归一化量开始。`--pilot` 用于核验预检和读取训练标签。四轮的五组只用于复现历史比较。初始过程组的失败重放另列。

```powershell
$cores = [ordered]@{control=0; all=6; projected=12; signed_control=6; signed_process=10; checked_control=4; checked_process=12}
foreach ($name in $cores.Keys) {
    $core = $cores[$name]
    $dest = "$fresh/cohort/$name"
    if ($name.StartsWith('checked_')) {
        conda run -n ORCJAX --no-capture-output python -B -m "$m.checked_fit" @cli --cpu $core --mode $name --pilot "$v" --fit "$x/cohort/roots_pre" --epochs 10 --years 6 --batch 2 --case-cache 32 --rate 0.00025 --save-every 36 --output $dest
    } elseif ($name.StartsWith('signed_')) {
        conda run -n ORCJAX --no-capture-output python -B -m "$m.signed_fit" @fitargs --cpu $core --mode $name --preflight "$v/process_control" --check "$v/signed_check" --output $dest
    } else {
        conda run -n ORCJAX --no-capture-output python -B -m "$m.projection_fit" @fitargs --mode $name --cpu $core --output $dest
    }
    if ($LASTEXITCODE -ne 0) { throw "training $name" }
    foreach ($group in @('train','validation')) {
        conda run -n ORCJAX --no-capture-output python -B -m "$m.rooted_assess" @cli --cpu $core --group $group --fit $dest --output "$fresh/$group/$name"
        if ($LASTEXITCODE -ne 0) { throw "evaluation $name $group" }
    }
    conda run -n ORCJAX --no-capture-output python -B -m "$m.long_shared" @cli --cpu 20 --output "$fresh/long_assess/$name" --physical "$x/long_panel" --fit $dest --training "$fresh/train/$name"
    if ($LASTEXITCODE -ne 0) { throw "long evaluation $name" }
}
```

原过程组在第六次更新中断，以下仅复现失败。原始 `cohort/process/failure.json` 的 SHA-256 为 `cb4c1816464b17ae5ebe89a64e254fc35982f9e627376a4198e22423a6052d98`。保留进程错误、最后一个有效检查点和失败样例。第 5 步的耗时记录只包括已完成部分。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.process_fit" @fitargs --preflight "$v/process_control" --cpu 10 --output "$fresh/cohort/process"
```

## 独立数值包的一年核对

这次检查在 ORCJAX 标准输入中运行。使用第一版根系包，观测器不读取教师文件。以下保留原脚本，仅改输出目录。

```powershell
$src=@'
from pathlib import Path
import sys, json, time
from types import SimpleNamespace
import numpy as np
from research.monthly_coarse_graining import checked_observe as safe, hybrid_observe as orig
from research.monthly_coarse_graining.memory_inputs import runtime
from research.monthly_coarse_graining.fit_water import identity, scripts
from research.monthly_coarse_graining.delivery_capture import sha
from research.monthly_coarse_graining.fit_horizon import write
root,cache,folder,dest=map(Path,sys.argv[1:])
a=SimpleNamespace(cpu=14,root=root,cache=cache)
t=time.process_time()
proc,ident=runtime(a)
run=identity(a)
assert folder.name=="bundle" and folder.parent.name=="rooted-48y"
ref,meta=orig.load(folder,ident,run["physics"],1)
q=np.ones(4)
base,_=ref.evaluate(q)
run.update(bundle=meta["bundle_sha256"],sources=scripts(("checked_observe","checked_fit","hybrid_observe","signed_rooted","negative_gpp")),cases={})
for signed in [False,True]:
    observer,info=safe.load(folder,ident,run["physics"],1,signed=signed)
    assert info["bundle_sha256"]==run["bundle"]
    result,cost=observer.evaluate(q)
    np.testing.assert_allclose(base.estimate,result.estimate,rtol=0,atol=1e-8)
    np.testing.assert_allclose(base.jacobian_multiplier,result.jacobian_multiplier,rtol=0,atol=1e-8)
    row=dict(years=observer.years.tolist(),shape=list(result.estimate.shape),max_value=float(abs(result.estimate-base.estimate).max()),max_jac=float(abs(result.jacobian_multiplier-base.jacobian_multiplier).max()))
    print(signed,row,flush=True)
    run["cases"][str(signed)]=row
run.update(cpu_s=time.process_time()-t,peak_mib=proc.memory_info().peak_wset/2**20)
dest.mkdir()
write(dest/"run.json",run)
write(dest/"complete.json",dict(run=sha((dest/"run.json").read_bytes())))
'@
$src|conda run -n ORCJAX --no-capture-output python -B - "$root" "$cache" "$x/independent/rooted-48y/bundle" "$fresh/bundle_check"
```

## 核对清单

清单保留每个报告路径、状态、当时的 Git HEAD、逻辑核、进程时间、峰值工作集、所在目录的文件数、字节数及 SHA-256。墙钟未记录时填 `NA`。摘要范围为各报告的整个目录树，含成功或失败收据、训练检查点和落盘数组。第一版旧输入、空目录、成图、代码测试和缓存不计入该表。中断训练的目录摘要也包括单列的 `failure.json`。

逐个核对了原报告列出的脚本摘要。唯一需还原换行的是[第一版逐日误差读取脚本](ROOTED_ERROR_BUDGET.md)，原 CRLF 摘要以 `98d88fdf` 开头，Git 的 LF 摘要以 `1df7f8ad` 开头。只把换行还原后与原文件哈希完全相同。清单中所有结果文件仍按实际字节计算。每个目录的摘要按以下命令复算，无需运行模型。

```powershell
$source = @'
import csv, hashlib, sys
from pathlib import Path

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

base = Path(sys.argv[1])
with Path(sys.argv[2]).open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream, delimiter="\t"):
        report = base / row["report"]
        assert digest(report) == row["report_sha256"], report
        folder = report.parent
        relative = lambda path: path.relative_to(folder).as_posix()
        files = sorted((p for p in folder.rglob("*") if p.is_file()), key=relative)
        assert len(files) == int(row["files"]), folder
        assert sum(p.stat().st_size for p in files) == int(row["bytes"]), folder
        index = "".join(digest(p) + "  " + relative(p) + "\n" for p in files)
        assert hashlib.sha256(index.encode()).hexdigest() == row["directory_sha256"], folder
        print(row["status"], row["report"])
'@
$source | conda run -n ORCJAX --no-capture-output python -B - "$v" "research/monthly_coarse_graining/V2_RUNS.tsv"
```

## 本轮直接成本

[清单](V2_RUNS.tsv)的 47 份记录中，46 份完成，1 份在第 5 步之后中断。共 5,138 个文件、1,035,075,432 字节。按进程报告合计 15,138.53 核秒，约 4.21 核小时。各进程的工作集峰值最高约 1,896 MiB。这是登记运行的合计，未含未形成收据的早期尝试、中断检查点之后的耗时、编图测试、原先标签、原预训练与第一版评估，不能用来估计新站一次预测费用。

| 本轮内容 | 已记录核秒 |
| --- | ---: |
| 7 组完整训练与 1 组中断前的已记录部分 | 12337.59 |
| 7 组末步训练站严格评估 | 608.77 |
| 7 组末步开发验证站严格评估 | 112.91 |
| 7 组末步长站严格评估 | 211.14 |
| 第一版与 4 组新权重的有符号日碳审核 | 1061.05 |
| 三份严格结果复核 | 75.94 |
| 原误差诊断、控制检验、有效前缀重放、冠层置换及观测入口检查 | 731.14 |

绘图与复核方法见[逐站图说明](V2_FIGURE.md)。最后一次联合回归使用 ORCJAX、CPU16 单线程、双精度。18 个测试文件的 74 项测试全部通过，用时 87.72 核秒，进程峰 2,837 MiB。这些测试覆盖本轮新增模块和直接相关入口，未执行主仓库完整测试。命令使用上文的环境设置。

```powershell
conda run -n ORCJAX --no-capture-output python -B -c "import time,psutil; p=psutil.Process();p.cpu_affinity([16]);t=time.process_time();import pytest,sys;status=pytest.main(sys.argv[1:]);print('CPU',time.process_time()-t,'Peak MiB',p.memory_info().peak_wset/2**20);sys.exit(status)" -q tests/test_monthly_canopy_readback.py tests/test_monthly_check_order.py tests/test_monthly_checked_observe.py tests/test_monthly_null_projection.py tests/test_monthly_pilot_review.py tests/test_monthly_process_fit.py tests/test_monthly_projection_fit.py tests/test_monthly_projection_review.py tests/test_monthly_rooted_error_budget.py tests/test_monthly_signed_audit.py tests/test_monthly_signed_rooted.py tests/test_monthly_negative_gpp.py tests/test_monthly_hybrid_observe.py tests/test_monthly_inverse_backend.py tests/test_monthly_shared_fit.py tests/test_monthly_rooted.py tests/test_monthly_v2_figure.py tests/test_monthly_transfer_figure.py
```
