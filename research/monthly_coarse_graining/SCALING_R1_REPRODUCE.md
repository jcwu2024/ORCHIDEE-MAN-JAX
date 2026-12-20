# 第一轮的复算和证据目录

[登记协议](SCALING_R1_PROTOCOL.md) · [时间诊断](RESPONSE_TIMING_RESULTS.md) · [教师恢复](EXPAND_TEACHER.md) · [弱参数](WEAK_DIRECTIONS.md) · [四轮计划](SCALING_PLAN.md)

## 运行边界

本轮为 Windows 本地 CPU 开发。固定研究工作树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`，输入来自 `E:/ORCHIDEE-MAN-JAX`。不在主树修改源码。单次进程固定一个逻辑核，线程数 1，ORCJAX、Python 3.11.15、JAX 与 JAXlib 0.10.1、Optax 0.2.8、NumPy 2.4.6、float64。命令、Python 路径、实际导入路径、Git 版本、物理树、源码摘要、输入和运行环境以各自的 JSON 为准。数值包必须来自已验收物理树 `6219279e75803ed1d36847771e56e18689a55001`。

| 内容 | 固定来源或首个实现提交 |
|---|---|
| 原 32 个训练名额与 8 个开发验证名额 | `compact_20261219/panel`，清单 `9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1` |
| 原 29 站预训练 | `shared_20261219/cohort/roots_pre` 的第 1,460 步，权重 `260af5c1f08e09acbd3f9abbc718826f1f80e85f27a943a3778b0acf0777dd9c` |
| 原研发对照 | `v2_20261220/cohort/checked_control` 第 730 步，权重 `fba38f4065707d998cf0de65f28e0b064a16b4b730ff2045b4348e4e219c5721` |
| 冻结空间和候选顺序、冻结训练与诊断 | `3fed736e` 和 `baef65b1`。归一化来自原预训练。新增站没有进入本轮训练 |
| 自主逐日时间重放、零变化控制与扩充 | `3ed647c4`、`abc17eae`。沿用 C108 1962 年末重启，时钟 35040，1963–1968 年末 140160 |
| 成对求导与训练 | `9aaf645d`。目标、顺序、预检和初始权重共同签收。两组从空 Adam 起步 |
| 单参数与 ARJV 审核 | `713aeb39`。原方向补采样本来自 `shared_20261219/directions`，这批单独的扰动不用于训练 |
| 时间图、训练与评估复核、扩充清单读回 | `750eb7b7`、`6b774750`、`1f64e729` |

## 在研究工作树中复算

以下以 PowerShell 7 为例。使用原有输出的只读入口时取 `$saved`。需要重算训练或结果时用空的 `$o`。历史 `complete.json`、输入和源代码都保留。文件摘要覆盖本机运行命令、计时等字段，重跑的报告摘要会随实际执行而改变。

```powershell
if((git rev-parse --show-toplevel) -ne 'C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX' -or (git branch --show-current) -ne 'research/efficient-differentiable-hybrid' -or (git rev-parse HEAD:jax_orchidee) -ne '6219279e75803ed1d36847771e56e18689a55001'){throw 'unexpected worktree'}
$ErrorActionPreference = 'Stop'
$root = 'E:/ORCHIDEE-MAN-JAX'
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$x = "$b/shared_20261219"
$v = "$b/v2_20261220"
$panel = "$b/compact_20261219/panel"
$saved = "$b/scaling_round1_3fed736e"
$o = "$b/scaling-repeat-$(Get-Date -Format yyyyMMdd-HHmmss)"
$m = 'research.monthly_coarse_graining'
$cache = Join-Path (Get-Location) 'tmp/scale1/reproduce'
$env:PYTHONUTF8='1';$env:JAX_ENABLE_X64='1';$env:JAX_PLATFORMS='cpu';$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1'
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT=$root
$cli=@('--root',$root,'--cache',$cache,'--panel',$panel)
$start = @('--fit',"$x/cohort/roots_pre",'--epochs','10','--batch','1','--rate','0.00025','--case-cache','32','--save-every','29')
git rev-parse HEAD
git status --short
conda run -n ORCJAX --no-capture-output python -B -c "import sys,jax_orchidee as j; print(sys.executable,j.__file__)"
```

### 1　启动前控制和联合训练

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.response_preflight" @cli @start --pilot "$v" --cpu 2 --output "$o/preflight"
if ($LASTEXITCODE) {throw "preflight"}
conda run -n ORCJAX --no-capture-output python -B -m "$m.response_pair" @cli @start --preflight "$o/preflight" --cpu 2 --mode pair_zero --output "$o/cohort/pair_zero"
if ($LASTEXITCODE) {throw "pair_zero"}
conda run -n ORCJAX --no-capture-output python -B -m "$m.response_pair" @cli @start --preflight "$o/preflight" --cpu 4 --mode pair_delta --output "$o/cohort/pair_delta"
if ($LASTEXITCODE) {throw "pair_delta"}
```

本轮两组实际并行，每组绑定一个核。顺序运行以上命令也可复算。用于计算原标量目标的独立对照，以及 34,512 维梯度、日通量和新增项等保存在 `preflight/comparison.npz`。预检另测无效根系输入，检查错误能在优化器更新前传出。该控制验证零系数的权重梯度与原实现一致，无法替代生态参数梯度的物理回代检验。

**若遇技术中断。** 保留原目录和所有日志，核对剩余样本顺序与原输入，沿用原命令和保存频率，在另一个空目录中使用 `--resume <上段完整路径>`。不得跳过科学检查失败的样本。续跑段会从上一段末次已写入的权重和 Adam 恢复，保存一份相同的接续点。末步汇总按命令中记录的路径追溯各段，核验前一报告摘要、已完成样本记录、优化器、两处权重和全部保存点。跨段累计可核对的进程时间，未保存的中断开销标为可能缺失。单段的计费口径保持原样。

曾在临时目录用实际的第 0、58 步保存点验证 `shared_fit.resume_training`，恢复并再次保存的权重与优化器摘要均与原件相同。该检查不进行额外更新。

### 2　严格、有符号与长时段入口

```powershell
foreach ($name in @('pair_delta','pair_zero')) {
    $dest="$o/cohort/$name"
    foreach ($part in @('train','validation')){
        conda run -n ORCJAX --no-capture-output python -B -m "$m.rooted_assess" @cli --cpu 12 --group $part --fit "$dest" --output "$o/$part/$name"
        if ($LASTEXITCODE) {throw "strict $name $part"}
    }
    conda run -n ORCJAX --no-capture-output python -B -m "$m.signed_audit" @cli --cpu 12 --preflight "$v/process_control" --fit "$dest" --training "$o/train/$name" --validation "$o/validation/$name" --output "$o/signed_audit/$name"
    if ($LASTEXITCODE) {throw "signed $name"}
    conda run -n ORCJAX --no-capture-output python -B -m "$m.long_shared" @cli --cpu 20 --output "$o/long_assess/$name" --physical "$x/long_panel" --fit "$dest" --training "$o/train/$name"
    if ($LASTEXITCODE) {throw "long $name"}
}
conda run -n ORCJAX --no-capture-output python -B -m "$m.response_summary" --study "$o" --panel "$panel" --pilot "$v" --shared "$x" --output "$o/review" --cpu 12
```

- `rooted_assess` 调用原非负日 GPP 入口，跨段传递完整状态。训练组复算原五组参数，验证组复算原配置、`mixed_lo` 和 `mixed_hi`。失败站和失败臂分别保留。严格组同一 CPU 12，长时段沿用固定 CPU 20。
- `signed_audit` 复用原有符号日碳入口，分别保存日输出和终态，按[前轮规定](V2_CHECKED_PLAN.md)比对离散量、零值及连续量。它还计算训练站同冠层条件诊断，属于核对开销。
- `long_shared` 从同一初态自主推进 48 年。按原流程校验前六年、每一年的物理参考、后 24 年通量总和和期末库存。历史参考只在四个预定训练站中有三个完整站。
- `response_summary` 校验全部更新、权重、归一化、Adam、两组来源和评估收据。用原存档的日序列重新计算训练与验证分数，逐站差见 `review/paired.csv`。A0 是 A 只取原配置、六种变量等权的结果，D 为参数响应，A 汇总全部情景。A0 和六年累计 GPP 的百分比误差分开计算。评价站不增删，汇总区分各自成功站、两组共同站及含历史对照的三组共同站。弱参数和长时段单列，不把验证得分合并成一个主观总分。
- 若只重算汇总，输入路径 `--study` 指向 `$saved`，输出 `--output` 指向新建的 `$o/review`。三个入口及其评分没有打开独立检验站、确认站或新空间块的科学输出。

### 3　教师扩充和样本清单

生成教师的正式命令与重启规则见[独立教师目录说明](EXPAND_TEACHER.md)。该程序使用固定目录，已完成站经核对后直接返回，不删除或覆盖旧结果。完整的 31 个名额均有终态，且不存在未解决的技术故障时，再执行以下只读核验。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.scaling_cohort" --root "$root" --cache "$cache" --output "$o/cohorts" --cpu 14
```

`scaling_cohort` 通过 `shared_data.load_case`、`shared_data.reference` 和 `daily_fit.sample` 逐站、逐臂读回数据。旧清单、阈值和读取器不变。新目录由扩充收据定位，严格核对来源、五臂一致的 54 个字段、六年连续时钟、物理有效性和训练样本形状。只输出可重建清单，不拟合归一化量。原有三个未通过名额记入 `original_failed`，新增失败及其原因保留在 `rows`。

`cohorts/cohorts.tsv` 使用预先指定的 10A、10B、原完整站和扩充后的实际通过集合。附带的等站数比较只用原有空间块。每块取原站和第一个依既定顺序通过全部检查的新增站。按首个可配对站的候选顺序，取最大偶数个可配对块。分散组每块取一原站，两个加密组分别取奇数或偶数位块的两站。这里确定可读的名单，本轮没有训练这些子集。其余 26 个名额继续留存。

### 4　其他诊断和可视化

- 时间重放的完整命令见[时间诊断](RESPONSE_TIMING_RESULTS.md)。七站单参数方向和跨窗比较见[弱方向](WEAK_DIRECTIONS.md)。两组资料均限于旧训练区。
- 两张图的输入均为已经签收的输出。第一张直接读取本轮时间报告并固定其 SHA-256。第二张读取末步比较与逐站 CSV。提供中文无衬线字体，绘图审查环境在 `PYTHONPATH` 提供 `audit_panel_alignment.py`，另用 PyMuPDF 审查 PDF 文字与碰撞。无此可选审查模块时省略 `--audit` 可生成未经排版验证的本地副本。

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) 'tmp/scale1/mplconfig'
conda run -n ORCJAX --no-capture-output python -B -m "$m.timing_figure" --timing "$saved/timing/checked_control" --output "$o/figures/timing" --audit
conda run -n ORCJAX --no-capture-output python -B -m "$m.scaling_figure" --review "$saved/review" --output "$o/figures/comparison" --audit
```

### 5　轻量回归

```powershell
$env:TMP=(New-Item -ItemType Directory -Force -Path "tmp/scale1/pytest").FullName
$env:TEMP=$env:TMP
$env:JAX_COMPILATION_CACHE_DIR=Join-Path (Get-Location) 'tmp/scale1/tests'
conda run -n ORCJAX --no-capture-output python -B -c "import time,psutil; p=psutil.Process();p.cpu_affinity([12]);t=time.process_time();import pytest,sys;status=pytest.main(sys.argv[1:]);print('CPU',time.process_time()-t,'Peak MiB',p.memory_info().peak_wset/2**20);sys.exit(status)" -q -o cache_dir=tmp/scale1/pytest_cache tests/test_monthly_check_order.py tests/test_monthly_expand_roster.py tests/test_monthly_expand_teacher.py tests/test_monthly_independent_response.py tests/test_monthly_long_analyze.py tests/test_monthly_long_panel.py tests/test_monthly_long_shared.py tests/test_monthly_negative_gpp.py tests/test_monthly_pilot_review.py tests/test_monthly_process_fit.py tests/test_monthly_projection_review.py tests/test_monthly_response_pair.py tests/test_monthly_response_review.py tests/test_monthly_response_summary.py tests/test_monthly_response_timing.py tests/test_monthly_rooted_error_budget.py tests/test_monthly_rooted_span.py tests/test_monthly_rooted.py tests/test_monthly_scaling_cohort.py tests/test_monthly_scaling_figure.py tests/test_monthly_shared_fit.py tests/test_monthly_shared_score.py tests/test_monthly_signed_audit.py tests/test_monthly_signed_rooted.py tests/test_monthly_timing_figure.py tests/test_monthly_weak_directions_compare.py tests/test_monthly_weak_directions.py
```

本机通过 117 项测试，末次单逻辑核进程 56.53 CPU 秒、峰值工作集 3,003 MiB。第一轮最初的计费只估计两次联合训练与 31 个教师名额。逐项费用另报零变化控制、预检、时间诊断、七站弱响应、六年评估、长时段评估、样本读回和汇总。并行任务的进程 CPU 秒可以相加，墙钟秒不能按同样方式推算等待时间。

## 正式输出核验

[首轮清单](SCALING_R1_RUNS.tsv)含 21 个互不重叠的目录。每行指定一份报告或图件，目录摘要按相对路径的正斜杠形式逐文件排序，逐行写入 SHA-256、两个空格、相对路径和 LF 后再取 SHA-256。预期读回 4,187 个文件、3,297,928,176 字节，已计费 13,363.171875 CPU 秒。目录中包括收据和制图附件。独立复算请另用空目录，避免改变封存目录的文件清单。

- 教师目录跨多个提交，以[逐站读回](EXPAND_TEACHER_RESULTS.md)记录为准，计费包括重建控制、31 个名额和最终读回，前四站已包含在内。训练输入核验 `cohorts` 另计。
- `weak/compare` 原收据没有计时，另行计时的相同文件复算见[单参数结果](WEAK_DIRECTIONS_RESULTS.md)。两张图和未记录费用的部分用 `NA` 表示。
- 两个训练收据均为 `9aaf645d`，后续完整审查含 `04b0933e` 的多段核验。原权重、输入、独立组和主物理树未更换。训练和预测中涉及的检查见[本轮结果](SCALING_R1_RESULTS.md)。
- 开发验证结果还由单独的 NumPy 计算复核。直接读取每站三条逐日序列，用固定无闰月长逐月切片、各年最后一天取库存。先分别计算两个模型的参数变化，再将变化量相减。三组 A、A0 和 D 与原程序逐站最大绝差 1.11×10⁻¹⁶。方向分母、符合数、逐站差值和所有去掉单站的均值在相同分母下复核通过。

在上文 PowerShell 环境中核对已有正式结果。

```powershell
$source=@'
import csv, hashlib, sys
from pathlib import Path

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

root = Path(sys.argv[1])
with Path(sys.argv[2]).open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream, delimiter="\t"))

covered = set()
for entry in rows:
    report = root / entry["report"]
    assert digest(report) == entry["report_sha256"], report
    folder = report.parent
    relative = lambda p: p.relative_to(folder).as_posix()
    files = sorted((p for p in folder.rglob("*") if p.is_file()), key=relative)
    assert covered.isdisjoint(files), folder
    covered.update(files)
    assert len(files) == int(entry["files"]), folder
    assert sum(p.stat().st_size for p in files) == int(entry["bytes"]), folder
    index = "".join(digest(p) + "  " + relative(p) + "\n" for p in files)
    assert hashlib.sha256(index.encode()).hexdigest() == entry["directory_sha256"], folder
assert covered == {p for p in root.rglob("*") if p.is_file()}
seconds = sum(float(e["cpu_s"]) for e in rows if e["cpu_s"] != "NA")
print(len(rows), len(covered), sum(p.stat().st_size for p in covered), seconds)
'@
$source | conda run -n ORCJAX --no-capture-output python -B - "$saved" "research/monthly_coarse_graining/SCALING_R1_RUNS.tsv"
```
