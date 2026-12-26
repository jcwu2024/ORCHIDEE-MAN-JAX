# 统一 Compact 的实验与复算方法

本轮从 `43195c43` 开始。`e4d9a998` 引入单入口候选，`d8a361c6` 将其设为包的默认命令。两者都调用 `unified.run`、`phase_long.produce` 和 `phase_scan.advance`。所有试验限定在 `research/compact-physics` 和已登记训练站。实验封存于 `20261226-unified`。各回执固定提交、脚本文件 SHA-256、Python 包、算子环境、实际命令、来源与运行时钟。站级版本及准入见 [UNIFIED.md](UNIFIED.md) 和 [UNIFIED_RUNS.tsv](UNIFIED_RUNS.tsv)。该表是独立研究证据索引，不向 D5/D6 登记新教师。

## 物理和边界

1. 共享代码的基准是完整 JAX 的 `jax_orchidee` Git 树 `6219279e75803ed1d36847771e56e18689a55001`。配置、实际冻结开关及逐项 Fortran 来源见 [FREEZE.md 的物理来源和时序](FREEZE.md#物理来源和时序)。本次运行没有修改这些公式，也没有重做完整 JAX 对 Fortran 的验收。
2. [scope.py](scope.py) 仅为切换已冻结 D5/D6 档案。它先于研究读取器导入，不能根据站名选择计算模式。读取器仍检查原协议、纯训练身份、站号与 USDA、论文原参、强迫及年包链。原生步长 1800 秒、无闰历、PFT14 满覆盖、活动矿质土块 4。所有通过预检的站都用 [phase_scan.advance](phase_scan.py)，包括建群和以后每个半小时。USDA 2 沿用 D5 的标量常数绑定，其他土类按编号取值。
3. [transition.py](transition.py) 调用完整 JAX 的热学递推、水文冻结比例、主求解、辅助蒸发限制、分层水分、根系和胁迫内核。旧状态的总水和土温决定入口冰，正常求解后用入口比例求液态水，再由更新的总水和原温度重算辅助比例。把真实液态水、总水、土温、根层供水与冻结诊断带到下一步。土壤热容和热通量进入下一步能量平衡。仍使用同一组地表交换、蒸散、日碳分配与周转函数。旧暖区积分器仅用于历史复算和独立诊断。
4. 原气象检查在压缩强迫前执行。降雪、空气温度 ≤273.15 K 或已有雪层未获支持。地表温度与空气、土壤温度分别处理。相变按源式执行，土温进入相变带的半小时数与水文冻结比例非零的半小时数分别统计。两者使用的时点和垂向网格不同。全年最低土温 ≤273.15 K、年末存在含冰或仍在相变带时，[domain.phase_extent](domain.py) 拒绝整站交付。该范围保护不修改物理阈值、温度或水分。
5. 预检拒绝或原配对失败只接受独立完整的、同站同参的 1961–2010 全 JAX 冷启动结果。绝不从失败前缀接续。没有可信全程结果就停止。未知异常、损坏、非有限、错误时钟、不闭合等硬错误不能转换为通过。未登记站必须先有经授权的独立输入和配对，不能拿相邻站或相同土类代替。

## 证据如何判读

- [phase_long.py](phase_long.py) 每站两次从时钟零开始，1961 年第 1 天单独建群，再算 364 天和 49 个整年。第一遍只以内存状态连续推进。第二遍开 54 字段输出并逐年写盘、读回同一条轨迹的状态。首步、首日末、逐日 33 列、年首、年末和标签重叠部分均做逐位对照。两者都不把完整 JAX 的中间状态喂给 Compact。
- [phase_pair.py](phase_pair.py) 读取独立年包。保留十列每日绝差 ≤10⁻⁸、零 GPP 日相同、连续状态逐项 ≤10⁻⁸ + 10⁻¹⁰ × |参考值|、离散量完全相同、活碳与 NPP 账、水与能量账及原始过程检查。包括首步和首日、各年首日末 9 项、年末 44 项、首步加各年首日末和年末共 101 组液态水和冰。AE 沿原规则把土块通量投影到网格。生物量按日末 Mg 干物质/ha 报告。逐年增量按各轨迹自己的期初库存求差，另外重算 D6 的全期、前 35 年和后 15 年窗口。增长统计不另设放宽准入的阈值。
- [phase_reader.py](phase_reader.py) 两次单独读取到 1995 和 2010 年的 15 项目标集。前缀读取不打开后期目标块。检查 D5 无损字节编码、`multisoil_net.item` 的 conditional 和 joint 两条读取路径。仅验证可读性，未调用训练或登记教师。日内和跨年字段相位均以原生半小时源步为准。
- [legacy_labels.py](legacy_labels.py) 另外核对 6 站旧标签，按 `multisoil_control.delta` 计数位模式、绝差、离散量和零 GPP 日。逐站核验历史 `control` 回执。对 021 还调用 `old_inputs`，核对 D2 原输入与 D5 逐块旧版的数值和位模式，所有 5 年末和首日末均保留。新旧版标签混合容差以旧值为参照，不能替代与独立完整 JAX 的核对。Compact 独立配对报告中的 `trace_and_regression` 指两遍本机调用的观测、分段和重启回归。旧 D5 还有 021 的 D2 强制逐位控制，见 `multisoil_control.check`。后一项在本批单独保留，明确失败，禁止用本批配对结果代替 D5 的 `control.passed`。
- [phase_controls.py](phase_controls.py) 暖站速度诊断以该站旧暖区自己的 1961 年末为共同入口，重放 1962 年整年。两路都只返回 Column 和 33 个日字段，开启原检查，每次阻塞到设备完成。读取、主机到设备传递、lower、compile、热身分别记录。热身后按旧、新、新、旧顺序重复两组，取每路四次墙钟和 CPU 中位数。旧版和既有 1962 年记录必须逐位相同，每次重算也须逐位相同。编译缓存可命中，站间 compile 时间不是统一清空缓存下的基准。共享入口计时不用于轨迹配对。50 年正式运行另报生成、配对和读取成本。
- [native_cycle.py](native_cycle.py) 用完整 JAX 的冷启动及原换年入口。根据论文脚本 `fortran_run_scripts/paper_250919/Job0_bio` 315–322、`hydrol.f90` 1727–1748、3039–3058 和 `driver/orchestration.py::paper_1961_driver_restart_year_start_day_result` 13228–13440，使用原生年度重启语义。内存连续传递同样执行每年该执行的根权重建、热诊断初始化和淹水控制更新。采集与不采集两次都从 1961 年冷启动，另以采集轨迹的年末状态落盘回读并重算 1962。保存动态叶的原始字节，形状、类型及静态结构取自进程内已验证的原生状态。该检查只证明同一运行环境和结构下的恢复。记录首日、每 28 天块末及年末状态摘要，核验 D6 年包、每日十列、日末活碳和全部回调。
- [native_year.py](native_year.py) 以真实首日建群和真实年界的完整 JAX 序列构造目标。六列日观测另加 14 项连续标签。半小时入口 `humrel/qsurf`，过程 `growth/shumdiag/stempdiag`，日初 `lai/veget/vcmax/temp_growth/inundation`，日末 `next_humrel/next_qsurf/moisture/roots`。`growth` 取 HYDROL 更新后交给 STOMATE 的胁迫。逐步核对相邻出口和入口，并独立核对 1961 年末和 1962 首日末快照。通过读取和两引擎的各标签数值一致分开判定。
- [heat_audit.py](heat_audit.py) 只用每条轨迹自身的正式日末状态重放 1961 年第 2 日至 1962 年末。冷启动建群日不在这个额外检查内。每次复放需与本轨迹原日量、末状态以及适用的半小时标签逐位相同。先复核上一轮 1962 年 1 月 2–29 日的热通量事件，再报告更长窗口。保留逐项混合容差和完整时钟清单。未把热通量当成无反馈的输出。
- [legacy_heat.py](legacy_heat.py) 另用 249 旧暖区 D6 失败回执中已完成的 1961 年。核对该轨迹自己的首日末输入、全年末摘要和账，再取有、无观测的 33 列日值与终态作逐位对照。比较时限源步 49–17520。绝不尝试让旧版越过 1962 年中断点，也不向主轨迹注入任何中间值。
- [native_response.py](native_response.py) 只在内存中复制该站论文配置，按 `multisoil_labels.ARMS` 替换 PFT14 的 VCMAX25 一行。每个扰动从建群前开始，完整 JAX 由 D6 原驱动 `multisoil_native.simulate` 每 5 年一个进程，核实两个参数消费端、独立 ARJV、驱动、CO₂、时钟、状态、日量、碳账和前后摘要链。跨进程只从该扰动自己的末态接续。[response.py](response.py) 在独立 Compact 冷启动上应用同一参数，复算原门限。另报两条扰动轨迹相对各自原参的响应之差。141 的正向扰动另与 D6 旧暖区存档对照。
- [phase_grad.py](phase_grad.py) 复用 D5 的四参数倍率、指标、分支计数和中心差分判据，覆盖前两年建群、实际年界及 249 的自然相变。日通量取均值、库存取期末。原参切向前向值须与普通前向满足 2×10⁻⁹ + 10⁻¹⁰ × |原值|，分支标志相同。两档步长 10⁻⁵、10⁻⁶ 都保留，按原规则至少一档所有比较满足 10⁻⁶ + 10⁻⁴ × max(|JVP|, |中心差分|)。这不验证完整 JAX 的导数、全程反向梯度或同化。[legacy_grad.py](legacy_grad.py) 复用 D5 的 multisoil_grad.run_case 在 1961 年单独重算 7、28、365 日。两站这一年均未进入相变带。
- 249 的 +10% 在年末触发了现有 `icy_year_boundary`。最初命令留存 `failure.json`。随后仅给 [response.py](response.py) 加上同参整站回退，复用 [unified.fallback](unified.py) 和逐年完整 JAX 校验。原参、扰动、起始时钟、年包摘要和独立 ARJV 均单独核实。回退与 Compact 不对接任何状态。已有 141 同参完整配对同时作零改动对照。
- [response_boundary.py](response_boundary.py) 只接受被拒、没有水文冰且没有进入零度以下的年末过渡带案例。仅诊断实际停止的当年及下一年首日，复核同一事件和原始拒绝决定。Compact 从自己的前一年末恢复，检查下一日不落盘和落盘后带观测调用之间的差异。完整 JAX 由该参数自己的原生年末重启，复用年初原生执行器，核对采集开关和完整 48 步。双方各自计算，保留年末、首日、逐日和通量判据。无论诊断结果如何，正式产品仍为完整 JAX。
- [response_capacity.py](response_capacity.py) 从已封存的 249 减参完整 JAX 和被拒的完整 Compact 自身年末状态取水分与热容，复用 `transition.diagnostics` 及 `thermosoil_humlev`。限定 2006–2010 年末实际两版均高于相变带、无水文冰和积雪的 5 个时点。来源为 `hydrol.f90::hydrol_soil` 6729–6741、`thermosoil.f90::thermosoil_humlev` 2310–2325、2349–2354 及 `thermosoil_getdiff` 2704–2715、2731–2740。对非 LAIdev 分支，消去两侧相同的有机和矿质干热容项，比较含水量差应产生的热容差和实际差值。未重算轨迹。
- [native_profiles.py](native_profiles.py) 按已记录的新旧版本目标超限时间点，在验证全期档案后，选择 101.0-117.0 与 221.0-089.0 的 7 个 D5/D6 原生年包做半小时复放。每年取该站完整 JAX 自己的首日末和上一年末时钟绑定，从第 2 天到第 365 天做有、无回调的两次复放。13 个连续 28 日块末逐一比对，日值和年末状态必须与档案相同。比较这批窗口内的 11 层 stempdiag / shumdiag，层号从 1 开始。该诊断不接续任何 Compact 轨迹，不作为新教师。

## 本机复算

在独立工作树里执行。下列例子使用新的批次和私有缓存，只引用已经存在的 D5/D6 试点。每次一个进程，先核对有足够内存。需要精确复现本批计时或数据时使用索引所列 Git 版本、同平台和原运行参数，另选空输出目录。原件和校验回执不可覆盖。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
Set-Location -LiteralPath "$root/runtime/worktrees/compact-physics"
$pkg = 'research.compact_physics'
$id = [guid]::NewGuid().ToString('N')
$scratch = "$env:TEMP/compact-$id"
$dest = "$root/outputs/research/compact-physics/replay-$id"
New-Item -ItemType Directory -Path $scratch, $dest | Out-Null
$env:TEMP = $env:TMP = $scratch
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_DATA_ROOT = "$root/data"
$env:ORCHIDEE_OUTPUT_ROOT = "$scratch/outputs"
$env:JAX_COMPILATION_CACHE_DIR = "$scratch/compile"
$env:PYTHONDONTWRITEBYTECODE = $env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
function Confirm-CompactMemory {
    $os = Get-CimInstance Win32_OperatingSystem
    if ($os.FreePhysicalMemory -lt 16777216 -or $os.FreeVirtualMemory -lt 18874368) {
        throw 'Check physical memory and commit headroom first.'
    }
}
Confirm-CompactMemory
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$cfg = @('--root', $root, '--cache', "$scratch/compile", '--cpu', '20')
conda run -n ORCJAX python -B -c "import sys,jax_orchidee;print(sys.executable,jax_orchidee.__file__)"
if ($LASTEXITCODE) { throw 'ORCJAX environment' }
$site = '249.0-113.0'
$name = "station-$site"
conda run --no-capture-output -n ORCJAX python -B -u -m $pkg @cfg --case $site --output "$dest/$name"
if ($LASTEXITCODE) { throw 'station' }
$pin = (Get-Content "$dest/$name/complete.json" -Raw | ConvertFrom-Json).report
```

同一站从 Git 索引读回本批产品时先用 `UNIFIED_RUNS.tsv` 对照回执摘要。常规站点入口自动选档案。单独调用以下研究诊断或使用依赖研究数据的 Python 读取器时，在导入前设置 D5 的空字符串或 D6 的 `expand_837c9fb5`。这是既有数据来源的约束，与温度或计算模式无关。

```powershell
# 以下两站原生年界、标签、半小时和梯度对照仅限 141、249。
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
$cycle = "cycle-$site"
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.native_cycle" @cfg --case $site --output "$dest/$cycle" --candidate $name $pin
if ($LASTEXITCODE) { throw 'native control' }
$cyclePin = (Get-Content "$dest/$cycle/complete.json" -Raw | ConvertFrom-Json).report
foreach ($job in 'native_year','heat_audit') {
    conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.$job" @cfg --case $site --output "$dest/$job-$site" --candidate $cycle $cyclePin
    if ($LASTEXITCODE) { throw $job }
}
if ($site -eq '249.0-113.0') {
    $heat = "heat_audit-$site"
    $heatPin = (Get-Content "$dest/$heat/complete.json" -Raw | ConvertFrom-Json).report
    conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.legacy_heat" @cfg --case $site --output "$dest/history-$site" --candidate $heat $heatPin
    if ($LASTEXITCODE) { throw 'historical control' }
}
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.phase_grad" @cfg --case $site --output "$dest/grad-$site" --candidate $name $pin

if ($LASTEXITCODE) { throw 'scale derivative' }
$gradPin = (Get-Content "$dest/grad-$site/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.legacy_grad" @cfg --case $site --output "$dest/oldgrad-$site" --candidate "grad-$site" $gradPin
if ($LASTEXITCODE) { throw 'historical derivative' }

```

### 同站同参扰动

以下是独立诊断，按需要选站点和倍率。先按上文生成该站的常规结果，核对 `$name`、`$pin` 与站名对应。下文以 249 增参为例。将 `$arm` 设为 `vcmax25_minus` 重跑本段可得减参对照。同一扰动连续使用同一版本，每次只运行一个进程。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
# 每个扰动使用独立的 10 段完整 JAX。下一段只接本扰动上一段的摘要。
$arm = 'vcmax25_plus'
$previous = $name
$previousPin = $pin
for ($end=1965; $end -le 2010; $end+=5) {
    Confirm-CompactMemory
    $key = "native-$site-$arm-$end"
    conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.native_response" @cfg --sites $site --case $arm --output "$dest/$key" --candidate $previous $previousPin
    if ($LASTEXITCODE) { throw $key }
    $previous = $key
    $previousPin = (Get-Content "$dest/$key/complete.json" -Raw | ConvertFrom-Json).report
}
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.response" @cfg --sites $site --case $arm --output "$dest/response-$site-$arm" --candidate $previous $previousPin

if ($LASTEXITCODE) { throw 'response' }
```

249 的两个被拒案例各有独立的诊断。以下两段分别以对应扰动已经封存为前提。按各自的命令复放，无需重算原参或扩大参数范围。

```powershell
$site = '249.0-113.0'
$arm = 'vcmax25_plus'
# 仅当同一扰动触发无水文冰的年末相变带拒绝时，复算独立年界诊断。
$trial = "response-$site-$arm"
$trialPin = (Get-Content "$dest/$trial/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.response_boundary" @cfg --sites $site --case $arm --output "$dest/boundary-$site-$arm" --candidate $trial $trialPin
if ($LASTEXITCODE) { throw 'diagnostic boundary' }
```

```powershell
$site = '249.0-113.0'
# 仅对 249 已经跑完但配对未过的减参诊断执行。
$arm = 'vcmax25_minus'
$trial = "response-$site-$arm"
$capPin = (Get-Content "$dest/$trial/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.response_capacity" @cfg --sites $site --case $arm --output "$dest/capacity-$site-$arm" --candidate $trial $capPin
if ($LASTEXITCODE) { throw 'diagnostic capacity' }
```

### 旧版对照

仅六个旧暖区通过站有匹配计时。以下以 D6 的 141 为例，依赖前文该站的常规输出。D5 使用空的 `ORCHIDEE_HYBRID_CAMPAIGN`。本批六站的旧版回放及输出范围均通过一致性检查。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
$site = '141.0-075.0'
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.phase_controls" @cfg --case $site --output "$dest/timing-$site"
if ($LASTEXITCODE) { throw 'timing' }
$name = "station-$site"
$pin = (Get-Content "$dest/$name/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.legacy_labels" @cfg --case $site --output "$dest/compat-$site" --candidate $name $pin
if ($LASTEXITCODE) { throw 'compatibility' }
```

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
# 按已登记的 101.0-117.0 目标差异做原生 1970 年窗口。
# 先按上方站点和旧标签核对两个步骤得到同一站的 compat-101.0-117.0。
$site = '101.0-117.0'
$base = "compat-$site"
$pin = (Get-Content "$dest/$base/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$pkg.native_profiles" @cfg --sites $site --case 1970 --output "$dest/profiles-$site-1970" --candidate $base $pin
if ($LASTEXITCODE) { throw 'native profiles' }
```

### 只读核查

`heat_audit` 还依赖上轮 `20261226-freeze-labels` 的正式轨迹及半小时事件。完整 JAX 原生检查点只允许来自可信且已核实的本机年包和独立试验。不要把外部 pickle 放入年包。若只需数值复核，使用以下只读脚本，无需重新运行物理、训练或加载 pickle。它校验逐日记录、碳账、年度增长、采集及分段链接与过程事件，状态门限读取配对报告。

```powershell
conda run -n ORCJAX python -B research/compact_physics/checks/readback_unified_20261226.py E:/ORCHIDEE-MAN-JAX
```

## 读取与旧版复现

在上述冷启动命令生成的目录可用 `complete.json` 核对报告散列。读取本批时，使用 Git 表中固定的散列。`UNIFIED_RUNS.tsv` 的 `station` 和 `fallback` 分别对应七个通过原参正向配对的站和七个整站回退的站。`default` 为其中三个站的常规命令复算。`failed` 保留初次真实拒绝回执。只读取单站，D5 或 D6 数据来源应在第一次导入前按站名解析。示例以 249 的前 35 年为限，读取研究样本不需先加载后续标签。执行前同样设置上文的共享数据根目录和 JAX 环境。

```python
import csv
import os
from pathlib import Path

from research.compact_physics import scope

root = Path("E:/ORCHIDEE-MAN-JAX")
site = "249.0-113.0"
os.environ["ORCHIDEE_HYBRID_CAMPAIGN"] = scope.campaign(site)
from research.compact_physics import unified

table = Path("research/compact_physics/UNIFIED_RUNS.tsv")
rows = csv.DictReader(table.read_text(encoding="utf8").splitlines(), delimiter="\t")
entry, = [r for r in rows if r["site"] == site and r["stage"] in {"station", "fallback"}]
folder = root / "outputs/research/compact-physics/20261226-unified" / entry["name"]
# 只需日量时使用 unified.selected(folder, sha256)，它返回整段 50 年。
if entry["stage"] == "station":
    example = unified.example(root, folder, entry["sha256"], last=1995)
    assert example.obs.shape == (12775, 6)
```

旧暖区历史实现和归档读取器固定在起点 `43195c43` 的 `research/monthly_coarse_graining` 树 `ccbc734ca4a3db133e661319df600a8e60f1081a`。D5/D6 的实际生产者提交逐站见 [MULTISOIL_RUNS.tsv](../monthly_coarse_graining/MULTISOIL_RUNS.tsv) 和 [EXPAND_RUNS.tsv](../monthly_coarse_graining/EXPAND_RUNS.tsv)。用本页 `phase_controls` 复算 1962 共同入口。用旧版 [README 的本机复算段](README.md#本机复算) 中 `replay` 命令读取原输出。严格复现实验时用 [UNIFIED_RUNS.tsv](UNIFIED_RUNS.tsv) 中具体提交和同一平台，按回执重建命令，输出另选空目录。不要在主树或本轮活动工作树切换到旧提交。
