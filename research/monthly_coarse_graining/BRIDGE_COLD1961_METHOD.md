# 1961 年起跑的实现和复核

[阶段结果](BRIDGE_COLD1961.md) · [原模型交付状态](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/blob/cf4a431ee504a32ff02af1ef77e3ffcfe0cd3832/docs/RESEARCH_WORKFLOW.md) · [旧权重的规模对照](BRIDGE_SCALE_RESULTS.md)

这次试跑限于 `021.0-111.0`、`189.0-093.0`、`313.0-079.0` 三个训练站。目标是检查能否从 1961 年第一步运行，以及采用旧权重时提前起跑会带来多大差异。没有重训、调参、开独立检验或增加服务器作业。三站的参数均取各自论文原配置。范围沿用暖区、无雪、单一 PFT14、第四土块、USDA 2 号质地、无水文潮汐和无动态植被的研究分支。红树林盐度和通气控制仍参与计算。不能据此推出其他土壤、冻融或全站适用性。

## 五条轨迹各自从哪里来

|表中名称|起点和演进|用途|
|---|---|---|
|`native`|当前完整 JAX 物理驱动从 1961 年空碳库开始，按论文方式逐年接续自己的完整年末状态|独立核查紧凑计算|
|`physical`|紧凑物理列从同一时钟零、空碳库和静态地图开始，每半小时计算水热和交换|1961 年起跑的混合误差参照|
|`hybrid`|网络第一天清晨即接管快过程，叶片交换和日碳循环显式计算。跨年携带自己的碳库和隐藏状态|50 年独立混合模拟|
|`old_physical`|从旧 C108 的 1962 年末物理状态出发，用同一物理树的紧凑列运行 1963–2010 年|旧方案的物理参照|
|`old_hybrid`|从同一 C108 状态初始化隐藏层，原有 B15 严格入口的 48 年存档|量化换起点的影响|

旧 C108 只提供旧方案的 1962 年末状态。C108 为 Linux 运行的 `6a006d79`。当前模型和旧方案 1963 年以后的物理树均为 `6219279e75803ed1d36847771e56e18689a55001`，与交付提交 `055207b5` 的 `jax_orchidee` 子树相同。研究代码以 `487424bd3b1464a11d16288b66a4a93cf88015ab` 为底，在研究工作树中新增。各运行收据记录了 Git 基底和实际参与执行的源码摘要。没有更改物理端。

两个混合起点都用 B15 小网络，训练站 58 个，其中 20 个有长期记录。使用同一份归一化和第 1,450 步权重，种子 43，日内宽度 24，跨日记忆宽度 48，共 34,512 个可训练数。选它是为了能和三个站已有的严格 48 年轨迹一一配对。三个站在该模型的训练窗均为 1963–1986 年。这里不排名不同权重。

|站点|VCMAX25|MAINT_RESP_SLOPE_C|ALLOC_MIN|RESIDENCE_TIME|ARJV|
|---|---:|---:|---:|---:|---:|
|021|66.1801803|0.0012653|0.350546|14.188788|2.38602640619|
|189|69.8766075|0.2|0.3756445|88.9673068|2.30609408968|
|313|53.9040982|0.0162911|0.2421842|99.681329|2.73014651649|

正文中的原参数是这五项及其余有效配置均沿用论文设置，四个显式参数乘数全为 1。配置匹配从 `reference/OUT` 原站点的 `run.def` 和 `z1/used_run.def` 出发，按交付的作业覆盖规则恢复首年设置。复核三站的 3,266 个键，仅 `VEGETATION_FILE` 旧平台路径不同，`IMPOSE_VEG=y` 时绕过该文件。完整入口还在首两年起跑前后读取有效光合和 STOMATE 参数。参数含义见[参数回代的源码定位](NATIVE_RETURN.md)。

## 核实第一步

论文作业见 `fortran_run_scripts/paper_250919/Job0_bio` 第 61–77、88–112、238–240、277–290、301–335 行。初年三个输入重启项均为 `NONE`，`TIME_SKIP=0`。循环始于 1961，共 50 次，第二次才把三项改为上一年输出。归档中最后一年的配置文件不能直接用作首年运行配置。

下表的 Fortran 路径均相对于 `fortran_source/ORCHIDEE`。首日完整参考由 [bridge_cold_native.py](bridge_cold_native.py) 调用交付版 `paper_1961_driver_cold_start_day_scaffold` 得到。研究入口在 [bridge_cold_column.py](bridge_cold_column.py) 中只调用启动所需的初始化和静态计算。两条轨迹彼此独立。

|过程|Fortran 程序和行号|此次实施和记录|
|---|---|---|
|时钟、气象、风高| `src_driver/dim2_driver.f90` 主程序 363–384、511–529、796、802–853、1011–1020、1108–1125、1144–1180。`src_driver/readdim2.f90` 的 `forcing_read_interpol` 1422–1446、1523–1556、1592–1650|365 日历，原六小时序列在 DIM2 中分成 12 步，降水分配 6 步。首步的一般线性插值使用当年首日第 4、1 条记录，权重 11/12 和 1/12。短波和降水保留原分配。风在初始化和第一次主计算时分别使用 0.1 和缺省标记 999999 作原风高换算，只有第一步特殊。|
|水分和根系| `src_sechiba/hydrol.f90` 的 `hydrol_init` 2802–2832、2843–2879，`hydrol_var_init` 4097–4143，`hydrol_soil` 6584–6629、6641–6673|11 个水分节点初值均 0.3，根系吸水系数和截留水为零。初日 `altmax=0` 取原几何根权，不强制重归一，和比 1 大约 2.79×10⁻¹⁰，符合原 10⁻⁸ 检查。从次年起按未冻结年初路径重建几何根权。网络更新后仍须通过 10⁻¹⁰ 和支撑集检查。|
|地表和土热| `src_sechiba/enerbil.f90` 的 `enerbil_initialize` 241–267，`src_sechiba/thermosoil.f90` 的 `thermosoil_initialize` 533–566|地表温度 280 K，地表比湿取首个空气比湿。读取参考土温、静态土壤有机碳和土壤反照率，按初始含水和原土热系数计算初始剖面。|
|植被和季节记忆| `src_sechiba/slowproc.f90` 的 `slowproc_init` 1894–1926、2149–2172，`slowproc_veget` 2889–2897。`src_stomate/stomate_io.f90` 的 `readstart` 843–858、919–940、971–975|固定面积的植被状态先计算覆盖度，随后将缺测 LAI 置零，首次主计算前实测覆盖度 1、LAI 0。叶龄、个体数、12 个活碳库均为零。季节气温从首个插值气温初始化。|
|第一次建群| `src_stomate/stomate_data.f90` 的 `data` 269–291、334–348、391–392，`stomate_prescribe.f90` 的 `prescribe` 210–245、257–346，`stomate_lpj.f90` 的 `StomateLpj` 944–960、1070–1123、1260–1268、1297–1318|非 DGVM 常绿树，调用原规定植被的幼树碳库计算。预先算出的数值单独保存，首日 48 步结束才入账，首日 GPP、NPP、维持和生长呼吸都是 0。首日已发生死亡、周转和年龄更新。|
|植被碳账| `src_stomate/stomate_npp.f90` 的 `npp_calc` 332–387、447–530、542–588、644–652，`lpj_gap.f90` 的 `gap` 220–284，`stomate_turnover.f90` 的 `turn` 577–655、841–921|首日一次性输入 `CO2_TO_BM` 为 366.4086546092327 g C/m²，三站相同。死亡和周转后首日末分别为 366.168、366.228、366.229 g C/m²。每日检验活体碳和 NPP 两个等式。|

JAX 对应实现位于 `jax_orchidee/driver/orchestration.py` 823–840、926–935、5137–6225、13228–13440、13611–13765、13845–14191，`driver/sechiba_boundary.py` 106–132、173–179，`driver/bundle.py` 105–139，`coupled.py` 2673–2775、3013–3041 和 `stomate/carbon_kernels.py` 2991–3189。准备上下文时仍会打开归档的三个 `*_start.nc` 结构模板。已检查 `missing_static_fields` 为空，没有通过这些文件补齐缺失静态场。起跑列来自显式无重启初始化函数，没有把历史水热、碳库或第一个物理时间步的输出装进 1961 年数值初态。

[输入导出](bridge_cold_input.py) 保存未推进的 136 个数值字段与 730 天气象。源钟起始游标为 0，`date0=715765`，首步为 1，每步 1,800 秒。首两年末为 17,520 和 35,040，CO₂ 为 317.27、318.05 ppm。三个站首步气温分别为 294.61995、296.95476、300.55447 K。1963–2010 年只追加冻结的 48 年气象。逐项核对文件摘要、站点、时间轴、年度 CO₂、盐度和潮位，复算每年首日 14 个强迫量的摘要。完整驱动逐年另读气象源文件并核摘要。

[首日转换](bridge_cold_model.py)分别推进物理和混合版本。网络使用原观测高度的风，按 48 个半小时形成日内编码，更新 48 维跨日记忆并解码日内水热相关量和下一日根权。显式叶层模块首日确认没有光合开启。之后使用已有 [rooted_model.scan](rooted_model.py) 或 [compact_model.integrate](compact_model.py)，详见[混合结构](HYBRID_ARCHITECTURE.md)、[碳循环](COMPACT_CARBON.md)、[半小时核对](COMPACT_TRACE.md)。1961 年首日单独运行，再跑 364 日，此后 49 个完整年。每年开始按物理规则更新通气、根权和季节标记，跨年传递的隐藏状态一直来自上一步。预测程序没有任何教师日值或年末状态回灌。

## 怎样验证连续性

1. [运行器](bridge_cold_run.py)对源钟、年首标志、实际参数和权重做强检查。50 年为 18,250 个自然日，末钟 876,000。短段和长段各从零开始。两个长度前 730 日内，物理列 33 个日字段、混合模型 27 个日字段及各自留存的首日和首两年末状态全部逐元素相等。起跑入口的首步物理或首日网络输出也相等。比较使用同精度数值，未对隐藏状态做四舍五入。
2. 完整物理各年首日沿用交付驱动。余下 364 天用 [hybrid_run.later](hybrid_run.py) 的 13 个 28 日完整物理块，学习权重为空。1961 和 1962 在一个进程内串接。[续跑入口](bridge_cold_continuation.py)从刚得到的完整年末文件接续，每个自然年一个新进程，限制编译内存累积。按站点、参数、前一收据摘要、重启文件摘要、状态摘要、完整步号和源钟逐年核对，不能用旧 C108 替代。当前选定的运行包不接受外部指定的成林状态。
3. [事后审计](bridge_cold_audit.py)才读入旧 C108 的可信本地重启包。先核对当时的年末碳库等字段，再核查其导出的旧数值入口。后者已经年初重建几何根权、打开季节首调标记，不把这些初始化动作误判为上一年末的状态差。新旧地图静态量只有 189 和 313 的背景反照率、313 的参考土壤有机碳有末位差，最大绝差分别为 2.78×10⁻¹⁷ 和 1.82×10⁻¹²。新旧物理长序列仍分别使用本身的有效输入。
4. [零改动回放](bridge_cold_replay.py)单独用旧年末状态初始化网络，以本次站点打包方式及 365 日分段，复算旧 48 年严格入口。三站的 27 个逐日字段各 560,640 个数全部一致。这个对照排除了分段和打包对旧混合预报的影响。它不参与 50 年运行，也不证明每个未存储的内部状态都一致。
5. [计分](bridge_cold_results.py)取各年最后一天的 AGB、BGB，全年求和的 GPP、NPP。年末库存用吨干物质/公顷，通量年累计用 g C/m²。平均绝对误差先在每年取绝对值再平均，偏差保留正负，站间等权。所有差均为候选减参照。起点变化比较两个混合轨迹，误差比较各混合轨迹与自身同起点的紧凑物理轨迹。另表对照当前完整物理。共同窗从 1963 年起。1987–2010 对应旧方案的后 24 年，1986–2010 只作迁移诊断。
6. 活体碳变化等于建群输入加 NPP 再减死亡和周转。另核对 GPP 减维持、生长呼吸等于 NPP。两项日残差绝对值均须小于 10⁻⁸ g C/m²。紧凑物理还保留土壤、冠层、蒸发 10⁻⁸ 和能量 10⁻⁷ 检查，单位沿用[紧凑审计](COMPACT_AUDIT.md)。混合模型没有闭合完整的水、能量、土壤碳或整个生态系统碳账。AGB 与 BGB 不含果实和储备，两者之和不能直接充当全部活体碳。共同期两条轨迹的活体碳差分账使用全部 12 个器官库。

完整物理与紧凑物理的日账逐日比 GPP、NPP、AGB、BGB、维持呼吸、生长呼吸、活体碳、建群输入、死亡和周转。逐数绝差不超过 10⁻⁸，GPP 零值日期须完全相同。任何一项超出即保留失败标记。状态字段的量纲跨度更大，按 [COMPACT_TRACE](COMPACT_TRACE.md) 对浮点数使用 `1e-8 + 1e-10 × abs(reference)` 诊断，离散量完全相等。两套尺度独立。网络误差按物理量报告，不拿物理实现的数值等价门限作为网络精度目标。

### 三项容易混淆的检查

- 021 的首次输入准备 `input01` 把原始风速与换高后的风速直接比较，首个 u 分量为 −0.03876 和 −0.025214 m/s，检查失败。当次脚本和失败收据留在原目录。修正核对方式，在 `input02` 分别匹配原始风速、初始化换高和首次主计算换高。其余两站为 `input01`。没有替换风速或从物理预报导出风速。021 完整驱动开始后仅有两处导入间空行排版变化，`native01/source_at_start.py` 保存了原版并按摘要和内容复核。
- 完整驱动在 `src_sechiba/hydrol.f90` 的 `hydrol_split_soil` 8678–8721 按土块分配蒸发，`hydrol_diag_soil` 9014、9054–9067 再乘当步裸土比例后写入网格诊断。JAX 见 `jax_orchidee/sechiba/hydrol.py` 8121–8134、10151–10332。紧凑列存的是乘面积前的实际土块量。直接比较两个字段，前三站两年末共 6 次里 5 次超限，最大原始绝差 0.04072 mm/步。额外记录本机紧凑列**日末更新 LAI 前**的裸土比例，检查加记录前后逐日量和末态完全相同，再投影到同面积口径，最大绝差 2.77×10⁻¹⁵ mm/步以内。只换算诊断，没有更改传入下一步的量，也不能据此推定两种表示在其他分支完全等价。
- 189 站 1969 年的完整物理年报按 [row_for](delivery_capture.py) 对上一年末各器官碳库用 NumPy 求和，得到 853.4809431932985 g C/m²。JAX 逐日账的上年末总量为 853.4809431932983。若用后者逐位复现年报，最大日残差从 4.36×10⁻¹³ 变成 3.68×10⁻¹³，触发读回误报。现在逐年从原始年末包重算前者，要求与年报的起始值和闭合结果完全相等。另用连续日账核验每年和整条序列。两种总量的交接差不得超过 10⁻¹⁰，日闭合仍须小于 10⁻⁸ g C/m²。更改只涉及事后核验，未改模拟、重启状态或数值门限。

## 从 Git 归档复核主要数字

在研究工作树根目录运行以下只读命令。无需原始模拟文件。先核实七份数据表的摘要，再按共同年份复算地上、地下生物量及 GPP、NPP 的平均绝差，最后输出提前起跑对各站 2010 年末两种生物量的影响。

```powershell
@'
import csv, hashlib, json, statistics
from pathlib import Path
d = Path("research/monthly_coarse_graining")
proof = json.loads((d / "BRIDGE_COLD_MANIFEST.json").read_bytes())
for fn, r in proof["artifacts"].items():
    assert hashlib.sha256((d / fn).read_bytes()).hexdigest() == r["git_sha256"]
with (d / "BRIDGE_COLD_ANNUAL.tsv").open(encoding="utf8") as stream:
    data = list(csv.DictReader(stream, delimiter="\t"))
assert len(data) == 150
for first in (1963, 1987):
    rows = [r for r in data if int(r["year"]) >= first]
    assert len(rows) == 3 * (2011 - first)
    for prefix in ("old_", ""):
        scores = []
        for field in ("AGB", "BGB", "GPP", "NPP"):
            err = [float(r[prefix+"hybrid_"+field]) - float(r[prefix+"physical_"+field]) for r in rows]
            scores.append(round(statistics.mean(map(abs, err)), 2))
        print(first, "old" if prefix else "new", *scores)
for r in data:
    if r["year"] == "2010":
        print(r["site"], *(round(float(r["hybrid_"+k]) - float(r["old_hybrid_"+k]), 2) for k in ("AGB","BGB")))
'@ | conda run --no-capture-output -n ORCJAX python -B -
```

## 从本地原始数据复算

使用研究工作树、本地已有 ORCJAX 环境、Windows AMD64、Python 3.11.15、JAX 与 jaxlib 0.10.1、NumPy 2.4.6、CPU 双精度。模型进程各绑一个逻辑核，`PJRT_NPROC`、OpenBLAS、OMP、MKL 均为 1，未设额外 XLA_FLAGS。首次编译 021 的 1963 年块时有 XLA 代数化简循环提示，编译自然结束。各次执行命令和 CPU 编号见对应 `run.json` 或分年 `receipt.json`。下列命令复用相同参数，输出路径选未使用的新目录。只读检查运行包摘要后才可打开本机自有 pickle 文件，不应加载不可信来源。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$m = 'research.monthly_coarse_graining'
$c = "$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/cold1961"
$cache = "$PWD/tmp/bridge_traces/cache"
$env:ORCHIDEE_REPO_ROOT = $root
$env:PJRT_NPROC = '1'
$env:JAX_ENABLE_X64 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$common = @('--root', $root, '--cache', $cache, '--cpu', '6')
$site = '021.0-111.0'
$case = "$c/021/input02"
# 仅用已核对的数值入口，独立复算一个 50 年混合预测。
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_cold_run" @common --site $site --case $case --kind hybrid --years 50 --output "$c/reproduction/021/hybrid50"
# 从原始结果归档重新核对并计分，不重跑模型。
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_cold_results" @common --through 2010 --output "$c/reproduction/check"
```

首站的输入准备、原生物理和紧凑物理分别使用同一环境的以下入口。189 和 313 更换站点、目录即可。批量年际核验用同一站点的 `--origin` 和 `--output`，每年确认上一年成功且至少有 9 GiB 可用虚拟和物理内存。本次三站的完整物理后续年分别使用 CPU 2、6、10。各年度的活动进程时间之和不含进程间间隔，也不等于三站并行经过的时间。

```powershell
$o = "$c/reproduction/021"
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_cold_native" @common --site $site --output "$o/native"
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_cold_input" @common --site $site --output "$o/input"
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_cold_run" @common --site $site --case "$o/input" --kind physical --years 2 --output "$o/physical2"
# 长段同一命令改为 --years 50，另选新目录。完整物理的逐年进程如下。
foreach ($year in 1963..2010) {
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    if ($os.FreeVirtualMemory -lt 9437184 -or $os.FreePhysicalMemory -lt 9437184) { break }
    conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_cold_continuation" @common --site $site --origin "$o/native" --output "$o/native_tail" --year $year
    if ($LASTEXITCODE) { throw "Native year $year" }
}
```

研究入口限定这三个站和两种长度。批次审计读取已登记目录，不会自动扫描并换用其他尝试。站点目录内的 `physical2_01`、`physical50_01`、`hybrid2_01`、`hybrid50_01` 各含日记录、快照和摘要。完整驱动前两年在 `native01`，后续在 `native_tail01/<年>`。阶段核验 `checks01` 和 `checks02` 分别截至完整物理的 1965 和 1967 年。对应的旧版计分和核验程序另存于 `source_versions/<源码摘要>`，按内容逐份核实。

修正年报读回后，按原命令 `conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_cold_replay" --root $root --cache $cache --cpu 12 --output "$c/reproduction/replay"` 复核两项零改动对照，原始目录为 `replay01` 和 `replay02`。两次的三站记录逐项完全相同，分别用 88.125 和 41.453125 核秒。最终计分仅引用源码摘要匹配的 `replay02`。两次均属审计开销，不计入单次正推速度。最终核验和图表位置见[结果页](BRIDGE_COLD1961.md)。

[图表程序](bridge_cold_figure.py)读取计分结果并按每站 48 个成对年末重新求两种误差，检查数据齐全且与汇总一致。图为三站、单一权重的描述性配对，无平滑、筛年、补值或不确定性推断。可用 `--input <核验目录> --output <新图目录> --audit`，把本机 nature-figure 的 `scripts` 目录加入 Python 搜索路径以检查排版。辅助程序仅处理图形和测试。正文单位与字段见[阶段结果](BRIDGE_COLD1961.md)。
