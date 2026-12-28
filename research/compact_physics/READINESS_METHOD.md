# 原参教师候选的复核方法

本次核验固定既有样本身份，试制记录不注册为教师。候选全程使用统一的 [phase_scan](phase_scan.py)。分别评价完整物理对照、标签传递和独立预测用途。生产、发布、训练、梯度或同化均不在本次授权内。

## 版本和数据

| 内容 | 固定对象 |
| --- | --- |
| 原参候选 | `587ed91e1e3888084a01248ade731e8d891fc49c`，从同一原始建群独立运行两遍，各开关状态一遍 |
| 物理与调用代码 | `jax_orchidee` 树 `6219279e75803ed1d36847771e56e18689a55001`，`research/monthly_coarse_graining` 树 `ccbc734ca4a3db133e661319df600a8e60f1081a`，`research/compact_physics` 树 `732eb8f3ecd45a1ee7ff0aa4a059aec1a1e4bb4f` |
| 对照实验与少量试制 | `60cfef77a89e923fbc02dd1c02ecae12696fce12` 已存站点试验，`33a9b413f77766f62da5a42e0672b0d14d829946` 两个土类核验。两者使用同一物理和标签函数。比较各自回执中的实现散列，未以提交时间推定一致 |
| D9 | `6cba639ed5f575657b87b940271deca1e2ea05be` 的 `ATLAS_MANIFEST.json`、固定划分与末次更新账。用第七轮 4,435 行成员表校验 363 个训练身份、输入和批次指纹。只核实训练身份及相关运行。没有读取权重或封存目标 |
| D10 读取约定 | 按 `106648b2c3902f9c4b537212fbdd19075bd79c6a` 的 `FORGE_TEACHER.md` 约定，调用 `forge_pool.py` 的前两年读写函数，核对其依赖和两种训练张量。未向旧版注册表提交新样本 |
| 环境 | Windows AMD64、ORCJAX 的 Python 3.11.15、JAX 和 jaxlib 0.10.1、NumPy 2.4.6、xarray 2026.4.0、netCDF4 1.7.4、PyYAML 6.0.3，JIT、CPU、双精度、原始 XLA 配置。跨平台旧全模型归档见各自环境，只当日量参照 |

[registry.py](readiness/registry.py) 对照 Git 对象、制数账、样本表、回执、配置散列和本机运行环境。原参读取用 [inventory.py](readiness/inventory.py)，以本站 `run.def` 和 `z1/used_run.def` 的实际回读为准。输入为 PFT14 的 VCMAX25（μmol CO₂ m⁻² s⁻¹）、MAINT_RESP_SLOPE_C（K⁻¹）、ALLOC_MIN（无量纲）和 RESIDENCE_TIME（年）。四项倍率均为 1。ARJV 从本站另取。参数或配置不同时不借用他站、旧版本或相邻站的通过结论。

全程无闰年历，每年 365 天。源时钟从建群前 0 到 876000，步长 1800 秒。1961 年第一天按冷启动入口一次处理缺失重启条件的风速高度，首个日末计入建群碳。核验示例中每年度的 6 小时强迫来源、DIM2 插值半小时值、CO₂、潮位和盐度均随本站绑定。日界为每 48 步的出口。1995 年末时钟 613200。不得由上一年末动态根权直接替代新年首步根权，或将新年当成新建群。

物理依据和禁用条件见 [ATLAS_METHOD](ATLAS_METHOD.md) 的逐过程 Fortran 出处及 [FREEZE](FREEZE.md)。冻结开关不变，保留过渡带、有效液水、动态根权及水热跨步反馈。降雪、插值气温 ≤273.15 K、雪层、洪水状态、任一监测土温 ≤273.15 K 或年末 ≤274.15 K 或留冰均不能放行。无雪地表温度过零单列。潮位、盐度对淹水和光合的控制不等于已经核实主动潮汐输水、地下水位或泥炭分支。新过程、掩码、初始库和驱动超域时回退或停用。

### 核验范围和版本约束

固定输出根为项目下的 `outputs/research/compact-physics/20261228-teacher-readiness`。每个实验的完整提交、命令、执行器、环境、来源和输出散列见[顶层运行表](READINESS_RUNS.tsv)与相应回执。D9 的协议和划分 SHA-256 分别为 `17bee0108068922a633d9348016f9b93cdccac4f3a9474a59f73e85c52229761`、`ae7700a79342ed311a32c71c27fafbcc5fd15dbc2e5b863c5ddac68636160aed`。固定末轮清单 `ATLAS_MANIFEST.json` 的 SHA-256 为 `8889deddfa87de5e1d39d07ca109f5cf48811acc072c6e1a8dab0bb2274f8287`。只处理原 73 块的 451 个训练身份。其余 10 块 68 个开发身份不参与本次取数和统计，24 块 150 个独立检查身份继续封存。没有根据开发表现增删任何训练站。早期 `37ee1cc1bf07ee5c2ed04c6855cdd6c237641406` 的 31 份故障凭据另核与末版记录同源。

- `inventory-02/inputs.tsv` 按完整站号给出四项原始实数值、ARJV、原参数文件和各自配置散列。配置 `configs/orchidee_man_250919.yaml` 的 SHA-256 为 `3e3ec5c4518ebf4d470c60eda3e9bd6ddfd22e5c6dee473694f2409f17e619af`。全部站固定 14 号 PFT 占地 1，其余为 0，初始重启均为 NONE，`TIME_SKIP=0`。448 个站的原回执与现路径不同。只复原 `IMPOSE_VEG=y` 时未用的 `VEGETATION_FILE` 旧绝对路径，即可逐一还原配置散列。没有 D9 站级输入记录的 221.0-087.0、249.0-113.0、281.0-089.0 使用各站的独立固定输入。
- `inventory-01` 失败源于把 D2 未筛的空土类当整数。13 个历史空字段只能在明确标为未筛、坐标、身份、D9 训练名册和已签名原参计划都匹配时使用 D9 土类。未推断默认值。172 个原名册 `default_soil=1` 的标志保持独立。D9 的两个后补评估也核对原索引、配对、输入和最终判定。
- 实际配置回读为 `HYDROL_CWRR=TRUE`、`TIDES=FALSE`、`READ_TIDE=TRUE`、`READ_SALINITY=TRUE`、`PEAT_HYDRO=TRUE`、`RIVER_ROUTING=TRUE`、`FIRE_DISABLE=y`、`LAND_COVER_CHANGE=n`。泥炭和河道路由开关不能取代实际分支核实。1961 年已审查的占地系数轨迹为非泥炭，见 [ATLAS_METHOD](ATLAS_METHOD.md) 的 `traces/hydrol_1961_v9` 来源。本候选是固定单柱、活体碳预算，不能据此放行主动路由、潮汐输水、洪水、泥炭、地下水位、完整土壤碳和 DOC 反馈或新物理过程。
- `OK_FREEZE`、`OK_FREEZE_CWRR`、`OK_FREEZE_THERMIX`、`OK_THERMODYNAMICAL_FREEZING`、`OK_EXPLICITSNOW`、`OK_LEAK`、`dyn_nroot_larix`、`use_refSOC`、`USE_SOILC_TEMPDIFF` 为真。`OK_PC`、`NEW_WATSTRESS`、`use_refSOC_hydrol`、`CHECK_CWRR` 为假。相变宽度 `FR_DT=2 K`，`FROZ_FRAC_CORR=1`，`SMTOT_CORR=2`，`MAX_FROZ_HYDRO=1`。土柱 2 m、11 个水文节点、32 个热层，复入渗斜率 0。全部回读见 `inventory-02/run.json` 的 `settings`、`deck_values`。打开源显式雪开关不意味着 Compact 已支持有雪站。

### 通过站原参数

| 完整站号 | VCMAX25 | MAINT_RESP_SLOPE_C | ALLOC_MIN | RESIDENCE_TIME | ARJV |
|---|---:|---:|---:|---:|---:|
| 021.0-111.0 | 66.1801803 | 0.0012653 | 0.350546 | 14.188788 | 2.38602640619 |
| 101.0-091.0 | 35.304944 | 0.1001279 | 0.3873715 | 11.8595328 | 3.70746448429 |
| 141.0-075.0 | 65.811563 | 0.0069761 | 0.3901937 | 6.0595813 | 2.39448981974 |
| 221.0-089.0 | 39.2289041 | 0.021875 | 0.3501162 | 34.9581804 | 3.42414080049 |
| 249.0-113.0 | 55.9375 | 0.03125 | 0.1096285 | 66.3541667 | 2.66270949721 |
| 283.0-089.0 | 20.7713144 | 0.040625 | 0.1959351 | 89.2164611 | 5.68933182678 |
| 285.0-089.0 | 20.0997957 | 0.021875 | 0.353125 | 70.4714277 | 5.85017494668 |

## 读写和判定

1. [reference.py](readiness/reference.py) 核实已有整站完整 JAX 的源文件、物理树、参数、时钟、逐年强迫身份、首日和年末重启文件、相邻年签名、十列日量和有符号碳账。读取真实日量，重启对象只核归档字节和链，不反序列化。不使用只有前缀的归档。非本机旧年链不能代替同平台配对。完整 JAX 与论文 Fortran 的一致性、观测有效性须另评。
2. [panel.py](readiness/panel.py) 重读选中的整条日量，核对失败站的标签请求确实受阻。对已完成长期配对的站点，重验开关一致性、逐日和零日、两类年界与 101 组水相检查、原 D7 用途指标以及冻结 D9 读取证明。指标继续用原门限。日十列绝对误差 ≤1e−8 且 GPP 零日完全一致，状态误差 ≤1e−8 + 1e−10 × |参照|。土壤、冠层、蒸发的水量绝对残差各 <1e−8，能量 <1e−7，活体碳和 NPP 各 <1e−8。收支超限即停，不靠放宽门限、裁剪温度或抹掉负值过关。
3. [residual.py](readiness/residual.py) 仅在 3 个 USDA 1 站复用暖前缀的上一个完整年末。未进入过渡带才可将总水作为入口液水。旧检查器重现首个失效日后，对统一版比较同一上年末、同一晨态和原驱动。先核逐值零改动，再解释日内时钟。年度调用失败后的后缀、无效日及观察数据不得作为重启文件。水量计算对应 `hydrol.f90::hydrol_soil` 5964–5986、6302–6314、6333–6345，`hydrol_split_soil` 8738–8774。源配置的可选 CHECK_CWRR 为假，现行 Compact 的独立检查一直开启，见 [transition.solve](transition.py) 与 [phase_scan.advance](phase_scan.py)。
4. [windows.py](readiness/windows.py) 从同一试验的十个五年包抽核日初、半小时出入、日末和 50 个年末状态。1994 年末恢复后一次连续跑完 1995–1996 两年，与分年文件的全部 54 项和最终完整状态逐位对照。另从 1995 年末实测重启检查初根权、先前分层供水、液水、冰和淹水控制，独立复核最初 730 天完整 JAX 实测 15 组目标。原半小时热通量、热容诊断另列，不以监督列通过替代。缓存读写只在任务 TEMP 中完成。
5. [decision.py](readiness/decision.py) 对 451 站按当前可取得的产物互斥分类，并保留统一版是否核实、原始失败、回退能力和缺项。未覆盖不代表失败。未读回的完整 JAX 连续视图不能由日量推算或借用另一条轨迹补齐。
6. [readcheck.py](readiness/readcheck.py) 在候选只读接口中重建 35 年和 50 年张量，另用真实 D10 编码器对 2 年前缀作临时文件往返。独立测试所有拒绝，抽读原整站日量。D9 的 `atlas_data.data`、`atlas_data.batch`、`joint_common.fingerprint` 按两个固定提交的相同 SHA-256 校验。D10 的前缀和条件张量只使用已核对的固定实现，没有导入制数驱动或训练器。
7. [raw.py](readiness/raw.py) 固定 Hybrid `551f0791d03ab5fc7e4a824faa2778e5d29fdf89` 的 `forge_schema.py`，SHA-256 为 `254d41e6cc6e77c767163a7e9aecbdd257e7cf2b9442af1439029cb024008e87`。逐块调用其 `schema` 和 `validate_block`，核具名碳字段与每年度首末、五年交接。用原 `daily_fit.sample` 复原条件样本，核样本指纹。每个切片的网络初始向量保留原冷起语义，不能当作该窗自主热启动。与上一项相比，D10 相关输入和训练张量实现无变动。主线 `interface/forge-pilot.json` 的 4 个站年与此字段定义、列顺序一致。主线该检查以已观测首步作最初入口，未把第 1 步当作独立冷起重构证据。
8. [summary.py](readiness/summary.py) 合并最终路由和两组读取回执，不改变资格。[逐站表](READINESS_SITES.tsv) 仅把 `summary-01/sites.tsv` 的 `reader_daily_probe` 列移到末尾，避免最后两列空值造成制表符被误删。已按列名逐值核对 451 行、33 列。补充的 `raw-D5-01`、`raw-D6-01` 只在它覆盖的 7 个通过站核查，联合站集和各站原始数据及训练标识已再次比对。

### 土壤水量复核

[soil_terms.py](readiness/soil_terms.py) 从 `residual-02` 已核的旧版暖前缀重新取当年入口、当日晨态和原半小时驱动，不用失败后缀。观测 `transition.solve` 内唯一一次普通土柱求解。先和未观测的实际年度调用比对到失效日的 33 项日字段，再核当日全部 48 步水热残差和末状态。求解前后总水及根系取水剖面与前一轮逐值核对。仅解释从当日第 1 步到首个超限步的收支。日末出口仅用于零改动对照。

原式在 `fortran_source/ORCHIDEE/src_sechiba/hydrol.f90` 的 `hydrol_soil_coef` 8248–8280、`hydrol_soil_setup` 8507–8568、`hydrol_soil` 5959–5995、6004–6047 和 `hydrol_soil_smooth_under_mcr` 7623–7770。时间权重见 `src_parameters/constantes_soil_var.f90` 第 350 行。对应 [hydrol.py](../../jax_orchidee/sechiba/hydrol.py) 的矿质档位 6851–6898、隐式系数 6980–7084、右端 7126–7153、三对角求解 7184–7263、排水校正 7266–7308、普通求解 13411–13633。归档记录源文件散列。

- 令 `a,b` 为入渗后按档位确定、含根系因子的底层系数，`u` 为 11 层三对角求解后的底层液水。时间权重和自由排水系数均为 1，单步为 1/48 天。逐行相加消去内部通量，可得方程隐含的排水 `q=(a*u+b)/48`。独立复核各行和全柱 `Δ液水 + flux_top + sum(rootsink) + q`。这一步的液水变化只取入渗完成后至三对角求解完成的阶段。
- 实际显式排水初值是 `d0=k_bottom/48`。该导水率从入档水分计算，有正下限。再分配闭合差 `check_tr_ns ≈ d0-q`。源公式对正差只减去 `min(d0,check_tr_ns)`。若 `q<0`，校正后排水为零，尚余约 `−q`。核对后续超饱和、低含水处理、径流和最终排水，另以独立全柱差分和实际通量复核整个半小时。只比较首次超限的真实输入，不重写排水规则。
- 逐步数据在 `soil_terms-01/run.json` 的 `sites[站号].through_failure`。实际矩阵、右端、根系、校正和状态在 `event`。检查 `peak_row_error`、`equation_error`、`ledger_minus_implicit` 和 `smoothing` 可区分三对角解误差、底部边界和后处理。跨站复现仍需完整 JAX 和论文程序的同输入观测才能确认两者也出现这一边界。

## 建议保存的字段

- 身份清单应包含完整站号与空间块、划分版本、代码及树、环境、原参和 ARJV 回读、有效配置、初值、掩码、土类静态表、时间范围、引擎及各层散列。给每个引擎和参数组独立路径。站号不作网络特征。
- 冷初态须含 Site、Column、21 项 seed、初始根权和年度重置根权、11 层液水与冻结诊断。当前归档在年末保存完整状态，另存首步、建群日末及每年首日的部分出口量。训练块本身不含完整液水和冰剖面。保存真实年度重启、年首状态与链式清单。每个五年包须独立校验。若要使用任意年中窗口，应先验证从本年年初重放到指定日初，不以年度或切片指纹替代该检验。不同引擎不可共用重启。训练网络隐状态只能由过去同轨迹驱动预热。
- 一份原生驱动记录保留原值、单位、插值、年和绝对步号、太阳角时钟、CO₂ 及显式雪条件。两高度、风分量、比湿、气温、气压、雨、长短波、CO₂ 是无雪核的 11 项气象量。保留土类水热参数、站点盐度和潮高。土类原表绑定 ks、avan、nvan、mcr、mcs、mcf、mcw、quartz、dry_solid_capacity 九项。至少物理分开 1961–1995 与 1996–2010。读取早期目标时不打开后期目标块。本批按全期成功选站，不能作为独立时间外推。
- 训练视图共 15 组，见 [multisoil_cache.TARGETS](../monthly_coarse_graining/multisoil_cache.py)。第 1 组是每日六列 obs，顺序为 GPP、NPP、活体 AGB、活体 BGB、维持和生长呼吸，通量为 g C m⁻² d⁻¹，生物量为 Mg 干物质 ha⁻¹。另 5 组为日初 lai、veget、vcmax、temp_growth、inundation，生长温度为 °C。半小时的 7 组为 48 步入口 humrel、qsurf 和当天末步出口 next_humrel、next_qsurf、供 STOMATE 使用的 growth、11 层的 shumdiag、stempdiag。qsurf 为 kg/kg，stempdiag 为 K，growth 是 HYDROL 交给 STOMATE 的 vegstress，不等于 DIFFUCO 入口的 humrel。训练时用第 2–48 步入口和末步出口得到 48 步出口。余下 2 组为日末 11 层 moisture（总水，m³/m³）、roots（归一化根权）。
- 保留 54 项母本和审核账。蒸腾、气孔导度、光合激活、日内 GPP、截留蒸发、裸地蒸发、地表温度和日末 us 等都不应随精简视图丢弃。若以后需要蒸腾监督，另测实际分层取水 `rootsink`、潜在蒸腾 `transpot`、限制前后通量与有效土块面积。`transpir` 和 `transpot` 按格点、`rootsink` 按土块，每步 kg/m²，不重复乘 1800。参考 `enerbil.f90::enerbil_evapveg` 1790–1832 和 `hydrol.f90::hydrol_split_soil` 8738–8774。根权、日末 us 和潜在蒸发均不能替代这些量。现有 15 组不授予新增字段资格。

## 读取与复核

### 直接读取已核实产物

在注册的 Compact 工作树根目录，用新的 PowerShell 7 进程和 ORCJAX。示例只向独立临时目录写脚本和缓存，仅在内存中生成训练视图。D5 站应在导入研究模块前将 `ORCHIDEE_HYBRID_CAMPAIGN` 置为空字符串。表中 D6 站（包括试制站 283）用以下原路径设置。换底本须换进程。此处实际读回 283 的首 35 年数据和 287 的整站日量。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$scratch = Join-Path $env:TEMP ('compact-read-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $scratch | Out-Null
$env:TEMP = $env:TMP = $scratch
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_DATA_ROOT = "$root/data"
$env:ORCHIDEE_OUTPUT_ROOT = "$scratch/outputs"
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
$env:JAX_COMPILATION_CACHE_DIR = "$scratch/compile"
$env:PYTHONDONTWRITEBYTECODE = $env:PYTHONUTF8 = '1'
$env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:PJRT_NPROC = '1'
$env:JAX_ENABLE_X64 = '1'
$env:JAX_PLATFORMS = 'cpu'
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
@'
import os
import sys
from pathlib import Path
import psutil

sys.path.insert(0, str(Path.cwd()))
psutil.Process().cpu_affinity([20])
root = Path(os.environ["ORCHIDEE_REPO_ROOT"])
from research.compact_physics.atlas.native import budget
from research.compact_physics.readiness import view

budget()
key = ("decision-01", "ece5162d419517d5a5fb665846dc3016cea5b201916b7728a60d65addc1a4f78")
receipt, rows = view.routes(root, key)
assert len(rows) == 451
sample = view.sample(root, key, "283.0-089.0", last=1995)
assert sample.obs.shape == (12775, 6)
assert sample.sample.target.shumdiag.shape == (12775, 48, 11)
del sample
meta, days = view.reference_days(root, key, "287.0-087.0")
assert days.shape == (18250, 10) and not meta["continuous_labels"]
print(receipt["counts"]["all"]["actions"])
'@ | Set-Content -LiteralPath "$scratch/read.py" -Encoding utf8NoBOM
conda run --no-capture-output -n ORCJAX python -B -u "$scratch/read.py"
```

[view.sample](readiness/view.py) 只接受 1995、2010 截止年。前者只打开前七个五年目标块，后者按整条训练批次指纹复查。2 年视图由前者的前缀取得。这仍使用全期事后核定的站点身份，若做真正的时间留出，须在 1995 年及之前重新准入、求尺度与拟合。`reference_days` 只接受 `action=full_daily`。十列顺序是日 GPP、NPP、AGB、BGB、维持呼吸、生长呼吸、活碳、CO₂ 入生物量、进入凋落物、日周转。回退站的标签调用直接拒绝。D9 和 D10 的原注册表、正式读取路径未改。

### 表与实验之间如何追溯

- `summary-01/sites.tsv` 按完整站号连接 `decision-01/routing.tsv`、`inventory-02/inputs.tsv`、`reference-01/daily.tsv` 和 `panel-01/panel.tsv`。站号必须当字符串。分别给出紧凑表、所有证据签名、参数和历史运行、完整日参照、原始配对与用途结果。空项表示缺少对应证据，数值 0 另有实际含义。
- `last_update` 为原末轮身份。产物去向 `action` 分为 `compact_labels/pending/full_daily/full_labels/isolate`，依次为本次可读的统一版研究标签、待验、已核同站完整日量、全期完整标签、超域或暂隔离。原引擎进度看 `compact`，原配对结果看 `strict`。其中 `not_run` 是按既有范围直接回退，`screen_failed` 是有长期诊断失败但未作正式成对采集，`unchecked` 是缺本次严格对照。旧 D9 判断只看 `d9/prior_assessment/prior_remote`。勿按旧判断自动入选。
- `old_year/old_doy/old_step` 是旧首因的已核部分。负日的步是日结，未核的具体时点留空。`exit_clock` 是统一版以后实际退出时钟，`ice_on_exit` 只用于有对应证据的冷边界。`first_snow` 是原强迫首个正降雪步，`layer` 单列雪层观察。`annual_trace_step` 标示三站水量首个超限半小时。日界为 48 步。对正整数时钟 t，年为 1961 加上 (t−1) 整除 17520，年内日为 1 加上余数整除 48，日内步为 1 加上 (t−1) 对 48 的余数。
- `process_view/read_2_35_50` 表示经过核验的原参标签和读取能力。`native_2y_and_restart_1995_96` 另指前两年跨引擎和两年连续重启的深入对照。`reader_daily_probe` 只指额外的 5 例实际日量 API 抽核。`external_yearly_200/external_series_4` 是主线同签名完整物理相对论文年量的通过项数。全表 `registered=assimilation=0`。空白、失败、原参已证与正式登记不能混用。

### 版本与复算顺序

[运行表](READINESS_RUNS.tsv) 的 SHA-256 为 `7cfa12bd0698091193ae49ada5f7c9a0fe6c9febd84ffbea1a11f76ae54ffdd9`。[逐站表](READINESS_SITES.tsv) 的 SHA-256 为 `3cbd8307f02139ecfb95d705caf953a4bb5ce1b9724897ca50a6ab9262d9d39e`。以上两表按 Git 对象中的 LF 行尾计。原始 `summary-01/sites.tsv` 的 SHA-256 为 `bf1329400b92de5b128a3ba46155a0bba136dd0bbc48d0e3a1d623bb80873844`。输出根下 `MANIFEST.tsv` 自身的 SHA-256 为 `e3bd489712804cc37f23a1c87eebcfca2f89a7b227dae3524da429e27d98ba1f`。先按它逐文件核回 486 个文件的大小与散列。加清单共 487 个文件、513 个条目、264,369,358 字节。查验 21 份成功回执、1 份失败记录，434 个 NPZ 均与各自记录一致。按运行提交与文件路径回核 601 个源文件版本组合，共 113 个内容散列。外部证据散列及资源合计见 `INTEGRITY.json`。Git 只存方法、程序、测试、清单，未加入原驱动、教师或派生目标。

本批次已封存，只读复核直接使用以上例子和相应签名。检查工具版本为 `331ec033276391c585a6e2e3088f0e7cab0ae2b9`。按表中各次提交和相应 `run.json` 的 `command` 查完整参数，命令行模块为 `research.compact_physics.readiness.<文件名去扩展名>`。本批次诊断使用 `--root`、`--cache`、`--cpu 20` 和全新 `--output`，归档身份由 `registry.HOME` 固定。如以后获准重算，须给新结果另设独立批次和引用，保留只读上游目录名及签名。实验命令和时间也参与散列，新运行另有签名。

1. `pilot` 只对 `PLAN.md` 中两个固定站使用统一版物理，分别用两次独立冷启动核验。先封存两遍物理，再配对，只有原严格通过才测读取。7 个历史直接回退的运行提交为 `34b96f2081e987c8e202d53d571461bd439c4ada`，其中两个土类诊断另有凭据。
2. `inventory-02` 和 `reference-01` 核查身份和已存年链，经 `panel-01` 合并原配对。`windows-*-01` 复核两站年界。`residual-01` 的单日分段只作诊断。`residual-02` 和 `soil_terms-01` 分别固定年度入口和观测正常求解。
3. `decision-01` 的 `--pair`、`--window`、`--traces` 依次绑定 panel、residual-02 和两个 windows，`readcheck-*-01`、`raw-*-01` 均绑定此决定，`summary-01` 读取两组 readcheck。两个原档上下文先后串行。只复核读取时无需重做任何模拟。

本机实验使用逻辑 CPU 20 和低优先级。物理试制、窗口和读回用已有内存检查，可用物理内存和提交空间分别达到 20 和 15 GiB 后才开始。16 份完成的顶层回执累计 1,750.94 CPU 秒，墙钟 2,920.93 秒，含内存让行 945.11 秒。单进程峰值 1,910.3 MiB。两次整站试制合计 962.45 CPU 秒。未重复累加 5 份嵌套回执。首次名册核查失败无完整计时，以上也不包括测试、散列清点、示例读取、旧参照和原雪水实验。ORCJAX 下 17 个 `tests/test_compact*.py` 共 159 项通过，Ruff 通过本次核验代码及测试。
