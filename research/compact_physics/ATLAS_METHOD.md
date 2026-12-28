# D9 旧版失败的统一 Compact 核对方法

## 数据边界

归档在加入清单后共 5,381 个文件、5,788 个条目、2,592,397,036 字节。110 个完整回执合计 64,038.44 CPU 秒，单进程工作集峰值 7,565 MiB，年链因内存让行累计 1,560 秒。另 8 个失败回执未完整计时。Git 中的 [ATLAS_RUNS.tsv](ATLAS_RUNS.tsv) 用 NA 标记这些空白项。对应批次保留原表和 `provenance/source-map.json`，后者在两份清单生成前计量，核回了 184 个源文件版本。这些开销包括诊断、完整 JAX 长参照、重复回放和年界核对，不能直接作 Compact 制数单价。

- 固定旧物理的读入版本 `37ee1cc1bf07ee5c2ed04c6855cdd6c237641406`，取 `ATLAS_SPLIT.tsv` 的 451 个训练站。固定 `atlas_f5e254c1` 在 2026-12-27 08:00:32 至 08:00:33 UTC 的回执。这里的状态只描述快照时刻。D9 继续滚动生产，重读时不吸收新索引、在途文件或后写失败。
- 底本 `fb4fdcfa8279e1df22feba979affa93b40dd03ac`，完整 JAX 子树 `6219279e75803ed1d36847771e56e18689a55001`。新证据根为 `outputs/research/compact-physics/20261227-atlas-recovery`，相对项目主目录。所有 31 份物理失败回执逐一比对其**实际生产提交**、旧 12 个模块的文件指纹、材料、旧运行时和物理输入。不同生产提交的站号及输入摘要见 `census-01/failures.tsv`。同一站仅列第一次失败，不按重复日志计数。
- [source.py](atlas/source.py) 先以 Git 对象校验名册、协议和历史身份，再按输入、阶段回执和文件散列寻址。D5 的主机端站表查询仅在单次读取期间绑定已核实的 D9 训练站。没有修改土壤、物理算子、名册或输入。旧配置中的植被文件绝对路径按生产者原文复原，须能还原旧 deck 的完整 SHA，且要求 `IMPOSE_VEG=y`。核对 PFT14、土类、四个生效参数和 ARJV、无初始雪层、时钟 0、零初始生物量。新建群只从原始首步开始。
- `weather-01` 只检查 22 个静态预警训练站。按经纬度成对读取经指纹核对的 50 个气象文件中的 Tair、Snowf，记录原始通量首次非零的 6 小时段和按 DIM2 插值后气温首次达到或低于 273.15 K 的步号。降雪驱动、雪层状态和土体相变分别列报。气象只用于预筛。完整 JAX 的雪过程短窗另行冷启动，不借用邻站状态。
- 研究范围是原参、单点、运行中实际占地的红树林 PFT14 及裸地。无独立留出目标、网络拟合、参数扰动或梯度检验。D9 的 strict、探索与隔离身份完全保留。

## 论文设置与两条 JAX 路径

这 31 站各自有一套生效的原参数。逐站核实 31 份 `run.def` 和 31 份 `z1/used_run.def` 文件指纹。以 261.0-105.0 为例，原 `run.def` 第 68–70、147、190–191 行及 `used_run.def` 第 127、179、369、2294、2298、2886、2920、4695、4704 行表明，冻结、显式雪、CWRR、指定植被、潮位和盐度输入启用。原 `tides=y` 在实际配置中为 `TIDES=FALSE`，`READ_TIDE=TRUE`。这几项在 31 站一致。论文模板 `fortran_run_scripts/paper_250919/run.def.vn` 第 86、179 行的 `IMPOSE_VEG=n` 和 `use_refSOC_hydrol=y` 与实际配置相反。逐站证据优先于模板。

实际运行配置有 `PEAT_HYDRO=TRUE`。1961 年已审查的 HYDROL 系数轨迹显示占地红树林土块在该处进入非泥炭分支。两条 JAX 路径均按该边界执行，依据为 `jax_orchidee/driver/orchestration.py` 84–95 和 `traces/hydrol_1961_v9`。历史模块绑定和各站 Fortran 实际分支仍需核对，不能据此验证潮汐水文、泥炭或新的地下过程。批次 `provenance/paper-inputs.json` 保存原始行号、原文、配置和引用的 9 个 Fortran 文件指纹，SHA-256 为 `25243df0df88ce8546a7bf6ba661c247b1b5588d0f83cd5ce0bc627a7278c06e`。

## 首次失效的三个对照

源时钟从 1 开始。每年固定 365 天，每天 48 步。表中的日和步均从 1 计。日结算发生在第 48 步，负半小时所在的步号另记，不将两者合并。

1. [locate.py](atlas/locate.py) 从冻结旧版错误年的前一年末重放。1961 年的输入来自该站已成功的第一天结束。首个坏步由原异常、旧温度剖面和日末有效标志交叉定位。错误后计算的值不能作为后续起点。[control.py](atlas/control.py) 另走未插桩的旧积分作零改动对照。失败日由未插桩的 `heat_min` 和 `carbon.valid` 独立判定。若较长观测前缀有异，保留逐位失败，在原始未插桩日序列上再分段取得相应日初包，并分别检验两份实测前态的当日响应。只有未改变的事件读数用于解释首因。观测未过的站不据此发放产品。
2. [window.py](atlas/window.py) 对同一个日初状态、相同原参数、逐步气象在统一版修前、修后计算，核不采集与采集结果。仅从旧版确认无相变的日初恢复入口液态水。失败日后的结果只供诊断。[mechanism.py](atlas/mechanism.py) 显式逐项列出日更新的失效条件。[carbon.py](atlas/carbon.py) 用完整 JAX 的碳过程对照同一组晨间库存和日输入。这一比较不认证此前的水热历史。
3. [native.py](atlas/native.py) 使用与 D5、D6 相同的完整 JAX 接口，独立从时钟 1 建群，首日后每次推进 28 天，每年 13 段，逐年校验重启链。统一版从同一原始建群条件独立跑两遍，一遍不采集，一遍采集。双方各自跨年，完全不交换状态。[trace.py](atlas/trace.py) 和 [journal.py](atlas/journal.py) 从事件前一天到后两天对齐 192 个半小时和日末库存。采集与原版均须核对。额外观测不作为状态输入。

## 原物理与处理边界

| 过程 | 论文代码依据，路径相对 `fortran_source/ORCHIDEE` | 本轮处理 |
|---|---|---|
| 冠层同化、盐度与淹水 | `src_sechiba/diffuco.f90::diffuco_trans_co2` 2346–2364、2820–2840、2896–2897 | 激活和分层求和后仍保留符号。以每步 g C/m² 计入日量。本次负半小时见于弱辐射且有有效供水的一步，不能把负日 GPP 设为零。 |
| 维持呼吸、负库与 NPP | `src_stomate/stomate_npp.f90::npp_calc` 383–386、499–530 | 非正日把 GPP 减维持需求记入储备，分配额归零。仅负碳库补至 min_stomate，补记量从维持呼吸扣回，维持呼吸可能为负。保留真实 GPP 和原收支门限。 |
| 叶碳和叶龄 | 同一 `npp_calc` 551–588，`src_stomate/lpj_gap.f90::gap` 231–240，`stomate_turnover.f90::turn` 577–655，`stomate_vmax.f90::vmax` 197–310 | 更新叶龄比例的门槛与负库补记条件不同。仍为正但微量的叶不会因此补到 1e-8。已有耗竭叶分支只做单步和条件外推诊断，不替换正式入口。 |
| 热相变和冻水 | `src_sechiba/thermosoil.f90::thermosoil_main` 893–913、995–1032，`thermosoil_getdiff` 2719–2765，`hydrol.f90::hydrol_soil_froz` 8332–8460 | 沿用[已有实现](FREEZE.md)，保留 272.15–274.15 K 过渡带、两类冻结比例和跨步液态水。日内任一监测土温 ≤273.15 K，或年末任一监测土温 ≤274.15 K 或带冰时，保持整站退出。 |
| 根系与水分胁迫 | `src_sechiba/hydrol.f90::hydrol_soil` 6574–6694、6734–6739，`sechiba.f90::sechiba_main` 1048–1062、1186–1187 | 保留动态根权、层供水、水分胁迫和年界状态。区分 DIFFUCO 入口 humrel 与 HYDROL 输出给 STOMATE 的 vegstress。 |
| 积雪 | `src_sechiba/hydrol.f90::hydrol_main` 1182，`explicitsnow.f90::explicitsnow_main` 206–254、395–398，`explicitsnow_fall` 1205–1219 | 气温 ≤273.15 K 或任意正降雪输入均不进入统一版。无雪地表过零不裁温。雪层质量和深度须另查完整 JAX，不从降雪量推断。 |

此次物理修改仅在 [phase_scan.py](phase_scan.py) 把日碳调用接回已存在的 [negative_gpp.carbon_step](../monthly_coarse_graining/negative_gpp.py)。折叠后的负日才走带符号储备分支，零日和正日继续走原函数。建群、热学、水文、根系、土壤和碳库有效性检查不变。旧版从未释放旧错误日的后缀。用旧版被拒绝前计算的残差诊断局部遗漏，不把它当作已进入教师的失衡。

[前次 319.0-073.0](HYBRID_EVENTS.md) 是 D7C 网络的微正日切换到零日，维持呼吸由按器官分担转为储备扣款。此次 5 站的失败是实际负日触发旧物理适用性限制，另 8 站在全天零同化后因周转使仍为正的叶碳越过适用下限。可共同触发储备补记，不能合并首因。材料不足以推断 D9 网络也在这些时刻跳档。

## 年末热容诊断

[year_exchange.py](atlas/year_exchange.py) 只用于 101.0-117.0。先核实全程两条统一版轨迹的 GPP 负日数，复核共有计算源和输入。用上次及此次各自签名的 1973 年末状态，各配旧、新碳调用，以相同逐步天气、原参、USDA 2 静态水文常量和年度重置各走 1974 年。历史调用只在编译本进程的对照图时恢复。两条对角线须各自与原有 33 项日字段和完整年末包逐位一致，对照矩阵不产生重启或替代序列。

另在每条原路径取最后半小时热过程的实际入口，观测开关须通过上述逐位检查。仅切换当时水文刚写完的总水与液水剖面，重新计算水文诊断及共享的 `thermosoil_explicit_transition`。比较自身、另一版与完整 JAX 的实测水剖面。表观热容的计算依据为 `src_sechiba/thermosoil.f90::thermosoil_coef` 1558–1592 及 `jax_orchidee/sechiba/thermosoil.py::thermosoil_coef_soil_no_snow` 2778–2824。检查这一写入能否解释年末超差，不反推最早的前态差异源。

## 冷边界的实际水文状态

[edge_water.py](atlas/edge_water.py) 只用每站首次越界前一步的两个实测热剖面、解前和解后的总水。经 [transition.entering](transition.py) 与 `transition.refresh` 两次调用共享水文冻结程序。用入口冻结比例重算液水，同时检查新写出的水文冰及所有零与非零层的位置。该步求解后热学写出的温度用于下一次水文调用。未让任何被拒绝的年链往后续接。

`hydrol.f90::hydrol_calculate_temp_hydro` 9597–9662 按网格厚度插值温度。`hydrol_soil_froz` 8399–8426 在过渡带内根据残余水量选择线性或热力学关系，在 8436–8456 按整柱温湿状态校正。`hydrol_soil` 6316–6328、6884–6897 区分液水和求解后比例。标签 `thermo_all_liquid` 只在确有过渡层、没有更冷层、带内全为热力学关系且所有水文冰比例为零时报告。它不代表热学潜热项为零，也不定义一个新的温度门限。重放用 `edge_water`，原始时钟和层号从 1 起。

## 从实测水量复核深层体积热容

只在四站原中断日窗口和 253.0-111.0 的 1974 年水文冻结窗口核验。以每个时钟实际写出的占地土块总水量为输入。仅看两边土温都高于 274.15 K 的第 11–32 个热层，不从温度阈值反算或替换水分。第 11 层用第 10、11 个水文节点插值，第 12–32 层沿用水文末节点。水分贡献系数为 4.18×10⁶ J/(m³·K)。其余干土和孔隙项在同站相同。对应 `thermosoil.f90::thermosoil_humlev` 2317–2321、2349–2356，`thermosoil_getdiff` 2714、2731–2740、2788，`src_parameters/constantes_soil_var.f90` 107 和 `jax_orchidee/sechiba/thermosoil.py` 47、1860–1863、1892–1895、2370、2398、2421。

以每站 `trace.npz` 为 `a`，`compact.npz` 为 `b`，原驱动 `initial.npz` 的 `site.heat.zlt`、`site.heat.znt` 为网格。在核实对应的 SHA-256 后用 NumPy 读取，模块别名为 `np`。原样自比须为零。两边分别计算水分对热容的贡献，再将其差与真实体积热容差比较。记录最大残差以及采用原状态门限时分类不一致的个数。该检验不改变任何年链，不识别水分差异的最早来源。

```python
def deep_heat(moisture, zlt, znt):
    # thermosoil_humlev 2317–2321, 2349–2356. Restrict to levels 11–32.
    result = np.repeat(moisture[:, 10:11], 22, axis=1)
    dz = zlt[10] - znt[9]
    result[:, 0] = (moisture[:, 9] * ((zlt[10] - zlt[9]) / dz)
                    + moisture[:, 10] * ((zlt[9] - znt[9]) / dz))
    return 4.18e6 * result

def capacity_check(a, b, zlt, znt):
    # In this layer range the mineral part is shared. a = full, b = Compact.
    predicted = deep_heat(b["moisture"], zlt, znt) - deep_heat(a["moisture"], zlt, znt)
    actual = (b["pcapa_en"] - a["pcapa_en"])[:, 10:]
    limit = 1e-8 + 1e-10 * abs(a["pcapa_en"][:, 10:])
    assert np.minimum(a["temperature"], b["temperature"])[:, 10:].min() > 274.15
    return actual, predicted, limit
```

逐窗数据、输入散列和诊断见 `provenance/deep-heat.json`，SHA-256 为 `c96b498050a2e63a8bddab5b3789fc74918c1a2d1c018e2ab6df6877a6090987`。

## 降雪、积雪和冻土的区别

[weather.py](atlas/weather.py) 记录首个正降雪的源通量。完整 JAX 原运行设置下，用 [snow.py](atlas/snow.py) 从 1961 年时钟 1 启动，追踪首个正降雪的前一天、当天和后一天。比较逐层厚度乘以密度的质量、HYDROL 写出值和 STOMATE 看见的雪层。检查 329.0-053.0 的 5 个块以及 319.0-057.0 的 8 个块，原积分与采集积分共 1,400、2,240 个日量值和全部分段末状态摘要各自逐位一致。只在这两个三日窗内解释事件先后，不能把雪层检查扩展为土壤冻结判断。

319.0-057.0 三天内，单看降雪、融雪和雪存量，差 0.01460437866 kg/m²。按 `provenance/snow-screen.json`，只为该站加录 [snow_budget.py](atlas/snow_budget.py) 的实际限量后升华、非植被份额、回交土壤的额外扣款和其他融水项。软件依据为 `explicitsnow.f90::explicitsnow_main` 251–323、325–336、512–516，`explicitsnow_fall` 1160–1172，`jax_orchidee/sechiba/hydrol.py::explicitsnow_sublimation_step` 3638–3694 以及 4404–4420、5508–5518。同站逐步读取每个实际通量，检查从前一步到当前步的雪质量传递，禁止把未解释差值命名为某个实测通量。雪期内另有 0.00865275 kg/m² 雨。这里核验固态存量及其实际通量，不把整场降雨加到雪库存中。实测 9530–9551 步累计升华 0.014604378664079582 kg/m²，另有土壤扣款 9.41008e−6 kg/m²，不参与该雪账。逐步最大残差 1.15e−16，整窗残差 4.59e−16 kg/m²。

原 `snow_budget-319.0-057.0-01` 在核对冷启动文件逐位相同时失败。保留其失败回执。独立 [snow_review.py](atlas/snow_review.py) 只读两套凭据，各自用 `source_clock.py::source_clock_setup_from_config` 635–646 从对应的同内容、不同路径的 `used_run.def` 复原绑定。仅运行标识符不同，除此以外整个首步文件逐字节相同，含时钟、9 个来源字符串与全部物理状态。两次原积分及开观测的全部 8 个段末状态摘要一致，原 33 项、59,104 个值逐位一致。不得互换重启。独立复核只用于收支。复核初版的 JSON 元组回读被拒，另以列表保存同一指针，凭据见 `snow_review-02`。

复核已有归档用 `snow_review`，固定前次 `snow-319.0-057.0-01` 回执。该站与 D7C 的 319.0-073.0 不同。

## 公开入口与整站回退

常规命令仍是 `python -m research.compact_physics`。用 [scope.py](scope.py) 中固定名称和完整 JAX 年链的 SHA-256 绑定新增站。D5/D6 的读取方式保持原样。已绑定新增站调用同一个 [phase_scan.advance](phase_scan.py) 和 [phase_long.produce](phase_long.py)，按实际状态处理水热和根系。选站只决定从哪里读取同站输入和参照。单站进程先选择共享模块所需的 D5 或 D6 目录，D9 另从 [binding.Bound](atlas/binding.py) 中读入签名一致的本地资料。无需指定热学模式。

固定实验的索引只提供复核入口。公开站对照要求原站、冷起点、原参数、有效土类、材料、时钟与运行环境匹配，参考年链按年签名相接。先封存没有使用参考结果的统一积分，再打开完整年包。原有逐日、状态和零日标准不变。另验证相变状态、观测开关、收支和 50 年原始年界。`unified.selected` 只给出已经决定的一条全时段序列。配对超限或超范围时保留失败，返回独立完整 JAX 的全部 18,250 天。`unified.example` 在回退站拒绝发放标签。缺少可信参考或运行身份不符时直接报错。不能把未配对试验的 `labels` 目录当训练数据。

以下在同一台 Windows 机器的独立工作树内示范。复核运行时将 `$case` 换成表内完整站号，使用同版 ORCJAX 与可信本地归档。每次使用全新输出目录，留足可用内存及提交额度，低优先级串行执行。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
Set-Location -LiteralPath "$root/runtime/worktrees/compact-physics"
$z = "$root/outputs/research/compact-physics/20261227-atlas-recovery"
$case = '249.0-113.0'
$job = [guid]::NewGuid().ToString('N')
$fresh = "$root/outputs/research/compact-physics/verify-$job/station-$case-01"
$scratch = "$env:TEMP/compact-$job"
New-Item -ItemType Directory -Path $scratch
$env:TEMP = $env:TMP = $scratch
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_DATA_ROOT = "$root/data"
$env:ORCHIDEE_OUTPUT_ROOT = "$scratch/outputs"
$env:JAX_COMPILATION_CACHE_DIR = "$scratch/compile"
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:PJRT_NPROC = '1'
$env:JAX_ENABLE_X64 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:PYTHONUTF8 = '1'
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = [System.Diagnostics.ProcessPriorityClass]::BelowNormal
conda run -n ORCJAX python -B -m research.compact_physics --case $case --root $root --cpu 20 --output $fresh --cache $env:JAX_COMPILATION_CACHE_DIR
```

已有结果可直接按本站签名读取，无需再次推演。下面的 Python 示例在同一环境的新进程中运行。[当前 18 站索引](ATLAS_STATIONS.tsv)和输出报告都必须通过散列校验。若只需日量，可省略最后一个分支。

```python
import csv
import hashlib
import os
from pathlib import Path
from research.compact_physics import scope

site = "249.0-113.0"
root = Path(os.environ["ORCHIDEE_REPO_ROOT"])
home = root / "outputs/research/compact-physics/20261227-atlas-recovery"
table = home / "ATLAS_STATIONS.tsv"
raw = table.read_bytes()
if hashlib.sha256(raw).hexdigest() != "da196c1f59f5a77ce4f161716c76a09dff81d1744960d0c130074a6599236865":
    raise ValueError("station index changed")
rows = csv.DictReader(raw.decode("utf8").splitlines(), delimiter="\t")
row, = [r for r in rows if r["site"] == site]
os.environ["ORCHIDEE_HYBRID_CAMPAIGN"] = scope.campaign(site)
from research.compact_physics import unified

path, pin = home / row["run"], row["report"]
result = unified.selected(path, pin)
print(result.engine, result.days.shape)
if result.engine == "compact":
    sample = unified.example(root, path, pin, last=2010)
    print(sample.obs.shape)
```

### 连续标签和旧批证据

[phase_reader.py](phase_reader.py) 从每五年一包的 54 个字段中读取 `obs` 和 [multisoil_cache.TARGETS](../monthly_coarse_graining/multisoil_cache.py) 中 14 组过程标签。核对 1961 年初值、每个半小时和日末时钟、跨日及跨年 `humrel`、`qsurf` 传递和标签块首尾库存。分别只读到 1995 及读到 2010。[consumer.py](atlas/consumer.py) 在任务临时目录重建 D9 所用的两段驱动和目标文件，只取经散列固定的 `atlas_data.data`、`atlas_data.batch`、`joint_common.fingerprint` 三个函数。读入已核实的训练身份，走文件提供者路径，检查 18,250×6 日量、158 个联合批次叶节点和指纹。临时提供者没有发布权限，完成即清理。没有创建 D9 索引、打开网络权重或启动训练。

原七站与上轮 `20261226-unified` 比较已保存的原生状态、日量和全部 54 个诊断字段。新增站与同批原始 `forward` 做逐位复算。[replay.py](atlas/replay.py) 对通过站和回退站均独立重算严格得分，读回实际选择的日量，逐位比较，另对失败站验证标签读取被拒。本轮通过且旧 D9 已有严格索引的五站还核对原缓存的全部 15 组目标和实际训练批次指纹。格式相同、实际数组逐位相同、可替换旧教师、可纳入新联合训练分别判断。249.0-113.0 没有旧 D9 批次。101.0-117.0 此次未通过，不提供新标签对读。新旧标签混用还需由独立实验预先明确版本和分组、复核分布及训练影响。

### 复算顺序

所有演算参数、来源提交和输入签名保留在各子目录的 `run.json`，`complete.json` 包含其 SHA-256。若有失败，读取同目录的 `failure.json`，不得把已写前缀作合格年链。较早未提交的脚本快照以散列索引到各次提交或 `provenance` 中的原始字节。调用研究模块时用同一环境、`--root`、`--cache`、`--cpu 20` 和全新的具名 `--output`。所有研究模块前缀为 `research.compact_physics.atlas.`。在 `atlas` 诊断中用 D5 时清空 `ORCHIDEE_HYBRID_CAMPAIGN`，其余读取器选 `expand_837c9fb5`。不要把 `atlas_f5e254c1` 设成写入目录。

1. `control`、`limit` 在签名的旧首次失效窗口上检查观测和正叶耗竭。条件外推仅隔离叶子系统，不能作为该站未来天气或再建群预测。
2. `screen --sites <站号...>` 只测域和年界，禁止续接前缀。D5 风险对照单独运行。未配对成功不能作为教师。
3. `drivers --case <站号>` 从原强迫重建输入。独立 `forward` 和 `native` 各从原始首步开始。全时段的独立参考开销最大，可优先复用可信年链。已有固定输入时用 `trace --case <站号> --candidate native-<站号>-01 <报告签名>`、`journal` 依次复核失败日，后者的上游为 `trace`。雪诊断使用 `snow`。干湿专项复算见输出根目录下的 `WATER_EVENTS.md`。
4. 公开入口输出允许在另一个具名批次创建。对照本次固定批次时用 `replay`、`consumer` 绑定原站目录名及签名。两者仅接受本次归档边界内的目录，后者还要求站级严格通过。汇总模块 `delivery` 读取签名证据表，`impact_plot` 读取签名汇总表。复算时逐层绑定原始或新签名，所有原记录只读保留。
5. `subdaily --case <站号> --candidate <站级目录名> <报告签名>` 只对 141.0-075.0 与 249.0-113.0 比较旧统一版与当前版，固定上次未插桩的完整 JAX 基准、原有 16 项状态门限和从第 49 步起的两年窗口。`year_exchange --case 101.0-117.0` 只复放 1974 年。`compatibility --candidate <汇总目录名> <报告签名>` 在每个实际读回站上按目标量重算差异、严格零值及符号错位，不解释为网络开关次数。

6. `thaw --case 253.0-111.0` 用同站 `native` 的目录名和报告签名作为 `--candidate`，从冻结年份的完整 JAX 首日和统一版上一年末各自恢复，核 1974 年第 37–42 天。水文由前态计算冻结比例，总水、退出液水和新冻结比例按 `hydrol_soil` 5673–5684、6316–6327、6884–6897 检验。
7. `edge` 按 `provenance/cold-scope.json` 只留下十站原土温退出前两天至退出半小时的观测和此前已完成的日量。先以 `drivers` 复原 249.0-115.0 的本站输入，再由 `edge_year` 保存本站完整 JAX 1961 年整年，`edge_native --pair <edge_year 目录> <签名> --window <edge 目录> <签名>` 在 1962 年独立重启。比较截止本站第一次退出。只用 249.0-113.0 的已核时钟作参照，未转移气象或状态。
