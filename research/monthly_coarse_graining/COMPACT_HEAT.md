# 暖区单活动 PFT 的紧凑土壤热过程

## 接口与适用范围

`compact_heat.py` 的半小时过程保留原热湿度、长期湿度、显式雪配置下的地表连接、32 层隐式热扩散、热容量和导热率计算。两个槽依次对应原 PFT1 和 PFT14，PFT14 面积必须为 1。裸地槽面积为 0，保留其温度和系数，因为原无作物路径读取第一个槽的有机质分数计算共用导热率。两个槽均按交付调用的有效 `veget_mask_2d` 全真处理。当前的支持域是 11 层水文、32 层热网格、1800 s、无雪且全剖面高于冻结过渡区。雪厚、土温及植被面积在运行时检查。

| 输入 | 形状（B 为格点数） | 单位和含义 |
|---|---|---|
| `state.ptn`, `state.pcapa_en` | B×32×2 | K、J m⁻³ K⁻¹，上步温度和能量诊断容量 |
| `state.cgrnd`, `state.dgrnd` | B×31×2 | K、无量纲，上步积分系数 |
| `state.cgrnd_snow`, `state.dgrnd_snow`, `state.lambda_snow` | B×3、B×3、B | K、无量纲、无量纲，显式雪配置的地表连接 |
| `state.temp_sol_beg`, `state.soilcap`, `state.soilflx` | B | K、J m⁻² K⁻¹、W m⁻²，上步能量边界 |
| `state.shum_ngrnd_permalong` | B×32×2 | 长期湿度，0–1 |
| `state.soilcap_pft`, `state.soilflx_pft`, `state.stempdiag` | B×2、B×2、B×11 | 上步各槽能量边界、诊断土温 |
| `moisture.shumdiag_perma`, `mc_layh`, `mcl_layh`, `tmc_layh` | B×11 | 本步水文结算后湿度指数、总/液态容积含水率、积分水量 mm |
| `moisture.mc_layh_pft`, `mcl_layh_pft`, `tmc_layh_pft` | B×11×2 | 原水文向热过程传递的 PFT 湿度场 |
| `temp_sol_new`, `pb`, `snowrho`, `snowtemp`, `snowdz` | B、B、B×3、B×3、B×3 | 当前能量过程地表温度 K、气压 hPa，当前水文雪状态 kg m⁻³、K、m |
| `static` | 格点/垂直轴 | USDA 土类编号、refSOC、面积权重、原网格 `dlt/dz1/zlt/znt/dz5` 和步长 |

新状态包含全部表中记忆，输出还包含两槽 `pcapa/pkappa`，加权温度和导热率，`gtemp`、原热量诊断及热网格含水率。原接口的 `ptnlev1` 等于 `gtemp`，`deeptemp_prof` 等于新 `ptn`，`deephum_prof` 等于新长期湿度。`compact_heat_state_from_packet()` 仅在初始检查点截取所需两个槽。持续推进时应只消费自身新状态。

未来候选可提供一个活动热柱的 `HeatMaterialProposal(pcapa, pkappa)`，每字段 B×32。暖区单土类、共用 refSOC、作物特定温度关闭时，原物性在两个槽相同。候选路径检查物性有限且为正，将其传给原积分系数计算并生成下步 `pcapa_en`。雪物性仍使用源码独立公式，旧系数的本步温度推进及旧容量的本步热量诊断也保持原时序。现有原式无需候选。

## 源过程和时序

- Fortran `src_sechiba/thermosoil.f90:886–913` 先由本步水文更新热网格湿度，再用旧温度更新长期湿度。旧积分系数和实际新地表温度决定本步新剖面，随后计算本步表层增能量。`thermosoil_wlupdate:3648–3672` 的时间常数为 30 d。
- `thermosoil_profile:1807–1835` 即使雪厚为零也用 `cgrnd_snow(nsnow)+dgrnd_snow(nsnow)*temp_sol_eff` 给出顶层温度，逐层仿射扩散。`thermosoil_energy:2442–2460` 使用旧热容量与地表温度差。该诊断不是整剖面储热变化。
- `thermosoil_coef:1518–1725` 用本步新物性和新剖面计算下步系数，`thermosoil_getdiff:2566–2861` 处理土壤和雪物性。`thermosoil_main:995–1032` 记录下步能量边界和地表、深土诊断。
- JAX 原核 `jax_orchidee/sechiba/thermosoil.py` 的对应实现为 `thermosoil_humlev:1771–1921`、`thermosoil_wlupdate:1672–1707`、`thermosoil_profile_explicit_snow:1562–1633`、`thermosoil_energy_diagnostics:1636–1669`、`thermosoil_getdiff_explicit:2262–2465`、`thermosoil_coef_explicit_snow:2848–2993`、`thermosoil_final_state:3070–3097`。正常交付调用和初始热状态来自 `driver/orchestration.py:7556–7594`。

## 验证

ORCJAX，Python 3.11，研究工作树 `jax_orchidee/__init__.py`，JAX 双精度、CPU 18、PJRT_NPROC=1、OMP/BLAS 单线程。合成暖区一帧用原 14 槽 `thermosoil_explicit_step` 和两槽紧凑过程比较，原值的 `ptn/cgrnd/dgrnd`、热物性、`soilcap/soilflx`、雪连接、`stempdiag`、长期湿度和原热量诊断逐项最大绝差为 0。以原物性为候选提议，候选路径与原式全部返回数值逐项最大绝差为 0。雪厚非零的输入负检验报出正确错误。`tests/test_monthly_compact_heat.py` 两个测试均通过，约 15.45 s。

109（2002）、359（1963）分别从一次实际新年第一步热入口状态连续推演 96 步。气压和原热诊断来自既有 116 字段记录；当前真实水文向热的七个湿度量、地表温度和雪状态来自同站同起点的零改动补采。首步使用对应年界初始化后的热入口，此后不重置热剖面、长期湿度、热量记忆及积分系数。所捕获的 14 个入口状态字段均逐步独立比较，包括第 2 日首步。下表是二日各步的最大绝差，同时对原补采热边界和原 116 字段输出核对。气象、水文、地表能量采用该原轨迹的真实边界，尚未放入独立的水热气碳全耦合推进。

| 量 | 109 | 359 |
|---|---:|---:|
| `ptn`（K） | 6.82×10⁻¹² | 9.66×10⁻¹³ |
| `stempdiag`（K） | 1.36×10⁻¹² | 6.82×10⁻¹³ |
| `cgrnd`（K） | 6.88×10⁻¹² | 9.66×10⁻¹³ |
| `dgrnd` | 2.22×10⁻¹⁶ | 2.22×10⁻¹⁶ |
| `pcapa`、`pcapa_en`（J m⁻³ K⁻¹） | 0 | 0 |
| `pkappa`（W m⁻¹ K⁻¹） | 1.11×10⁻¹⁶ | 2.22×10⁻¹⁶ |
| `soilcap`（J m⁻² K⁻¹） | 8.00×10⁻¹¹ | 4.22×10⁻¹⁰ |
| `soilflx`（W m⁻²） | 1.57×10⁻¹¹ | 7.70×10⁻¹¹ |
| `shum_ngrnd_permalong` | 2.50×10⁻¹⁶ | 3.61×10⁻¹⁶ |
| `surfheat_incr`（J m⁻²） | 1.11×10⁻⁹ | 1.87×10⁻⁹ |
| `coldcont_incr`（J m⁻²） | 0 | 0 |

旧记录的前两日共 192 帧已核实 PFT14 面积均为 1，两个站的 `pcapa`、`pkappa` 均在原全部 14 槽间逐值相同。109 站原剖面温度 296.195–308.369 K，体积热容量 1.070–1.187×10⁶ J m⁻³ K⁻¹，导热率 0.530–0.886 W m⁻¹ K⁻¹；359 站对应 296.311–302.785 K、1.260–1.922×10⁶ J m⁻³ K⁻¹、1.053–1.890 W m⁻¹ K⁻¹。

实际输入和结果存放于主树 `outputs/research/monthly_coarse_graining/compact_20261219/`。`frames-v2/{109,359}/boundary.npz` 是补采，`heat/observed.json` 逐字段给出各站连续推演最大绝差及四个输入文件 SHA256，`heat/synthetic.json` 是合成对照，`heat/runtime-{109,359}.json` 是运行记录。两次独立 ORCJAX 进程使用同一 CPU18，含合成对照、编译和输入读取的墙钟分别 22.18 s 和 20.66 s，CPU 成本 21.80 s 和 20.08 s，峰值工作集 1156.62 MiB 和 1139.03 MiB。此处未做纯热核耗时基准或多年自主稳定性评估。

```powershell
$env:PJRT_NPROC = '1'
$env:JAX_ENABLE_X64 = 'true'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
conda run -n ORCJAX --no-capture-output python -B -c "import psutil,sys,runpy; psutil.Process().cpu_affinity([18]); sys.argv=['tests/test_monthly_compact_heat.py','--output','E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/heat']; runpy.run_path('tests/test_monthly_compact_heat.py',run_name='__main__')"
```
