# 可直接在连续 JAX 日扫描中调用的 PFT14 碳与冠层状态

[原生日碳重放](NATIVE_CARBON.md) · [源日碳核](CARBON_PILOT.md) · [实现](compact_carbon.py)

**源日碳与分配记忆已经接成纯 JAX 日递推。** 给定当日真实的48步光合、水分、气温和土温诊断，由自己的日初状态计算当日呼吸及碳分配、死亡、周转、叶龄迁移、日末冠层及生长温度。原生初始化一次，所有日末状态返回下一日。109 站 2002 全年和359站 1963 首周的源条件重放通过，后续独立模型只须供自身逐步的五项输入。

## 一　混合集成接口

- `from_native_packet(packet)` 返回 `CompactCarbonState`。`carbon[21]` 为12个碳库、内部年龄、4组叶龄和4组份额；另保留 `moiavail_week`、`tsoil_month[11]`、`soilhum_month[11]`、`t2m_month`、`lai`、`vcmax`、`temp_growth`、`height`、`veget`，及 `firstcall_season` 布尔值。温度记忆用 K，DIFFUCO 的 temp_growth 用 °C。除初始化之外，以上均由上一步自产状态得到。
- `geometry_from_diaglev(diaglev)` 按实际垂向物理网格生成两套11层归一权重。根区指数剖面逆深度0.8 m⁻¹，氮限制逆深度5 m⁻¹。
- `CompactCarbonForcing(gpp, air, vegstress, stempdiag, shumdiag)`，前三项 shape (48,)，末两项 shape (48,11)。GPP 保持带符号的 g C m⁻²/步，气温和诊断层土温为 K，实际生长供水 vegstress 及 HYDROL shumdiag 为0–1。施加相同的48步及全 PFT14 面积，先计算当日真实五项序列，再在日界调用日碳。
- `carbon_step(state, forcing, params, geometry)` 返回同一结构的下一日状态与 `CarbonDiagnostics`。参数顺序固定为物理值 `[VCMAX25,MAINT_RESP_SLOPE_C,ALLOC_MIN,RESIDENCE_TIME]`。诊断包括 GPP、NPP、AGB、BGB、维持和生长呼吸、死亡碳、周转碳、活体碳及日余额 `balance`，以及日生长供水 `growth_water`、水分限制 `limit_w`、氮代理限制 `limit_n`、资源限制 `resource`、扣除当日维护份额后的 `available_carbon`、本支适用 `valid`、维护无截断 `maintenance_uncut`、负 GPP 步数。
- `scan_carbon(initial, forcing, params, geometry)` 是完整日序列条件重放入口。也可直接在上层混合模型 `jax.lax.scan` 的日循环中调用 `carbon_step`。新年起点执行 `state._replace(firstcall_season=True)`，记忆只有在源规定的空记忆条件才初始化，其他值延续。

## 二　沿用源公式与原时钟

**日内光合累计与维护。** 按原每天86400秒及半小时1800秒，PFT14 满面积时将每步 GPP 先乘48，再按原累计乘1800求和除86400。负半小时值按带符号数据处理。零日 GPP 在日碳核中仍使用准确零值分支，储备扣款与负库回补保留。源允许正负半小时累积形成零日 GPP，浮点数相减仍可能产生微小非零；当前实现不额外四舍五入或按阈值归零，负日 GPP 会标记适用域为假。

维护温度截断在半小时计算。因为日初库存、LAI 和 PFT14 的常数温度斜率在48步内固定，可对气温和根区温度各自先累加 `max(1+slope*(T-273.15),0)`，按日均后乘真实日初各器官库存和零度系数，再乘原叶冠层衰减。这精确延续源半小时截断，避免生成48×12维护需求中间序列。在无截断时复现已验证的 `feedback_day`；降温跨截断时仍保留原逐步系数的效应。来源为 `stomate/daily.py:474–497,713–755`、`stomate/carbon_kernels.py:2443–2547`，Fortran `stomate_main` 3020–3032、3187–3267 与 `maint_respiration` 205–379。

**分配输入和生长温度。** 周供水、月土温和月土壤湿度按源 7、20、20 日常数更新，计算今天有效水分及氮限制。月气温也按原20日温度记忆更新，温度生长参数在日末为 `T2M_MONTH−273.15`（`driver/orchestration.py:10211–10220`、Fortran `stomate.f90:5049`）。年首对空记忆的初始化来自 `stomate_season.f90:386–473`，记忆更新来自 593–598、748–772，JAX `stomate/season.py:296–374,381–452,511–515`。原日分配限制的公式与源码范围见[原生日碳重放](NATIVE_CARBON.md)。

**高度和冠盖。** 两个原生重启实际 PFT14 高度均为30 m。两站设置 `STOMATE_OK_DGVM=FALSE`、`LPJ_GAP_CONST_MORT=TRUE`。Fortran `stomate_lpj.f90:1144–1172` 的 crown 只在 DGVM 或非常数死亡条件进入，`lpj_crown.f90:119–122` 对静态植被明确定义拒绝。JAX `stomate/integration.py:2447–2519,2727` 在此分支将原有高度原样传出，而 `driver/orchestration.py:10294–10305` 在日末写入它。因此当前域的 height 保存起点原值且逐日连续传递，绝非根据当日生物量重算。冠盖 `veget=1-exp(-lai)` 来源为 `slowproc_veget_explicit`（`sechiba/slowproc.py:934–982`、Fortran `slowproc.f90:2858–2897`），两站 PFT14 面积为1、非生物地表分数0、`EXT_COEFF_VEGETFRAC=1`。正式计算必须使用自身更新后的 LAI。

本接口只覆盖已经用[原生日碳重放](NATIVE_CARBON.md)验证的静态已占据 PFT14 分支。初始化核对其无缺叶、无衰老、无储备动员、满覆盖、全部非活动 PFT 的周湿度记忆为零、SLA=.0153。日步检查真实有限输入、日 GPP 非负、湿度范围、有效物理参数、日初与日末正叶碳、非负库存及叶龄、归一化叶龄比例与物理底边界等。其他 PFT、火、清除、动态植被、分段日时钟、负日 GPP 仍需原分支补充或独立验证。适用标志可由外层读取和汇总。

## 三　两站条件回放的验证

直接使用已冻结的116段字段及原生重启输入。不用原生教师日末碳状态更新紧凑模型。给定物理半小时输入后验证原日碳记录以及前次从同一原生输入核对的21状态和资源记忆。下表为最大绝差。

| 量 | 109，365日 | 359，7日 |
|---|---:|---:|
| 21 状态（相对原生条件日碳重放） | 1.023e-12 | 1.137e-13 |
| 日 GPP | 2.220e-16 | 4.441e-16 |
| 日 NPP | 2.220e-16 | 6.661e-16 |
| 日 AGB | 3.553e-15 | 0 |
| 日 BGB | 1.776e-15 | 0 |
| 维持呼吸 | 1.665e-16 | 7.772e-16 |
| 生长呼吸 | 8.327e-17 | 4.441e-16 |
| 死亡碳 | 2.082e-17 | 2.776e-17 |
| 周转碳 | 5.829e-16 | 8.327e-17 |
| 活体日余额 | 4.319e-13 | 2.738e-13 |
| 水资源限制 | 6.661e-16 | 5.551e-16 |
| 氮资源限制 | 8.882e-16 | 1.166e-14 |
| 原物理日入口 LAI | 1.332e-15 | 4.441e-16 |
| 原物理日入口 Vcmax | 9.948e-14 | 1.421e-14 |
| 原物理日入口生长温度 | 5.116e-13 | 1.137e-13 |
| 原物理日入口冠盖 veget | 7.772e-16 | 1.110e-16 |
| 高度与静态初值差 | 0 | 0 |

所有372天满足当前域标志，实际19个负半小时均保留，109 的68个零日准确进入原零光合分支。源条件下两站全部半小时维护无温度截断。另用合成低温测试逐半小时夹断，与原维护温度分器官结果相符。原始日账没有逐器官及分叶龄逐日真值；21状态上表的独立对照由交付版日账和次日光合接口共同约束。

## 四　四个物理参数的局部梯度

两站均固定同一个年末状态，连续计算第1–7日。条件 GPP、水热及根系供水仍读取既有物理输入。每个参数分别在其物理值上计算一个 JVP，与同图中心差分比较，步长分别取物理值绝对值的 10⁻³、10⁻⁴、10⁻⁵。观测向量取七日累计 NPP、末日 AGB、末日 BGB 和下一日有效 Vcmax，该定义使得在固定 GPP 试验里仍然直接看得见 VCMAX25 对有效 Vcmax 的影响。

| 物理参数与指标 | 109 JVP | 359 JVP |
|---|---:|---:|
| VCMAX25 → Vcmax | 0.6444075845 | 0.8003082899 |
| MAINT_RESP_SLOPE_C → 累计 NPP | −45.04673875 | −69.35789904 |
| ALLOC_MIN → AGB | 6.872949027e-5 | 0.1129640867 |
| RESIDENCE_TIME → BGB | 2.378982926e-5 | 0.0012366677 |

四参数四观测量的最细档 JVP 与自身差分最大绝差分别为 7.75×10⁻⁸ 和 2.90×10⁻⁸。原值逐项核对。固定 GPP 下 VCMAX25 对 NPP、AGB、BGB 的七日条件导数为0。完整可微耦合由冠层返回值进入后续自身光合和水热过程后才能评价真实反馈、独立参数响应和训练成本。

## 五　复算与产物

本轮在研究工作树运行 ORCJAX、CPU x64，固定逻辑核14，`PJRT_NPROC=1`、OpenBLAS/OMP/MKL 各1线程。两站含读取、轻量编译、4轴JVP及差分、写出合计8.4844进程 CPU 秒，墙钟8.7726秒，峰值工作集409.86 MiB。输出在主树 `outputs/research/monthly_coarse_graining/compact_20261219/carbon/{109,359}/` 下，4文件共 188,348 字节。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$out = "$root/outputs/research/monthly_coarse_graining/compact-carbon-$(Get-Date -Format yyyyMMdd-HHmmss)"
$env:PJRT_NPROC = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.compact_carbon --root $root --output $out --cpu 14
conda run -n ORCJAX python -B -m pytest -q tests/test_monthly_compact_carbon.py
```

四项测试通过，含带符号半小时 GPP、准确零日、温度夹断、首日记忆初始化、两日状态传递和物理参数 JVP。Ruff 通过。没有执行新的完整物理模型。
