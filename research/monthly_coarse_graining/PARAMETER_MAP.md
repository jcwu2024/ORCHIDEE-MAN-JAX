# 高效可微混合模型的参数开放地图

2026-12-19，研究树 `research/efficient-differentiable-hybrid`，起点 `06f334e28fbc1ccc6e3222d67c3be63056f3d344`，依据物理树 `6219279e75803ed1d36847771e56e18689a55001`。本表针对目前单一自然、常绿 PFT14、非 DGVM、常数死亡、暖土矿质土、12 个活体碳库的物理与日边界混合路径。未执行模型、求导或训练，也未读取冻结组的科学输出。参数来源采用 `fortran_source/ORCHIDEE` 中实际过程、论文 `fortran_run_scripts/paper_250919` 配置及实际运行 deck。

## 1. 当前参数域和试验秩

用 `parameter_inventory.py` 扫描 `tab_res_cali.csv` 的 669 条独立 landpoint 记录，逐站核对 `reference/OUT/orc_calibrate_250919_sen/arg2_1.0/<site>/I<iter>/S<sim>_*/run.def`。对冻结 56 站，只读 `compact_20261219/panel/selection.json` 及 `bundles/<site>/{manifest.json,used_run.def}`，逐站核对 selection、deck、原始 deck SHA256 和四参数 readback。两批数据的四参均与校准表一致。输出 `outputs/research/monthly_coarse_graining/shared_20261219/parameters/{parameter_statistics.json,baseline_deck_parameters.csv,frozen_panel_parameters.csv}`。可在 ORCJAX 中复算，不依赖 JAX 或任何科学结果。

| 参数 | 669 站最小–最大（中位） | 56 站最小–最大（中位） | 32 训练站最小–最大 |
| --- | --- | --- | --- |
| p2 `VCMAX25__00014` (µmol CO₂ m⁻² s⁻¹) | 20.0181–70 (61.1458) | 29.7493–69.9553 (61.7274) | 29.7493–69.9553 |
| p3 `MAINT_RESP_SLOPE_C__00014` (K⁻¹) | 0.0000011–0.3 (0.0548182) | 0.0001214–0.2947623 (0.0316062) | 0.000138–0.2947623 |
| p4 `ALLOC_MIN__00014` (fraction) | 0.1000685–0.4 (0.316029) | 0.1003087–0.4 (0.333026) | 0.1003087–0.4 |
| p5 `RESIDENCE_TIME__00014` (yr) | 5.00234–100 (66.3542) | 6.08294–99.98659 (60.5897) | 6.49161–99.9792 |
| `ARJV__00014` (dimensionless) | 2.30357–5.87049 (2.51043) | 2.30449–4.23642 (2.49529) | 2.30449–4.23642 |

上述为经验支持范围。论文脚本 `c2.4_Model_run_functions_sensitivity.py::make_job` 145–157、284–296 由 p2–p5 写入前四参，并用 `ARJV = 100/VCMAX25 + 25×0.035` 同步设置 Jmax 回归截距。在 `BRJV=-0.035` 时该式保持 25°C、未乘叶龄效率的 Jmax 基准为 100。669/56 站最大公式残差均小于 5e-12。Pearson 相关为 -0.946/-0.965，实际为一条非线性曲线，所以历史校准没有独立 ARJV 变化。其余四参按 (VCMAX,C,ALLOC,RESIDENCE) 次序的非对角相关，669/56 分别为 `(0.154,-0.007,0.032,-0.020,0.226,-0.054)` / `(0.078,-0.078,0.180,0.225,0.344,-0.152)`，表示站间自然共变，不能替代站内受控变化。32/8/16 训练、验证、测试分组的完整参数统计见 JSON。训练站暂未覆盖全基准的低 VCMAX 和极低呼吸斜率尾部。

冻结队列的五个训练臂由 `daily_labels.py:24–32`、`daily_fit.py:22`、`panel_labels.py:24` 明确给定。以基准为 1 的乘数变化为 `[0,0,0,0]`、`[±0.10,0,0,0]`、`[0,±0.15,±0.10,±0.10]`，后三项同号，矩阵秩 2，非零奇异值 0.29155、0.14142。训练因子匹配不能建立后三轴各自的局部 Teacher 响应；跨站自然差异和显式慢碳导数仍可能提供信息。把只用于验证/测试的 mixed 对计入也仅秩 3，不能用于补训练集。

最省成对设计是在指定训练站增加 `maint_minus/plus`（C×0.85/1.15，其余固定）及 `alloc_minus/plus`（ALLOC_MIN×0.90/1.10，其余固定）。9 臂合计的四个奇异值为 0.34231、0.16484、0.14142、0.07519，满秩。可由慢参数联合方向扣除两个独立分量在局部线性极限推得 residence 方向，非线性和参数交互仍需单独 `residence×0.90/1.10` 一对验证。优先在训练组内选择低/中/高 VCMAX、低/高斜率、短/长 residence 及不同土质和水分胁迫的站点，小规模补臂再评估决定扩到 32 站。当前训练中心和这些 ±幅值可能越出原校准最小–最大值，须标记外域并检查有效分支，不能宣称全范围已覆盖。极低 C 的相对扰动可能信号太小，另加绝对小步长梯度检查。保留冻结 8+16 站和 mixed 臂作为盲检。

另需明确论文联动和物理独立坐标两个实验定义。`daily_labels.py:137–139` 只把原四维 `params` 乘上各臂乘数，`site.arjv` 保持原始 deck；因此 vc90/110 表示固定 ARJV 的 VCMAX 灵敏度。如果拟合沿论文参数流形，必须在每次 VCMAX 改变时重算 ARJV，并同步传给 C3 和边界网络。若开放 Jmax，建议把独立坐标写为正的 `Jmax25_ref` 与 `Vcmax25`，在固定 BRJV 下计算 `ARJV=Jmax25_ref/Vcmax25−25×BRJV`，保留直接独立的 ARJV 接口用于源核对。首轮 Jmax 的 ±10%（90/110）是探索设计，需独立 paired Teacher 数据。

## 2. 慢碳和生理参数

完整逐项机器可读条目见 `PARAMETER_MAP.csv`。表内 `__00014` 为 PFT14 后缀，Fortran 路径相对于 `fortran_source/ORCHIDEE`，Python 路径除 `jax_orchidee/` 外均相对于本目录。这里的扰动幅度为围绕源 deck 的候选局部实验，尚无新增参数实测校准区间。所有列均应保留单位、来源、可调域、实际有效值和扰动定义。

| 参数/源基值（冻结 56 站） | 物理行为与开放限制 | 首批扰动/观测 |
| --- | --- | --- |
| VCMAX, p3–p5 | 现四轴已显式从 `params` 进入 `compact_carbon.carbon_step` 196–213；影响下一日 canopy、资源分配、碳平衡。`daily_boundary.dawn` 66–84 接收生成的 vcmax、LAI、veget 等。p3 从半小时温度折叠入维护呼吸，p4 为随年龄变化的地上木质部分配起点，p5 为常数死亡。Fortran `stomate_vmax.f90::vmax` 317–355，`stomate_resp.f90::maint_respiration` 277–304，`stomate_alloc.f90::alloc` 620–627，`lpj_gap.f90::gap` 227–236、278–296。 | 补齐独立慢轴；GPP、分项 Ra、AGB/BGB，检查年龄权重及零 GPP 分支。 |
| ARJV/BRJV (-0.035) | `diffuco.f90::diffuco_trans_co2` 2462–2467 的 Jmax/Vcmax 温度回归。ARJV 已在 `compact_texture.initialize` 223、`daily_boundary.dawn` 66–84、`daily_canopy.evaluate` 114–132 的动态 site 输入；BRJV 在 `daily_canopy` 39 的物理 exchange template。未来 BRJV 可调时应保证 11–35°C 截断温区中比例为正，两种参数要用温度梯度及光响应来约束。 | Jmax25_ref 单独 ±10%；BRJV 暂固定，必要时围绕 -0.035 同时维持 Jmax25 不变做 ±10%。 |
| SLA、SLA_MIN/MAX (0.0153 m² gC⁻¹) | `stomate.f90::stomate_init` 8304 初始化 SLA，`stomate_npp.f90::npp_calc` 593–633 按叶龄计算/夹值；`stomate_lai.f90::setlai` 58–88 将叶碳转换为 LAI；`stomate_resp.f90` 325–361 维护呼吸使用 SLA。当前 `compact_carbon` 169、232、`feedback.canopy` 32–36 和 `carbon_pilot.fractions` 30–47 皆硬编码；`native_carbon_inputs` 62、81–102 admission 固定。三 key 同值是现物理缩约成立的条件。 | 三 key 同乘 0.9/1.1（0.01377/0.01683），维持既有常 SLA 分支；独立打开 SLA_MIN/MAX 需携带 `sla_age1`、`sla_calc` 并移植叶龄相关公式。叶碳、LAI、GPP 与叶呼吸。 |
| LEAFAGECRIT (730 d)，TAU_SAP (730 d)，TAU_FRUIT (90 d) | `stomate_turnover.f90::turn` 577–635：叶、细根、果共享叶龄风险，不能在原公式中声称存在独立树根周转常数；843–899 果另外按时常更新、四类 sap→heart 转换。`stomate_vmax.f90::vmax` 222–226、341–354 和 `stomate_data.f90::data` 574，同一叶龄临界值还决定四年龄类迁移和 Vcmax。`carbon_pilot.migrate/day` 51–109、`feedback.canopy` 32–36 写死 730/365/90。 | 各独立 0.9/1.1；叶根周转风险、各龄类、凋落物、木质与细根库存。若要独立根寿命，应作为有新依据的科学模型修订。 |
| LEAFLIFE_TAB (1.4 yr) | 实际不是上述叶根寿命。`stomate_season.f90::season` 1295–1342 中相关最大叶量/覆盖平滑在 `ok_dgvm` 内；1343–1352 的非 DGVM 路径直接更新最大叶量。当前运行分支无该轴的有效信号，日碳也没有对应状态。 | 暂冻结；仅 DGVM/对应历史状态显式支持后才实验。 |
| R0、S0 (0.35,0.35)，ALLOC_MAX (0.8)，DEMI_ALLOC (5 yr)，LAI_MAX (12)，MIN/MAX_LTOLSR (0.2/0.5)，F_FRUIT (0.025) | `stomate_alloc.f90::alloc` 623–627、651–743、755–817：光、水、氮限制作物分配；木质地上顺年龄；叶分配限幅和果份额。`carbon_pilot.fractions` 30–47 全为固定值。需保留 `ALLOC_MIN<=ALLOC_MAX<=1`、其他比例范围及分配总和，参数改变会影响活体碳→冠层→水分胁迫。 | 选 R0/S0 各独立 ±10%，ALLOC_MAX ±0.05 与 DEMI_ALLOC ±10% 独立，优先有叶/根/木质器官分配观测。LAI_MAX 仅在门限实际跨越时可辨识。 |
| ALLOC_AGR_ST (0.25)，ALLOC_AGR_PN (0.05) | 分割地上木质分配为主茎/支柱根/呼吸根，`stomate_alloc.f90::alloc` 808–817；这两个根池还参与 `diffuco.f90::diffuco_main` 532–582 年度通气。`carbon_pilot.fractions` 43–47 硬编码 0.7/0.25/0.05。 | 先独立 ±10%（0.225/0.275、0.045/0.055），约束非负且合计 ≤1，必要时用成对总投入和 stilt:pn 比例；根型 AGB 分项、通气/缺氧因子、年际 GPP。 |
| CM_ZERO_*、FRAC_GROWTHRESP (0.28)、TAX_MAX (0.8)，MAINT_RESP_MIN_VMAX (0.3)，MAINT_RESP_COEFF (1.4) | `stomate_data.f90::data` 162–178，`stomate_resp.f90::maint_respiration` 277–304、325–361，`stomate_npp.f90::npp_calc` 332–357、458–530。`feedback.RATES`、`compact_carbon.maintenance_parts` 160–172、`carbon_pilot.day` 64–78 写死。先将叶、细根、活木维护速率分组，避免与 C、组织库存和生长呼吸共线。心材零维护基值是结构约束。 | 叶 .00235、根 .00167、活木 .000119 的正乘数及 FRAC_GROWTHRESP 各 ±10%；若有独立 Ra 才进一步拆器官。增长呼吸耗去正分配，不能用任意碳偏置替代。 |
| MAINT_RESP_SLOPE_A/B (0/0), EXT_COEFF (0.5)，Z_NITROGEN (0.2 m)，TAU_HUM_WEEK (7 d)，TAU_TSOIL_MONTH/TAU_SOILHUM_MONTH/TAU_T2M_MONTH (20 d) | `stomate_data.f90` 162–164 把 C/B/A 映射为常数、线性、平方的长期温度系数。`stomate_resp.f90` 292–299 计算温度依赖，需要显式 t2m_longterm；`compact_carbon.fold` 127–154 目前省略 A/B。资源温湿记忆见 `stomate_alloc.f90` 665–700、`stomate_season.f90::season` 593–594、644–645、754–769 的日记忆更新；`compact_carbon.geometry_from_diaglev` 85–90、198–209 固定诊断权重和时常。EXT_COEFF 同时进入冠层、维护呼吸和资源光限制。 | 暂冻结 A/B（零基值不能作百分比扰动）；时常在可测温湿/资源观测下 ±10%，必须更新实际日记忆和起始历史；EXT_COEFF 要全路径同步。 |

## 3. 红树林盐潮和水力参数

| 参数/源基值 | 源过程与当前架构 | 首批扰动/观测 |
| --- | --- | --- |
| `CONTROL_SALINITY_MIN=0.5` | `diffuco.f90::diffuco_main` 445–465 将原 salinity 二次响应下截，`diffuco_trans_co2` 2839–2840 乘 GPP。`compact_texture.initialize` 204–207 只保存有效 `site.salt`，当前日模型 C3 和网络接收有效控制因子，原盐度参数未作为有效运行输入保留。 | 保留原 salinity map 值及 source clip，floor 0.45/0.55；先检查 unclipped/clipped 支持，只有进入 floor 的站有该参数局部灵敏度。原盐度是驱动，固定观测；不能把整个盐度响应和独立自由 GPP 校正都开放。 |
| `CONTROL_INUDATE_MIN=0.5` | `diffuco.f90::diffuco_main` 470–622 根据年首株体/根深/584 条潮位算缺氧的平均折减，`diffuco_trans_co2` 2839–2840。`daily_reduced.annual` 63–74 显式调用 `jax_orchidee/sechiba/diffuco.py::mangrove_control_inundation` 1558–1608；site.aeration 包含 floor，进入 C3 和 daily boundary via inundation。 | 0.45/0.55。选择有通气差异的训练站，观测根型、潮位和缺氧/GPP；初始年首重算，整年固定因子。 |
| `AGB_AGR_VEN_ALL_ST=200`, `AGB_AGR_VEN_ALL_PN=40` gC m⁻²；`H_AGR_MAX_ST=2`, `H_AGR_MAX_PN=0.4` m | `diffuco.f90::diffuco_main` 532–566 两类根的高度与可通气比例分别受限。`compact_texture.initialize` 228–231 已传入 site.aeration；年度 source 对生物量函数中有饱和和 tide-height 门限。 | 四轴分别 ±10%，优先 scale 两个生物量阈值或高度上限的独立方向；检查门限/饱和及 stilt、pn 共变，GPP 四指标不足以区分全部四轴。 |
| `WEIGHT_VEN_A/B=0.5/0.5`, `DEN_MAN=1000` | 论文脚本可写入，原 669 和实际 56 deck 确有这些值。实际 `diffuco_main` 534、566 用字面常数 `1000/1000` 和 `0.5/0.5`；JAX `aboveground_root_state/root_ventilation_fraction` 1483–1555 也固定。现路径只读前五个通气参数（`mangrove_control_inundation` 签名 1558–1566）。 | 当前不开放为可逆轴。若以后提出将根通气权重或立木密度实体化，需先独立审定公式和单位，一次改动在 Fortran/JAX 中显式验证。 |
| `HYDROL_HUMCSTE__00014=0.8 m⁻¹`（rprof=1.25 m） | `hydrol.f90::hydrol_var_init` 4097–4143 从 humcste 算根分布，`sechiba.f90::sechiba_main` 984–990、`stomate.f90::stomate_main` 2912 给出 rprof=1/humcste_use；`stomate_resp.f90::maint_respiration` 213–230 根呼吸土温权重；`diffuco.f90` 482–486 根淹水权重；`hydrol.f90` 1219–1223 根系导水修正。当前 `compact_texture.initialize` 196–203/227 获得源根分布和 rprof，但 `build_config` 45–67 的 root_k 用固定 0.8，`compact_carbon.geometry_from_diaglev` 85–90 也固定 0.8；`native_carbon_inputs` admission 固定。 | 单一 humcste 0.72/0.88，须一次更新根剖面、日碳根呼吸、HYDROL 导水、年度通气和网络输入，再做方向差分，不能只改 rprof。需要根深/分层水分、蒸腾和 BGB。 |
| `PERCENT_THROUGHFALL_PFT__00014=30`, `SECHIBA_QSINT=0.1` | `hydrol.f90::hydrol_canop` 4992–5117 林冠截留/降水分配；`compact_texture.initialize` 215–216 和 `compact_water.interception` 92–102 显式保留，日边界仅含 LAI 等冠层量、无这两个直接参数通道。 | throughfall 27/33%，QSINT 0.09/0.11；需独立事件湿润/蒸发与水分胁迫 Teacher 重新标注。 |
| `CWRR_KS`, `CWRR_N_VANGENUCHTEN`, `CWRR_A_VANGENUCHTEN`, `VWC_RESIDUAL/SAT/FC/WP`, `WETNESS_TRANSPIR_MAX` | `hydrol.f90::hydrol_init` 2036–2211 选 USDA 表、读取实际配置并做范围检查；`hydrol_main` 调用水通量与 soil-moisture/stress 路径。当前 `compact_texture` 45–105 用材质 `njsc` 和硬编码 `hy.USDA_*` 表，日边界无显式 texture、水力常数或土层参数条件，初始 `initial_vector` 仅记忆前态剖面。`jax_orchidee/sechiba/hydrol.py::hydrol_soil_parameters_from_run_def` 275 可从 deck 形成完整表。 | 首轮用保持纹理的正 KS 乘数 ±10%，再尝试受约束的田间容量/饱和度、vg 参数，使用观测土壤水分、蒸散、径流、地下水。有些土质 mcr=mcw，须允许等号并保证 0≤mcr≤mcw≤mcf≤mcs≤1 且 mcr<mcs、n>1、alpha>0、KS>0、0<WETNESS_TRANSPIR_MAX≤1，不能随意独立改全部土壤阈值。 |

以上土壤表在 56 个实际 materialized deck 中每个纹理的数值一致，不构成同纹理参数实验。对当前代码允许的纹理 1–4，`CWRR_KS` 分别 7128、3501.6、1060.8、108（Fortran deck 单位 mm/day），`CWRR_N_VANGENUCHTEN` 为 2.68/2.28/1.89/1.41，`CWRR_A_VANGENUCHTEN` 为 0.0145/0.0124/0.0075/0.002（mm⁻¹），`VWC_SAT` 0.43/0.41/0.41/0.45，`VWC_FC` 0.0493/0.071/0.1218/0.2402，`VWC_WP` 0.045/0.057/0.0657/0.1039，`VWC_RESIDUAL` 0.045/0.057/0.065/0.067。其他纹理数值存在于 actual deck，但当前计算图仅对已经 admission 的纹理开放；本清单未读取科学数据确定站点实际纹理分布。参考 `parameter_statistics.json` 每个纹理索引的 n、unique 和范围。

原始 669 `run.def` 的 `TIDES=y` 与 56 实际 `used_run.def` 的 `TIDES=FALSE` 相异，二者均 `READ_TIDE=TRUE`，证明需要选择有效运行域。`READ_TIDE` 保留 DIFFUCO 根淹水折减，HYDROL 潮汐水边界在该混合域不启用。`STOMATE_OK_DGVM=FALSE`、`LPJ_GAP_CONST_MORT=TRUE`、`FIRE_DISABLE=y`、`PREF_SOIL_VEG=4`、`OK_LAIDEV=FALSE`、`PHENO_TYPE=1` 亦由 56 deck 确认。`compact_texture.check_domain` 115–164 对冻结、泥炭、水位等特殊过程另有约束。实际 deck 包含固定的源常数，原始 deck 未写某些键时由有效 materialization 补齐，不能从原始文件空缺推断为零。改变开关、DGVM、火、土壤结构、冻结、潮水水位等须扩展相应物理路径和输入/状态域后重新评估，不属于当前连续参数反演。

## 4. 建议预留的可微接口与训练合同

1. 使用一个命名物理参数 PyTree/清单（各 PFT、站点或全局层级、单位、允许变换、元数据版本），保留原四轴兼容包装。正值用 log 尺度，严格比例用 logistic/有约束区间、器官分配用总份额与条件比例、mortality 用正时常，soil 用有序水分阈值和正水力系数。记录固定/未知与受约束依赖，例如 ARJV 的两种实验坐标；不要用给四维向量追加许多未连上过程的条目。
2. 明确区分经参数化的慢碳状态（12 碳库、年龄、4 叶龄组、温湿记忆、LAI、vcmax、veget）和显式快边界参数。当前 `daily_reduced.scan` 125–140 校验四维，`compact_carbon.carbon_step` 183–232 仍有一批固定常量，`native_carbon_inputs.validate_deck` 81–102 确认这些假设。新参数应在 Teacher full path（`jax_orchidee/stomate/parameters.py::load_paper_case_stomate_parameter_bundle` 757–880、`jax_orchidee/sechiba/hydrol.py` 275）和缩约路径的同一入口有效。逐过程做零改变控制、局部双边差分和 AD 一致性，特别标记 clipping、零 GPP、年龄阈值、年度门限、死亡和储备耗尽。
3. 在日边界网络中保留当前 dawn 物理接口并扩展显式站点快过程特征，如有效 USDA/水力性质、humcste、throughfall、interception_capacity、有效盐度/潮汐通气量、物理 C3 温度响应参数。在 `daily_boundary.initialize` 101–121 中当前输入固定 8 个 plant 特征、47 个初态特征，不能只在 site 增加一个 unused 值。优先传入对快边界真正有因果影响的参数、转换后的物理量及值域，并检查归一化尺度；`daily_reduced.advance` 106–125 需使用运行时实际值，天气编码仍可跨参数缓存。每一步的 h/q 使用前一半小时、growth/温湿使用当前 HYDROL end，保持 C3→日碳时序。
4. 参数只作用于慢显式碳时，第一步可冻结网络评估差分：若 LAI、vcmax、veget、年度 inundation 的变化在已有输入支持内且 Teacher 边界、GPP、Ra 和库存的各方向梯度与误差合格，可以沿用旧权重。若新增参数直接作用于水力、热/冠层交换或在旧网络输入中不可辨识，或者轨迹穿越原训练域和 threshold，先补 Teacher 正负 paired 标签及显式上下文再训练/微调，使用自由运行多日和年度反馈损失。只拟合原参数流形上的自然站间共变会让网络把生理变化吸收为站点差异。
5. 重启窗口应保留原始状态及参数来源。固定 1962 年末 restart 的局部参数反演，解释为对真实历史初态的未来条件灵敏度；`compact_carbon.from_native_packet` 93–114 读取原 lai、vcmax、height、温湿记忆，历史 ARJV 也来自 deck。VCMAX 首日仍使用历史 vcmax，年度通气用上年生物量。SLA 改变若立即重构 LAI，须同时重构对应维护呼吸、veget、冠层状态和所有 admission，且写明是干预后的初态约定。若参数作用于重启历史（碳库、叶龄、土水根剖面、土热、初始化记忆等）且目标是长期或平衡反演，应为每个配对参数重新有 provenance 的 spin-up，或联估有物理约束的初态；不能把旧 restart 当作已平衡于新参数。水力常数改变还要检查初始水量与新孔隙容量的可行性。
6. 使用额外可观测约束分批开放：光/温度响应识别 Vcmax/Jmax；LAI 与叶碳、木/根分量和年龄/凋落量约束 SLA、周转、分配；自养呼吸与温度区分维护/生长；盐度、潮位、根型、高度和水分约束通气；土壤水分剖面、ET 和径流约束水力。仅 GPP、NPP、AGB、BGB 四项年度量可能让多轴响应高度相关，先看加权观测 Jacobian、奇异值和后验相关再增加自由度。完整 Teacher 的响应秩、混合导数准确度和实际观测可辨识性仍需后续实验。

## 5. 可复算范围和边界

```powershell
conda run -n ORCJAX python -B research/monthly_coarse_graining/parameter_inventory.py --root E:/ORCHIDEE-MAN-JAX --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/parameters
```

环境检查为 `C:\Users\admin\.conda\envs\ORCJAX\python.exe`，导入路径指向上述研究 checkout。清单生成仅读取已存在的参数表、原始 deck、冻结组的原始参数 admission metadata 和当前扰动定义的 Python 字面量。真实 deck 值有别于模板 `run.def.vn`，例如模板 ARJV=2.59、VCMAX=50；本文以真实材料化的运行参数为准。新增局部 ± 扰动只是源参数存在及物理约束基础上的研究试验计划，尚未跑过任何模型、重启或训练。
