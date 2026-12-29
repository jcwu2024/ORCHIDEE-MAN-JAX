# 越冬研究复算与源码依据

[范围及结论](README.md) · [事前确定的过程、构造与门限](../global_validation/DOMAIN_TESTS.md) · [历史范围](../global_validation/DOMAIN.md)

## 固定条件

工作树为 `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/compact-physics`，分支 `research/compact-physics`。从 `99dea913571b966aacb1ba9c1d3f41c49633a813` 继续。历史候选 `587ed91e1e3888084a01248ade731e8d891fc49c` 及已有教师不变。所有本轮执行记录的 `jax_orchidee` 树为 `6219279e75803ed1d36847771e56e18689a55001`，`research/monthly_coarse_graining` 树为 `ccbc734ca4a3db133e661319df600a8e60f1081a`。图索引覆盖主检出的一部分，有未解析的调用，研究树与 Fortran 以实际文件核对。

- [输入](forcing.py)读取已有 `20261228-compact-669/deploy/kit-01` 的人口摘要 `9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4`、对应训练组配置和原始物理输入。重验真实配置路径替换、强迫列、原文件与选列摘要、初态、潮位、盐度、网格、逐年 CO₂ 和逐步气象。未用封存目标。年度输入哈希详各 `results/<label>/run.json` 的 `input.weather`，年首 14 项单列摘要仅后续执行新增。
- 时钟 `date0=715765`，noleap，1961 年冷启动、空植被、无模型重启文件。每半小时区间 `(k−1,k]`，k 从 1 开始。一个模型年 17520 步。年界 k17520 是第一个年末，17521 是次年首个水热步，17568 是首日日末。首步风速、日末碳更新、年度重建使用原时钟。1961 首日后 13 个 28 日块到达年末。以后 Compact 可从元旦开始整块积分，完整 JAX 单独走年度首日再做 13 块。两边只按真实 k 和日末比较。
- 矿质土块 4、2 m、单点满面积 PFT14。下表参数顺序为 VCMAX25（µmol CO₂ m⁻² s⁻¹）、MAINT_RESP_SLOPE_C（K⁻¹）、ALLOC_MIN、RESIDENCE_TIME（年）、ARJV。扩展挑战只将 249.0-113.0 的第一项乘 1.1，执行值 61.53125000000001，ARJV 不动。没有重新寻优。

|站点|USDA|VCMAX25|呼吸斜率|最小分配|停留时间|ARJV|
|---|---:|---:|---:|---:|---:|---:|
|141.0-075.0|5|65.811563|0.0069761|0.3901937|6.0595813|2.39448981974|
|249.0-113.0|3|55.9375|0.03125|0.1096285|66.3541667|2.66270949721|
|249.0-115.0|3|56.4088399|0.0001384|0.3734711|99.8912457|2.64777178856|
|319.0-057.0|3|69.8349644|0.0019037|0.3980902|97.9182736|2.30694746155|
|329.0-053.0|3|66.5687755|0.0032836|0.2932419|51.2748755|2.37720579016|

核定的过程配置见每份 `input.flags`、`effective`、`executed` 和[原配置行号](../global_validation/DOMAIN_TESTS.md)。开显式雪、热学和水文冻结、热力学水文冰、OK_LEAK、温度扩散有机碳修正、动态根权。关 OK_PC、NEW_WATSTRESS、水文 refSOC 和源 CHECK_CWRR。独立收支照查。没有活动泥炭、潮汐水文、强制地下水或非生物区积雪。保留盐度及潮位参与的淹水限制。逐站核对 `decks.zip` 内上述五份与各次执行摘要一致的配置，第 43、1870、1888–1891、1895、2200 行均为 ALB_BG_MODIS 开、显式雪开、PFT14 的 LAIdev 关、OK_LEAK 开、OK_PC 关、OK_SNOWFACT 与 ROUGH_DYN 同开。动态粗糙度使静态雪因子分支不生效。OK_LEAK 令长期湿度有效，即使 OK_WETDIAGLONG 原值为关。

## 一条物理路径

[冬季入口](run.py) 在计算节点调用 [column.run](column.py)、[phase_scan.first / integrate / advance](../phase_scan.py)。研究状态为 [activity.State](../activity.py)，逐日驱动为 `activity.Days`，全年使用相同的区间函数。只在历史重放中走旧的三项 `Phase` 接口，不把它升级成正在运行的新版状态。生产的旧域检查、全程回退、教师入口都未替换。新增路径独立存原始气象预警、日最低温命中区间、年界拒绝及实际过程证据。预计出界、缺状态、年界实雪或原收支不平都不能由两种模型拼成一站。

实现分别在 `1685d588`（活动层和根型）、`d4772666`（显式雪）、`c677cdd9`（日内恢复），完整雪驱动读取及本轮物理固定点为 `e6a3cd2c3a18158cfd6b92e546327f14839e2a58`。后续执行及读表版本的五个文件与此点一致。在注册研究检出查 `git diff --exit-code e6a3cd2c HEAD -- research/compact_physics/activity.py research/compact_physics/phase_scan.py research/compact_physics/snow.py research/compact_physics/transition.py research/compact_physics/global_validation/drivers.py`。具体臂仍以自己的执行 SHA 为准，尤其不能把早期预检当作接雪后的轨迹。

下表 F 的基准为 `fortran_source/ORCHIDEE`，默认 `src_sechiba`，活动层在 `src_stomate`，常量在 `src_parameters`。J 默认 `jax_orchidee/sechiba`。M 表示 `research/monthly_coarse_graining`。脚本不改变这些文件。独立完整 JAX 也会经过共同内核，局部源码复算用于降低共同实现错误的风险。本轮没有新跑 Fortran。

|时序|源依据与实现|必须区分的读写|
|---|---|---|
|天气|F `src_driver/readdim2.f90::forcing_read_interpol` 1424–1446、1542–1556。[forcing.transpose / repeat_cold](forcing.py)，[radiation.new_year](radiation.py)|两种构造都把本站 1962 天气第 61–84 个六小时记录放入 1961 年末六天。`repeat` 再把 1962 第 81–92 个记录放入同年首三天，原位置不删。各移入、移出段降水均为零。年初插值以前值取首日第 4 个记录。T、Q 各 12 步对源复核，不覆盖其他字段的物理合理性。|
|活动层|F `thermosoil_main` 1031–1032、`sechiba_main` 1115、1198–1203，`stomate_soilcarbon.f90::soilcarbon_leak` 1166–1172、`altcalc_DOC` 2477–2576，`stomate_io.f90::readstart / writerestart` 1227–1241、2822–2828。复用 J `stomate/soilcarbon_kernels.py::altcalc_doc` 496–597，核 `jax_orchidee/coupled.py` 1151–1258|新 PTN 的 32 层与两槽进入活动层。保存深度和索引、最大深度及历史值。同年恢复全部，年度只由公共 altmax 初始化私有量。用 IOIPSL 的 `(month−1)×30+day`，源 dayno=2 为 k48–95，每年平移 17520，不移到元旦首步。|
|年初根型|F `hydrol_var_init` 4097–4143、`hydrol_init` 2617–2619、3040–3064、`hydrol_finalize` 1727–1748。J `hydrol.py::hydrol_nroot_from_humcste` 2285–2357，driver `orchestration.py` 3221–3262、3669–3710、13351–13413|正深度依 `znh < altmax` 裁根并按源求权。满深与预置值核差 <1e−12，零深遵从源非归一分支。年初始化只重建根几何，保留上一时刻 US、HUMREL、总水、液水、截留、限制项、qsurf、热递推和长期湿度。按当年气压重建所需热学量，重算淹水控制和季节初调。|
|水文冰与液水|F `thermosoil_diaglev` 3503–3511，`hydrol_var_init` 4065–4070、`hydrol_calculate_temp_hydro` 9597–9662、`hydrol_soil_froz` 8332–8460、`hydrol_soil` 5673–5684、6316–6328、6884–6897、7165–7174。J `hydrol.py` 1971–2224、10922–10935、11253–11357|取旧 PTN 转 11 个水文温度。显式雪在土壤上方，不给水层插值加雪厚。入口总水参与计算，低于残余水+1e−8 用线性分支，否则按 van Genuchten。局地冰比例乘 11 层厚度加权冰均值及前 10 层饱和度均值的平方。由**入口比例与主求解后的总水**写液水。刷新比例用于辅助求解，不覆盖主液水。下一步重新算入口比例。|
|供水|F `hydrol_soil` 5898–5918、6473–6534、6584–6602、6665–6712、6734–6739，`hydrol` 8682–8721、8758–8773、9066，J `hydrol.py` 7312–7342、7438、7515–7619。[transition.solve](../transition.py)|入口 HUMREL 与 qsurf 参与交换，入口 US 归一后分配实际蒸腾。新液水沿相邻面积分，更新动态根层、US、HUMREL 供下步，vegstress 参与本日碳更新。层权本身不能当通量。土块实际扣款和下步格点 AE 分开记录。|
|根层失活、截留|F `hydrol_var_init` 4113–4136、`hydrol_soil` 6597–6601，`hydrol_canop` 5048–5059、5078–5082、5112。J `hydrol.py::hydrol_canop_interception` 8787–8861。[access_check](access_check.py)|树木根权为零的节点在常规更新时仍为零。若所有候选湿度都为零则保留原权重，供水可为零。对前一年末掩膜只在液水读取处做一次反例。截留先扣湿叶蒸发、再收雨，限上界，逐步余额和负库存分别列。|
|光合日量与叶龄|F `diffuco_trans_co2` 2897、`src_stomate/stomate.f90::stomate_main` 3022–3031、3208，`stomate_vmax.f90::vmax` 130–131、341–354、`stomate_turnover.f90::turn` 581–610，`constantes_var.f90` 1422–1432。J `stomate/carbon_kernels.py::vmax_step` 8035–8060。M `compact_carbon.py::fold` 127–157、`bridge_cold_audit.py::packet_fields` 128|半小时 GPP 已含步长，满面积下可按步求和，按日值再验。固定 249.0-113.0 的 `used_run.def` 1556、1888、2405、2653，叶龄临界 730 日，LAIdev 关，SLA 0.0153，DGVM 关。[leaf_check](leaf_check.py) 只读日末迁移后的四组，不冒充 365 日周转门的前态。|
|热学|F `thermosoil_main` 893–913、995–1050，`thermosoil_getdiff` 2714–2788、2802–2831，`thermosoil_wlupdate` 3648–3672。J `thermosoil.py` 1672–1707、1771–1921、2369–2452、3100–3320，`driver/restart_state.py` 165–183、192–273|按旧温 >274.15 K 更新 30 日记忆。用新 PTN 算热学分数，含端区间 [272.15,274.15] K 的前 11 层有附加热容。热容使用实际总水等源量，不用水文冰替代。保留无面积裸土槽、PFT14 槽和两组递推系数。|
|雪前交换|F `sechiba_main` 997–1019、1049–1128，`diffuco_aero` 1060–1064、`diffuco_snow` 1216–1274、`diffuco_comb` 3135–3183、3235–3266，`enerbil_flux` 1553–1604。J `diffuco.py` 4221、4310–4416、4970–5024，`enerbil.py` 1455–1604。见 [snow.exchange](../snow.py)|入口雪盖参与 vbeta1，超饱和按 qair > qsatt 分露霜。源 vbeta 最终由 vbeta4、vbeta2、vbeta3 相加，vbeta1 单列。M `compact_exchange.py` 228–244 的气动雪量占位仅限上述动态粗糙度配置，不能外推至静态雪因子生效的配置。按本步入端的模拟雪盖求能量，保留雨热、限温前解、pgflux 和温度校正。显式雪没有第二次非显式融合。|
|显式雪与消融|F `hydrol_main` 1182–1196，`explicitsnow_main` 206–254、257–402、477–516，`explicitsnow.f90` 731–748、1209–1210、1333–1357、1443–1524、1682–1690。J `hydrol.py::hydrol_explicit_snow_step` 4297–4512 及 5413–5530|复用三层积雪、重排、压实、热传导、融化再冻、粒径、雪龄。扣限后升华，不足部分扣土。进入土柱的是穿透雨加总融出，不能再加层内相变。雪土边界温度首步从零起，随后取顶层温度。J 对未给的 soilflxresid 零起后传递（driver 3743–3748），F `sechiba` 324、2661、1062 及 `explicitsnow` 1339 不能保证历史内存开局相同。|
|雪后热反馈|F `condveg_main` 399–421、`condveg_frac_snow` 858–898、`thermosoil` 654–657、1024、1128、1633–1726、1804–1834、2442–2460，`qsat_moisture.f90::snow3lheat_1d` 803–826。J `condveg.py` 276–325、958 起，`thermosoil.py` 2927–2978、3186–3263、3644–3656|本步新雪厚、覆盖和未限温解进土温递推，再按出步雪况限格点地温。保留未限温解作下步储热基准，限后皮温、雪盖、反照率、粗糙度和土热通量进下步。雪融潜热为 2.8345e6−2.5008e6 J/kg，土热用 333600 J/kg。|
|活碳与生物量|F `constantes_var.f90` 196–208，`stomate_lpj.f90::StomateLpj` 2210–2246。J `stomate/modelout.py` 333–364、`research/monthly_coarse_graining/carbon_pilot.py` 113–115，日平均水分胁迫 `compact_carbon.py` 148–157、197、236|年末 12 个碳库单位 gC/m²。AGB 为叶、地上边材心材及四项地上扩展木质库之和 ×0.02，BGB 为地下边材心材和根之和 ×0.02，均为 Mg 干物质/ha。果实和储备只入活碳。年增长为相邻年末差，净增为 2010 年末减 1961 年末，均不把建群库存当增长。|

**雪与植物过程的边界。** F `diffuco_main` 668–671 先求光合，709–710 再调 `diffuco_comb`，3235–3242 在过饱和时置 vbeta3 与交换阶段的 humrel 为零。J `diffuco.py` 5001–5011，M `compact_exchange.py` 187–203，GPP 来自前者，vbeta3 来自后者。本次 `humrel` 记录的是入步水文供水，不能认作组合后的读数。329 的 qair 和 qsatt 只在 Compact 逐步记录，完整 JAX 只核共同结果。

F `sechiba_main` 1197–1203、`slowproc_main` 976、989–994、`stomate_main` 3201–3233、3384–3398 的当步雪量和层厚，J `driver/orchestration.py` 6562–6565、`stomate/entry.py::stomate_snow_entry_source` 766–789，按出步雪态交接。F `stomate_accu_r1d` 9354–9361 逐步加 field × 1800，日末除 86400，4968–4970 清空。直接传入的步降雪和雪库存各取均值，水账另外求降雪和。F `soilcarbon_leak` 1042–1048、1166–1172、1321–1323 的雪几何与活动层调用分开。`phase_scan.py` 77、M `compact_carbon.py` 51–56、127–154 给活体碳的是 GPP、气温、生长水分、土温与土壤湿度。没有把雪几何、整套分层土碳和 DOC 接入这段精简日更新。[日内雪复算](surface_check.py) 对读出的三层厚度、密度和总量先核质量和时钟，再按上面的方法重建应传的日量。年末活动层测到一致不等于地下碳过程已验证。

## 比较和恢复

1. [Compact](column.py) 和[原生参照](native.py) 各自从真实初态启动。开观测与不开观测重放同一块，比较公共日量、统计、边界和末态。Compact 落盘重新读回再比较跟踪字段，原生对比日量与块末完整状态摘要，原生年度另验首日。两者不共享动态状态。冷起首日没有双份半小时观测。雪中断点用 [midday.py](midday.py) 保存已发生的日内强迫、全部快状态和雪层、液冰、活动层、植物慢态及源时钟，从下一步补至日末，只日结一次。未证带雪年度首调，[activity.annual](../activity.py) 保留硬拒绝。
2. [后续 50 年](after.py) 对原 Compact 数字包校验值、时钟和条件，先重演首日及前缀最后 28 日，逐位通过后用自己的前缀末态延长。各年元旦独立重演公共量与长扫对比。对续跑中 1991、1995、2009 末，读盘口和内存口各推下一块后逐位比较。Windows 同源短波整链另有 1961、1962、1990、1995、2009 末控制。[完整 JAX 延长](chain.py) 只取自身全状态，详第 5 项。
3. 独立检查时钟、非有限、开关、守恒。原水账每步 <1e−8 mm，能量 <1e−7 W/m²，日 NPP 和活碳残差各 <1e−8 gC/m²。观测窗另以水库变化、实际层取水、降水、径流、排水与大气通量重算，带雪分开核升华和耗尽。热量逐阶段检验不代表雪土总焓闭合。十列日量绝差 ≤1e−8，零 GPP 日和符号相同。状态、半小时量按原单位绝差 ≤1e−8 + 1e−10 × |完整参照|，离散量相同。没有把储热增量 J/m² 除以 1800 再给它判合格。增长和方向单列。观测零变化和重启要求同程序同平台公共值逐位相同。旧新实现不逐位、平台差异、原拒绝均保留。没有从改天气的输出推断原天气的 Fortran 年均达标。
4. [离线层水](layer_check.py)、[相变](phase_check.py) 和[雪热](snow_check.py) 从观测值复算。只改一次读法的反例均保持其余操作数不动，不产生反事实轨迹。`is_under_mcr` 未逐步采集，不据此假定无条件可供水。完整 JAX 没有同型入口冰、热学分数、附加热容和雪温递推系数，只在观测交集评分。更改历史 altmax 的[同前态试验](roots.py)单独存，不接长期链。
5. [完整 JAX 年链](chain.py) 仅为 249 的六天构造。校验首步、首日布局及 1961 末 373 个原生数值叶。复原后 1962 年首日、两块 28 日逐日十列及三份完整状态摘要必须与旧自主积分相同。1963 第 2–29 日独立编译再比一次。仅复用静态编译元数据，每年检查动态时钟、气象、参数与派发。每年 13 个末包摘要，年末写出、解码并重算摘要，连续积分沿自身内存包前进。年度读盘核验并不等于 50 年双程重跑。以 `complete_50` 与 `through` 判断长度，不能只看作业退出或 `finished`。原生 422 日前缀与 Compact 初次比较共 421 日，余下一天在延长中核。
6. [同日和年界供水](access_check.py) 从上述各自保存的状态读出。对 249.0-115.0 新年五个完整日从 k17520、17760 两端以真实节点厚度积分总水，加实际土蒸发、分层取水、径流及排水，减进入土柱的水，另以日 GPP、NPP、建群、死亡和周转核五日活碳变化。完整 JAX 的无雪窗缺原名雨雪列，核两端输入指纹，雨雪时钟据 Compact 记录，落地水各查各自。不同年份对 249.0-113.0 只把上年末根权为零且新年首日末为正的节点计入新增组，分子为这些节点的 US 之和，分母为同次出口 HUMREL。供水 >1e−8 才计比例。对两模型分别核节点集合、供水、超过一半与否，五组不当作五个站。
7. [独立年链配对](paired.py) 同时保留计算节点与读表端的结果。Linux NumPy 2.2.6 两次一次性审核一致，Windows NumPy 2.4.6 在一次性合计 18250 日 GPP、NPP 时各比原值多 1 ULP，即 4.54747×10⁻¹³、1.13687×10⁻¹³ gC/m²。保留原 `chain.check` 报错及 `transfer.one_call_exact=false`。文件摘要、50 份逐年审计均一致，附加 8192 行分段归约复得所有原合计。它只说明合计对归约方式敏感，不能据此解释状态差。

## 运行凭据与复算

输出根 `E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261229-winter-carry`。执行为探索1000 单核进程 CPU x64，Linux x86_64、Python 3.11.15、JAX 与 jaxlib 0.10.1、NumPy 2.2.6。启动器 SHA256 `8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524`。宿主、进程时钟、环境、编译、实执行、内存及文件指纹在各自的 `run.json`。工作目录为 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime` 下与检出同名的 `outputs/research/<名>`。查各次 `site` 及 01–08 分段登记的完整命令与队列。下面为已用版本的恢复说明，不是新的派发许可。

|阶段|执行绑定和必要依赖|
|---|---|
|原始研究窗与首个完整 JAX 对照|`compact-winter-99dea913`，历史执行按 [RECORDS.json](RECORDS.json) 的每条 SHA。保留 `320bd8b3` 的原生 `study-full-cross` 和 `e6a3cd2c` 的显式雪统一核。|
|续期、气象及同前态|`compact-thaw-99dea913`，`b02413aa` 的 [follow.sh](follow.sh) 和 `45823eaa` 的 [sensitivity.sh](sensitivity.sh)。依赖第一目录的有签收原始年窗和完整 JAX 包。|
|独立六天年链|`7733f32ebe42b3f90a3781d2b681dec958edee70` 的 [chain.sh](chain.sh)，执行目录 `anchor-01`，凭据 [ANCHOR.json](ANCHOR.json)。依赖 `study-full-cross` 的源时钟、冷起、日量、首年末和摘要。|
|分层、热学和相变|离线工具 `6cc740244aed91c06deae80ec8042d3ea750126a`。保留原生年首、年末及各自的数字包。Windows 的历史年包限既有项目根，先验角色、站号、年份、布局和指纹再读取，不接受外部任意重启包。|
|年链比较与额外核证|配对 `729c15dd`，叶龄与气象 `1adf1d5a`，年初供水 `de15a07c`。均为只读表，未更新集群物理版本。|
|暖站追加对照|执行 `6cc74024` 的 [warm.sh](warm.sh)，复用 `column-warm`，由两进程独立做完整 JAX 与旧 Phase 重放，各有独立 read。作业及摘要见 [WARM.json](WARM.json)。[同平台与跨平台](warm_check.py) 核共同前 421 天、共同 1536 步和各自可比字段。两份研究参照对应的原始结果均保留。|
|追加只读复算|[surface_check.py](surface_check.py) 和暖站绑定 `49f649dcd927fb3abe57f6a511fa9af54df0189d`。旧新 Compact 同驱动、短波替换、不同平台完整 JAX 土热通量分开报告。替换短波的实验只用于敏感性判断。|

本机只读核验，从工作树根使用既有 ORCJAX。无 `--write` 不生成输出。各命令输出应与原报告散列一致。重出报告需显式给新的同类编号，已有目录会拒绝。不要用这些命令启动模型。

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:JAX_ENABLE_X64 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:ORCHIDEE_REPO_ROOT = 'E:/ORCHIDEE-MAN-JAX'
$env:ORCHIDEE_DATA_ROOT = 'E:/ORCHIDEE-MAN-JAX/data'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$p = 'E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics'
conda run -n ORCJAX python -B -m research.compact_physics.winter.review "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.phase_check "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.layer_check "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.snow_check "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.paired "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.leaf_check "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.radiation "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.access_check "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.warm_check "$p"
conda run -n ORCJAX python -B -m research.compact_physics.winter.surface_check "$p"
```

`review-01` 的原始报告固定为 `9a77fa1fac35e57274517bdffeac9ddb77e28a9c3dd4259a6ecbd9c57cc87d4c`，包含后加对照以前的 39 份记录，8 次失败完整保留。窗口表中 `observed_checks` 只针对相应行的观测交集。`yearly.tsv` 的 `paired` 指该次复盘可用的年链，后加的独立六天结果另存，不改历史报告。所有研究回执保留 `release=false`。

## 退出点和归档核验

2026-12-29。计算节点执行到 `6cc74024`，后续只读工具到 `49f649dc`，本地五组轻量测试共 94 项通过，Ruff 检查通过。命令如下，均在本工作树使用上面的单线程 CPU 环境，无站点积分。

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONPATH = (Get-Location).Path
$env:RAYON_NUM_THREADS = '1'
$f = 'research/compact_physics'
conda run -n ORCJAX ruff check --no-cache "$f/snow.py" "$f/activity.py" "$f/phase_scan.py" "$f/transition.py" "$f/global_validation/drivers.py" "$f/winter" tests/test_compact_winter.py
conda run -n ORCJAX python -B -m pytest -q -p no:cacheprovider -W "ignore:Unknown config option:pytest.PytestConfigWarning" tests/test_compact_winter.py tests/test_unified_compact.py tests/test_compact_physics.py tests/test_compact_global_domain.py tests/test_compact_snow_budget.py
```

`runs.tsv` 绑定 42 条实际运行记录，34 个独立签收，8 条原失败。所有 42 份运行摘要与两个集群目录退出时的记录一致。每次单独核执行版本、原始配额、容量、数字包、运行结果及其回执或失败原因。`jobs.tsv` 只取 7 个顶层分配，各自保留执行状态和日志。总归档 171785004 字节，含完整性清单共 687 文件、55 子目录。目录索引为输出根的 `README.md`。本次只读命令依赖已归档的历史包和当前项目数据，并非只克隆代码就能复算。以下代码只核对本批文件完整性，不改变科学判定。

```powershell
$q = 'E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261229-winter-carry'
$list = Join-Path $q 'SHA256SUMS'
$pin = 'f2dc95d55de1da5aa64a1de8215a14caa818e45030001cb1c859eb2d7374869b'
if ((Get-FileHash -LiteralPath $list -Algorithm SHA256).Hash -ne $pin) { throw 'manifest' }
$seen = @{}
foreach ($line in Get-Content -LiteralPath $list -Encoding UTF8) {
    if ($line -cnotmatch '^([0-9a-f]{64})  (.+)$') { throw 'format' }
    $key = $Matches[2]
    $hash = $Matches[1]
    $file = Join-Path $q $key
    if ($seen.ContainsKey($key) -or (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $hash) { throw $key }
    $seen.Add($key, $true)
}
if ($seen.Count -ne 686 -or @(Get-ChildItem -LiteralPath $q -Recurse -File -Force).Count -ne 687) { throw 'inventory' }
Write-Output "Verified $($seen.Count) files plus pinned manifest"
```
