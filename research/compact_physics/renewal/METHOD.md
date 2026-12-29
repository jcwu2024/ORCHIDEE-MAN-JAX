# 边界 95 站的统一物理核验方法

从 `7ad17f81` 独立推进，旧候选 `587ed91e`、既有 669 站判定和教师不变。物理改动可从 `3bee8149` 复核，半小时观测与叶碳续算入口见 [campaign.py](campaign.py)、[witness.py](witness.py) 和 [continuation.py](continuation.py)。实际执行身份按各批的票据、作业回读和站点回执。复核目录为项目 `outputs/research/compact-physics/20261229-candidate-95`。本批不签发教师。

## 统一入口与过程来源

- [phase_scan.advance](../phase_scan.py) 用同一份 [activity.State](../activity.py) 持有整柱、液水、辅助冻结比例、活动层和三层雪。按原气象供给每小时两步，逐日 48 步后更新植被。1961 首日走空碳库和一次建群。每年 365 天，首步 k=1，年末 k=17520×年序号，50 年合计 876000 步。首日末和年末独立记账。取水、供水、雪和土壤水热时序及论文开关沿用 [冬季方法](../winter/METHOD.md)。
- 只在论文规定的 PFT14 固定占地、非 DGVM 路径验证。Fortran 源目录为 `fortran_source/ORCHIDEE`。依 `src_sechiba/diffuco.f90:2346–2347` 的 diffuco_trans_co2，在 OK_LAIdev 关闭且 LAI ≤ 0.01 时逐步检查真实 GPP 是否为零。一般日继续保留已验证的有符号 GPP。按 `src_stomate/stomate_lpj.f90` 的 StomateLpj（949、1118、1237、1260、1556）处理时序。prescribe 仅在首调且无重启才建群（stomate_prescribe.f90:257–285、333–346）。死亡、失叶、瞬时覆盖为零与失去占地是不同条件。
- [decline.py](../decline.py) 调用完整 JAX 的 npp_closed_update、npp_leaf_age_sla_age_update、turnover_leaf_age_fall、turnover_tree_fruit_and_sapwood、vmax_step。stomate_npp.f90 的 npp_calc 383–386、499–531、544–588 按负库存补记并同时冲减维持呼吸。lpj_gap.f90 的 gap 229–246 取固定驻留时间死亡。stomate_turnover.f90 的 turn 602–658、841–925 先按叶龄顺序更新，再计木质等周转。stomate_vmax.f90 的 vmax 197–310、341–354 归一叶级比例。微正叶碳原样保留。没有新建种群、外加生长或按阈值抹零。木质支撑库也消失的情形仍须独立查证。
- 年界先查真实雪厚、SWE、温度及联立热系数，再带入公共 altmax、液水、US、HUMREL 等源状态。按 hydrol.f90 的 hydrol_var_init 4097–4143 重建根权。每步冻结读液水，出口 US 分配下一步实际蒸腾。只在诊断支路上保持同一总水量、旧根权和下限状态，改用总水替代液水计算一次水分响应。该读数不进入后续时步。把供水由零转正的局部差异与时间上恰好零供水分开。实际融后 48 步内若再冻就截止，不把正根权当取水量。
- explicitsnow.f90 的 explicitsnow_melt_refrz 1450–1504 先更新温度，再按温差扣液水，explicitsnow_grain 694、731–747 读 ztheta 是否严格等于零。thermosoil.f90 的 thermosoil_energy 2442–2460 读储热温度基准。储热与通量比较同时保留限温前后温度。核对得到的参考项不代表雪土总焓已经认证。089 的九项气象跨年移位仅为构造对照。319、329 检验实况。雪输入、实雪层、年末存雪分别计数。
- 土壤水异常按 hydrol.f90 的 hydrol_soil 5924–5929、6010–6033、6041–6048 和 hydrol_soil_tridiag 8169–8196 复算隐含底通量。原始正排水的修正与真实底边界解分别留档，负残差不截断。三站复算只证明指定矩阵的局部运算。

## 历史观测的证据边界

- 半小时位图的 `actual_ice` 只表示至少一层总水大于液水。按 hydrol.f90 的 hydrol_soil 6316–6328，冻结比例为零时计算 `min(mc, mcr + (mc - mcr))` 也可能出现差值。221.0-107.0 的两年预检在 419 步出现这一现象，所有 385440 个液水值都和零比例复算逐位一致，最低土温 280.66 K。原位图和记录原样保留。汇总分别列原差值、同一步另有水文冻结比例、年界和采集窗同一层液水低于零比例复算且有正冻结比例。刷新后的辅助比例与读入的比例时相不同，未满足同层条件的样本不据此认定真冰或排除结冰。没有修改模型水量或增加容差。
- [switch.py](switch.py) 以独立轨迹各自的雪层输入重放写入和读取，先查自身重复，再在 k9538 双向单独替换顶层液水、温度、密度和厚度。按 explicitsnow_melt_refrz 原句的标量双精度复算限于该步、顶层无融化无流出条件。它不能代替原编译 Fortran 实测。诊断替换永不写回后续时步。

## 分母与判据

原首因 46 降雪或低温入口、20 土温、26 极小叶碳、3 水账。固定 train/dev/test 为 55/3/37。独立物理组只用授权的物理驱动和论文记录，分目录，不用于筛选或拟合。两个训练站 141、249 的原参及 VCMAX25 各自 ±10% 另列六条。按原有效值扰动一项，其余参数、ARJV 和气象不变。最早旧失败日内如果只保存过区间起点，不能将该值视作真实半小时首败步。

1. 完成要求从原建群连续至 2010 年末，日碳、守恒、状态、重启检查均通过。失败年的结果不能作为下一年入口。土壤、冠层、蒸发、水雪及合计残差逐步 <1e−8，能量 <1e−7，11 层取水与总蒸腾核对 <1e−12。原检查与异常信号均保留。按 1961、1990、1995、2009 年末及实际年末液冰差或有雪的切点从该轨迹重启，再走下一年逐位核。
2. [原论文](../global_validation/oracle.py) 对四项逐年均值 AGB、BGB、GPP、NPP 同时检查 200 个绝差（≤1e−5+1e−3×|参照|）及四条序列的相对绝对偏移与归一化均方根误差（≤0.001）。研究年增长按相邻年末相减，后 15 年从 1995 年末到 2010 年末，端点与年平均不混用。
3. [实现配对](alignment.py) 复用独立完整 JAX 50 年日量和状态。绝差 ≤1e−8 的十列日量、零日与符号、首步 413 值和两组各 50×467 值端点（≤1e−8+1e−10×|参照|）、根掩膜、年度首日气象指纹分别记录。输入不符不发同条件通过。研究用途另用 [原 D7 预算](../eco_handoff.py)，保留本次两土温槽和相变字段的最大标准化差异。D7 生物量、过程预算均不能覆盖严格失败。
4. [半小时](qualification.py) 对 1961–1962 试采做两次额外独立原始冷起，比较未采集与 54 项母本加旁路的共同值，另比 50 年起始段、标签跨年入口与出口、两种 D10 视图。D10 每日 1235 个监督值，保留 15 组原含义。141、249 可核连续两年独立原生记录。319、329 旧实雪窗只比较完整 JAX 实录的 10 组，缺 4 个清晨冠层值和淹水。补测见 [confirm_read.py](confirm_read.py)，仅采信新一轮独立完整 JAX 日程、开关和重启均验过的实际年份。221 的后期续算从各自模型 1967、1972 年末出发，分别复核 1968 和 1973，绝不相连。没有 50 年全期监督认证、梯度验证、同化许可或生产登记。

## 读回与失效记录

- 按 `research/monthly_coarse_graining/daily_boundary.py:58–63` 的 atmosphere 及 bridge_origin_data.item，原始 Days 和 joint 入参保留雪率。条件训练输入省去 met[..., 8]。在回传的 5 个 prefix 上对每个半小时逐项核对，反算条件输入第 8 列的 log1p 雨量，雨率和雪率分别与旁路单步质量除以 1800 秒逐位核对，另核全年总量。逆变换保留零雨掩膜，以绝对和相对各 1e−13 核对雨量并报告最大绝差。固态独有步和雨雪混合步独立计数。仅核对数据接口，没有执行网络训练或推演。
- [decision.py](decision.py) 中 input_snow_50y_mm 和 first_snow_year 取已绑定的全期驱动，conditional_snow_missing 是基于该输入和条件读取公式的风险标记。只能用实际有效年段统计有雪层、土冰和供水事件。有效期截止首个拒绝年之前的 12 月末，初始年退出则无有效年。
- 水量异常保留实际首个半小时、原水账、底层通量和安全端点。对存在底层系数的步另列土壤水账减去「原出口排水减去底层隐式通量」的差值，仅查量级和方向。它不进入积分或原验收。仅旧三站另有底层固定矩阵的 Fortran 与完整 JAX 对照，不能向其他站转借该证据。
- 仅对调度中断允许 [recover.sh](recover.sh) 复核父任务终态、不可变票据及缺项，由 [recover.py](recover.py) 调原执行检出。新路径独立封存整例。数值失败不能补投。父任务没有退出复读的记录即使可单独复验，worker_read 字段也保持原状。
- 增列年初首日末和年末各 50 个同相位点的叶碳真零、微正、LAI 光合门限、瞬时覆盖为零、Vcmax 为零和有叶碳而无叶龄比例记录。直接读双方库存，不从面积反推。另计以真零叶碳进入日更新的死亡与周转，单位 gC/m²。这些是附加诊断，既不替代原端点比较，也不改变判据。
- [responses.tsv 的生成](decision.py) 用同一模型的扰动减其自身原参求响应，再用 Compact 响应减完整 JAX 响应求误差。AGB、BGB 单位为 Mg 干物质/ha。每臂 50 个年末、49 对相邻年末、2010 年末减 1995 年末及减 1961 年末，均在各自同平台比较。两平台间另列双方驱动首日摘要不一致的年数。年增长响应最大值按绝对值计，方向不同按精确符号计，不能据此授予梯度资格。

## 执行与只读复核

固定本批数值身份。冬季轨迹 `e6a3cd2c3a18158cfd6b92e546327f14839e2a58` 对应 17778395 的八条 column 及免费 probe-03，见相邻 `20261229-winter-carry/runs.tsv`。与起点 `7ad17f81396560886ed269b6c1873408ad85f271` 的 activity、phase_scan、snow、transition 和 global_validation/drivers 同内容。不能把所有冬季试验都签成该 SHA。冻结 `587ed91e` 持续保留。

|用途|实际执行身份|
|---|---|
|补全物理 / 95 站、对照、试采|核心 `3bee814988afda42b4938be4e932a0704e122d67`，执行 `d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6`|
|249 构造 repeat 的独立原生续算|`9a65f260b3ff32640de76fcec061e936ec01592e`，按 [repeat_check.py](repeat_check.py) 核 1961–62 原生前缀、1963 对照、50 年独立封存。比较对象仍是旧冬季版本|
|原生半小时对照及 089 补测|`bd1f84f5380591daf47703168c04f5eeff86bf42`。其中 141、249 的两份输入登记及启动脚本另取 `9f0ecdbe9583573b334143c97ccc044946f95520`，只在独立进程增加这两个试采标识|
|对照树|`jax_orchidee` 树 `6219279e75803ed1d36847771e56e18689a55001`，`research/monthly_coarse_graining` 树 `ccbc734ca4a3db133e661319df600a8e60f1081a`。不借用新 main 的判定|
|输入|`population.json` SHA256 `9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4`，论文 deck、原始气象列、浮点精度和单线程 CPU 入口由 [launch.sh](launch.sh) 绑定，参数、实际生效配置和时钟逐案例保存在 run.json|
|本机读回|`3af9f65a809d7f85fd3be39a02018a804a5306fd` 的读回工具，最终汇总在 `0e52c099b2b00fd1c54bdba385690ebd1f4ada18` 加入监督追溯后执行。环境为 ORCJAX。未运行网络或重做模拟|

原始入口为 [campaign.sh](campaign.sh)、[confirm.sh](confirm.sh)、[onsite.sh](onsite.sh)。保留每项的提交前记录、调度号、实际资源及读回回执。已有目录为独占封存，不能重交原命令。原始测试只以当时的执行分支为准。完整 JAX 每年两条独立的采集开关路径，第一年末采集路径从其自身序列化状态恢复，另一条沿原连续状态推进。首日末、28 日块、年末和逐日十列按位核对，跨年 HUMREL、QSURF 逐步核时相。221 晚期使用各自同模型的原生年末，核入口与出口库存、365 天 D10 分段结构和完整 JAX 监督，不把离散年当作新建群冷起缓存。

以下为 PowerShell 的只读入口。在注册工作树执行，先读归档清单。以下命令只复核既有报告。分段的年份和站点不拼接，既有资产依赖见输出目录 README。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:ORCHIDEE_REPO_ROOT = 'E:/ORCHIDEE-MAN-JAX'
$env:ORCHIDEE_DATA_ROOT = "$env:ORCHIDEE_REPO_ROOT/data"
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$out = "$env:ORCHIDEE_REPO_ROOT/outputs/research/compact-physics/20261229-candidate-95"
conda run -n ORCJAX python -B "$out/verify.py"
conda run -n ORCJAX python -B "$out/check_panel.py"
conda run -n ORCJAX python -B "$out/check_drain.py"
$probe = 'probes-01:0ed4a8c35df9a0a4fa1acff915071bc3aa5a4cedfa725ec7989779050e6aa02b'
$panel = 'panel-01:16456e1db1b9be02d250f093b28fa73700f6e77748162ade5742c02a61a2214a'
conda run -n ORCJAX python -B -m research.compact_physics.renewal.judge $probe $panel
conda run -n ORCJAX python -B -m research.compact_physics.renewal.qualification $probe
conda run -n ORCJAX python -B -m research.compact_physics.renewal.storm_read storm-01 d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6 17784985
conda run -n ORCJAX python -B -m research.compact_physics.renewal.confirm_read bd1f84f5380591daf47703168c04f5eeff86bf42 window-test-01 a5f673532c434a5370b30a2778a761a53f60c939e8830c55031391c11b99b9d3 --job 17788649 --onsite 17793619 --onsite-proof d68cb20cbdc230b4d47789daa365a5242fb08932162b95d6b638fda5f61ef973
$ledger = Get-Content -Raw "$out/decision-01/report.json" | ConvertFrom-Json
conda run -n ORCJAX python -B "$out/check_cache.py" $ledger.readout
conda run -n ORCJAX python -B "$out/check_heat.py"
conda run -n ORCJAX python -B -m research.compact_physics.renewal.decision $ledger.survey $ledger.labels $ledger.readout
conda run -n ORCJAX python -B -m research.compact_physics.renewal.departures $ledger.readout
```

`sites.tsv` 中的年均峰差保留发生年的符号，方向为 Compact 减论文，和 2010 年末差分开。无全期记录时论文、年末和净增栏留空。日量/状态的原生配对方向为 Compact 减完整 JAX。`windows.tsv` 保留 141、249 的原 Windows 实录及另外三站的 Linux 对照，`linux.tsv` 单独比较五站同平台原生实录，两表不叠加。进入 15 项监督的值、其他水热过程数值和事件掩膜各自判定。无实录的事件和状态不补造。

### 半小时读取和重启边界

归档的 `check_cache.py` 直接打开五个训练站的 prefix.npz，对照两年完整 JAX 实录，不推进模型。按 `research/monthly_coarse_graining/daily_boundary.py` 的 Fields 与 initial_vector，五组半小时目标合计每步 25 值。HUMREL、QSURF 对该步出口，growth、stempdiag、shumdiag 对同一步。另故意把前两项与入口相比作为错位对照。该表核对缓存里实际存放的五组半小时目标，与母本 15 项的判定有重合，不可累加。检查 1961 年末的观测重启、年度重启和 50 年年末存档首行共 70 个同名字段逐位相等。冷起缓存只含其中 column 的 45 个同名字段，另有 47 元素的网络初始向量。不能用它代替已有轨迹的重启。保留 11 层 liquid、frozen，6 个 active 字段及 17 个 pack 字段。后两组有些在无雪站仍存在。

实际取水在 [witness.balance](witness.py) 按 [water.partition](../supply/water.py) 校验。半小时蒸腾 transpir、潜在蒸腾 transpot、分层取水均按 kg/m²/步计，数值等于 mm/步。原式和历史检验见[供水试验](../SUPPLY.md)。本批有效面积固定为 1。Compact 按入口 sum(US) > 1e−8 分摊实际通量，另核 Fortran 用入口 HUMREL 与面积作判据时是否相同。beta、beta_pot 的交叉乘积保留符号和零通量，不由实际值倒推潜势。原生两年记录中有每步 US、HUMREL、液水和温度，没有整段实测的分层取水或潜在蒸腾。只在 141 的 29 天和 319、329 的实雪短窗中按实录交集比较。

## 监督超限的定位

[departures.py](departures.py) 在返回的原生数据上按 15 项原判据逐值复算。连续两年的目标共 901550 个/站，时钟从 1 到 35040，层号从 1 开始。同一站同一时刻可能有多层超限。本项只重新读取现有剖面，绝不以重算结果替换标签。

- `stempdiag` 按 `thermosoil.f90` 的 thermosoil_diaglev 3503–3510 和 `jax_orchidee/sechiba/thermosoil.py` 的 thermosoil_diaglev_from_ptn 1483–1500 检查。论文覆盖权为 [0,1]，两端各自核对本步更新后前 11 个温度节点。另核 Compact 的 soilflx 和 soilcap 出口与下步入口逐位相同，包含 k17520→17521。
- `shumdiag` 依 `hydrol.f90` 的 hydrol_soil 6473–6521、6555–6563、6715–6722 及 hydrol_diag_soil 9258–9269 复算。完整 JAX 对应 hydrol_soil_layer_diagnostics 7375–7464、hydrol_water_stress_diagnostics 7467–7628 和 hydrol_shumdiag 7696–7779。Compact 的 [transition.diagnostics](../transition.py) 调相同内核。使用模型分别留下的求解后液水，不用总水或根权代替。若任一方整层剖面都为零，不能由记录判断是否触及低于残余含水量的分支，另记未知。只在两端均未限幅的层检验诊断量差与层平均含水量差的比例。
- `phase_scan.interval` 将两项诊断传给碳更新。月记忆与维持呼吸使用其中的土壤量，参见 `research/monthly_coarse_graining/compact_carbon.py` 的 fold 127–154。超限处若已能从各自上游状态复现，不等于确定了首次形成状态差的原因。按原判据单独核日碳量和年末库存，不用总体通过率掩盖具体半小时拒绝。
- 归档的 `check_heat.py` 从五站的观测文件直接复核 soilflx 出口的超限时钟，将其与同一步和下一步的土温、土湿超限做交集。每个站点时步只计一次。另核两边同一步是否有任何层水文冻结比例为正、雪深为正或有雪输入，不能用这个指标排除更早过程。该时序检查不推断因果。
