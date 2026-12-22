# B23a 配对 CO₂ 教师采集与独立读回

按 [B23 登记](BRIDGE_ENRICH_PROTOCOL.md) 实施。登记 SHA-256 为 `8102b1fcb59ff4dee5eefcdca68acc6e873963a18b6a1f93042d1ea141e37a5d`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。输入名册来自 B18 已封存 selection `94f0dd993bf1ebf3a209e199ee5477faaf60851e8f23ea9f66632be2413e4416`，沿用其 38 个 fit 站顺序，另 20 站按站号排序，含原 8 长站和其余 12 个短站。两个先导为 227.0-081.0 和 309.0-089.0，去除这两个后按原 fit 接非 fit 的顺序交错为四批，每批 14 站。

所有站连续运行 1963–1968 年六年原气象，原 1962 年末重启，原站点配置、四项参数及 ARJV。源钟 35040–140160。58 站均重跑倍率 1.0 的原参数零改动对照；38 fit 站另用倍率 1.2 的五个普通参数组（base、vc90、vc110、slow_minus、slow_plus）；20 个诊断站各另用 1.1、1.2 的 base。共 288 条拟运行轨迹，其中新增 230 份标签。无科学失败替补。

## 气象入口和原物理范围

论文脚本 `fortran_run_scripts/paper_250919` 的 Job 334–335 行按原实际年从年度表取 ATM_CO2。 `fortran_source/ORCHIDEE/src_driver/dim2_driver.f90` 708–719、1009 将年度值写入 `for_ccanopy`。`sechiba.f90::sechiba_main` 1001 和 `diffuco.f90::diffuco_main` 669 传入 C3。源 `diffuco_trans_co2` 2727–2783 的 Yin 方程使用当前 Ca 计算同化量、叶内 CO₂ 及气孔导度。2884–2969 由二者得到 GPP、冠层水汽导度、植被与结构阻力、蒸腾系数，继续作用于 ENERBIL、HYDROL 和土温。原 `leaf_ci` 2205、2405 的每半小时处理复用当前 Ca。源 2240–2246 还有可选下调 Vcmax 分支，本研究论文 `run.def.vn` 100 行为 `DOWNREGULATION_CO2=n`，76 行 `RIVER_ROUTING=n`。

本次实际使用的 58 份 `used_run.def` 的第 717 行均为 `DOWNREGULATION_CO2=FALSE`，第 2198 行均为 `RIVER_ROUTING=TRUE`。`sechiba.f90::sechiba_main` 1227–1249 要求同时满足 `nbp_glo > 1` 才调用 `routing_main`，见[路由分支审计](../../docs/source_audits/routing_pft14_branch_ledger.md)。本入口每次推进一个站的一列，核对原 deck 摘要、原单站重启、标量 ARJV 和单列半小时输入。路由开关如实记录，实际分支不进入路由。禁止直接下调 Vcmax。此处不推及多网格耦合运行。

初版 `2eb692b8` 误要求路由开关关闭，两个先导在读取输入时被拦下，未执行任何物理臂。首次诊断保存在 `enrich/failed-attempt-01-routing`，约 15.33 核秒。修正检查后以同一初态、同一配置重新启动。

在 [bridge_enrich_reference.py](bridge_enrich_reference.py) 中，`changed_days(days, factor)` 以实际原 `Days.air.ccanopy` 乘 1.0、1.1 或 1.2，保留 `Days.met`、年界、源钟及其他大气字段，检查全部半小时的年度常值、形状、精度和正值。 `compact_driver.Atmosphere` 的 `ccanopy` 是唯一输入浓度，`compact_driver.load` 153–169 逐年核对其原记录。原 `Days.met` 由 `decoder_weather.weather` 28–73 产生九个气象量与四个时钟周期量，无 CO₂；`daily_boundary.atmosphere` 58–63 从 `Days.air.ccanopy` 动态构造神经编码最后一维。B23a 逐站逐浓度在派生气象上同时核对物理和神经通道的完整半小时数组相等、其他 12 个编码通道逐值不变。每年原 318.57–322.48 ppm 的区间及实际六个年度值从原气象回执核实；浓度 1.2 后为约 382.28–386.98 ppm。

调用 `daily_labels.simulate` 35–75，`panel_labels.Compiler` 82–95 复用原程序 `compact_run.compile_checked/execute` 50–64。物理 `compact_model.exchange_step` 48–129 将实际 `air.ccanopy` 传给 C3；140–189 按原水热顺序更新，192–239 按当日实际 GPP、供水和土温日推进活体碳及次日冠层。无新训练或参数捷径。每臂从同一原重启独立运行。五个参数臂使用 `daily_labels.ARMS` 及其原参数倍率，一个 fit 站的五臂共享同一 1.2 倍实际阵列。原 base、vc90、vc110、slow_minus、slow_plus 的原报告参数、倍率和标签摘要均校验。

保留 54 字段全套原标签格式，包括半小时供水、比湿、湿温剖面、光合、导度、蒸腾等，以及日末根、节点水量、收支和碳状态。沿用原 `compact_run.audit` 126–163 与 `daily_labels.validate` 78–97 的连续闭合、时钟、接缝、硬门和首日冠层检查。年度量和相对原 base 变化均入臂收据。所有新标签通过 `panel_labels.commit_arm` 的原事务写入，并从 `daily_fit.labels` 独立读取、再执行原标签检查、与刚计算的每个数组逐值比较。

## 零改动与保存口径

每站倍率 1.0 与原气象的全部实际输入逐值相同。仍执行同一 native 六年入口，以 [B18](BRIDGE_DIRECTION_REFERENCE.md) 的 `panel_directions.zero_readback` 107–134 与旧 base 比较所有字段，连续绝差 ≤10⁻⁸、 bool/int 及半小时和每日零 GPP 掩膜精确。保存每字段的实际和原数组 SHA-256、形状、dtype 及误差。两者逐值相等时，无须保存重复的旧 base NPZ；若通过门但存在非精确浮点差，另保留该次 `c100-base-diagnostic.npz`，以便独立复算。科学失败也尽可能保存诊断原值。如果原模型/零改动 gate 失败，则站科学失败但可保留后续其他独立新臂；技术失败则可原输入新建尝试并保留此前全部证据。

原 forcing、case、restart 与全部旧物理标签保持原路径、原 receipt。新站的 public run.origin.case 由原 case 与 forcing 摘要、站名、属组、年度原 CO₂ 和冻结浓度方案计算派生键，避免直接误用旧 case 的读回。附原物理来源的完整记录。每个新臂记录实际浓度倍率、原/新逐年 ppm、物理和神经 CO₂ 数组 SHA-256、非浓度字段相等证据，并绑定实际四参数倍率、参数向量、ARJV 和 NPZ 指纹。只保存新增物理标签和小型收据，原始气象或静态状态无需复制。

## 本地运行和封存入口

在研究工作树的 ORCJAX CPU 单逻辑核、双精度运行，`$b` 为原物理根 `outputs/research/monthly_coarse_graining/bridge_644ca7bf`；实际调用的 CPU 由主控确定。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_enrich_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 19 --output "$b/enrich/teacher" --phase pilot
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_enrich_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 19 --output "$b/enrich/teacher" --phase batch --shard 0
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_enrich_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 19 --output "$b/enrich/teacher" --phase finalize
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_enrich_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 19 --output "$b/enrich/teacher" --phase verify
```

两个先导均须通过。其余四批次以 `--shard 0..3` 执行，各进程跨站复用 Compiler。完整封存前可用同一命令重跑技术失败、未完成的站；已准入、科学失败站保留原状态，前次尝试独立存档。终态包括 admitted、physical_failed、technical_failed。

- `enrich/teacher/contract.json` 保存冻结名册、属组、来源、科学方案、软件/运行时和各臂参数定义。
- `enrich/teacher/sites/<site>/attempt-0001/` 保存原始来源、浓度/零改动检查、公开标签 run.json、成功臂（如 `c120-vc90.npz`）、失败及未完成记录、全部文件指纹、字节数与计算开销。技术重试按新编号，先前目录不覆盖。
- `enrich/teacher/workers/{pilot,batch-0..3}/attempt-0001/run.json` 记录整次调用含实际 CPU 绑定、命令、站序、处理及准备费用。并行各批的核秒、worker 墙钟之和及峰值单列。
- finalize 汇总所有 58 站、三个属组以及完整各浓度臂/零对照，核所有当前源回执、原参数、文件大小/收据摘要，生成 `run.json`、`complete.json`。
- verify 独立逐站、逐尝试认证所有文件 SHA-256，重读原物理输入、原 base、保留的新标签，重算实际 CO₂、神经通道、原收支与年度对比。精确零对照以原标签重新计算并核全部数组指纹，非精确对照读回保留数组再核。结果和额外核秒、峰值另存 `verification/attempt-0001` 等，保留失败。新教师不得只凭 finalize 进入训练，需独立 verify 完成。

Python API 只在已完成全部上述核对后读取。

```python
from research.monthly_coarse_graining import bridge_enrich_reference as teacher, daily_fit
sites, proof = teacher.sealed(root, ident, data)
row = sites[site]
case = data.case(site, 6)
params, fields = teacher.read(root, row, case, 1.2, "base")
days = teacher.changed_days(case.days, 1.2)
sample = daily_fit.sample(case.site, case.state, days, fields)
```

`sites[site]` 含 site、role（fit/diagnostic）、group（fit/long/short）、status、zero_control、最新目录（相对物理根 POSIX 路径）和 report SHA-256、arms 的浓度字符串 `"1.1"`、`"1.2"` 到成功臂及其 label SHA 的映射、历史 attempts。只有 admitted 且 role 为 fit 的站可进入登记的浓度轮换。成功的部分科学失败站标签可独立读取用于诊断，失败状况仍入分母。proof 含原 selection、teacher、verification 和 contract SHA，以及方案、源、运行时摘要与样本统计。原浓度 1.0 始终使用既有普通标签和气象。新浓度读取时通过派生气象和公开标签入口验证输入身份、标签摘要及真实参数，调用者应同时使用对应的 `changed_days` 构建实际训练/预报气象。

## 合成检查

本机 ORCJAX CPU19 双精度，8 项 [合成测试](../../tests/test_monthly_bridge_enrich_reference.py) 通过（8.45 s，峰值私有内存 198.96 MiB），Ruff 检查和格式检查通过。测试使用确定的一/两年替代数据和小型替身推进及年度审核，原 CO₂ 神经输入构造、native.validate、零改动比较、事务 NPZ 暂存、公开标签读取与全部封存接口实测。覆盖名册分区、统一 CO₂、原五臂及有效配置检查、五臂同浓度、容差内外的零对照、部分科学失败、同输入技术重试、标签和浓度篡改拒绝、完整独立验证。临时数据在系统 TEMP 自动清理。真实六年先导、采集与成本由主任务另行验证。

该受控浓度响应是在原气象与原初态上突变的结果，可用于研究神经路径对浓度的敏感性。其物理范围、气象与初态条件均与论文配置相同，长期高浓度预适应、温室气体辐射反馈及更广泛的生态参数与 CO₂ 联合扰动需独立证据。
