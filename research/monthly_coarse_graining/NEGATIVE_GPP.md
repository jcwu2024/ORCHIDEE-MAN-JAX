# 静态 PFT14 有符号日 GPP 与碳库更新

## 原文与单位

本候选针对已占据非 DGVM、恒定死亡率、非 LAIdev 的 PFT14 正常
库存域。半小时 GPP 可能在弱光时为负，即使变量称为 GPP，也不能把
日尺度符号截断。

- `fortran_source/ORCHIDEE/src_sechiba/diffuco.f90::diffuco_trans_co2`
  2338–2389 活动门为 LAI、植被面积、SW、humrel、增长温度等；
  2550 计算 Rd；2760–2769 有效 C3 净同化 A_1 的下界为 −Rd，
  允许小于零；2820–2823 积分各叶层净同化；2834–2842 PFT14 使用
  盐度和根系淹水系数；2896–2897 将 µmol m⁻²(PFT) s⁻¹ 乘以
  `12e-6 * veget_max * dt_sechiba`，输出 gC m⁻²(格点) 每半小时。
- `src_sechiba/sechiba.f90` 1184–1194 将 gpp 原样传给
  `slowproc_main`；`src_sechiba/slowproc.f90` 408 为输入变量声明，
  973–987 原样传给 `stomate_main`；`src_stomate/stomate.f90::stomate_main`
  2623–2626 声明总格点面积上 gC m⁻² time step⁻¹ 的 GPP；
  3020–3033 将已占据 PFT 的 GPP 除以 `veget_cov_max` 乘以
  `one_day/dt_sechiba`，仅裸土和不占据 PFT 为零。3208 交给
  `stomate_accu`；9365–9387 对 signed 日流量累积乘以
  `dt_sechiba`，日末除以 `dt_stomate`。
  对覆盖率1、1800秒步长、86400秒日步长，此结果等于48个 signed
  半小时 gC m⁻² 的和，单位为 gC m⁻²(PFT) day⁻¹。原入口没有
  将负值改为零的表达式，原 `compact_carbon.fold` 正是对应有符号累积。
- `stomate.f90` 4297–4314 把 `gpp_daily` 传给 `StomateLpj`，
  `src_stomate/stomate_lpj.f90::StomateLpj` 1118–1123 直接传入
  `npp_calc`。`src_stomate/stomate_npp.f90::npp_calc` 294 按日步长
  将 GPP 换为待分配质量；336–382 为严格正值的维持税和组织扣除；
  383–386 若待分配质量 <=0，将原 signed GPP × dt − 维持需求 × dt
  加入 `icarbres` 并把待分配质量置零。447–478 使分配和增长呼吸为零。
  499–515 明确解释负 GPP 可以发生、负库存补到 `min_stomate`，
  补充质量从维持呼吸扣除（极端情况下维持呼吸允许为负）。
  530 计算 NPP=GPP−增长呼吸−校正后的维持呼吸，保留原符号。
  542–588 在库存叶质量大于 min_stomate 时更新叶龄分数；后续
  冠层反馈、恒定死亡率和周转仍用原模型的正叶库存域。
- 主包 `jax_orchidee/stomate/daily_inputs.py` 171–220 及
  `stomate/daily.py::stomate_accumulate_daily` 170–189 保持同样符号；
  `stomate/integration.py` 3682–3744 将 source schedule 的
  `gpp_daily` 传给后续日碳链。`stomate/carbon_kernels.py` 4000–4057
  以 `no_alloc = bm_alloc_tot <= 0` 处理原储备扣除、零分配、负库
  补偿及 NPP，随后独立主包叶龄、死亡、周转和 vmax 核继续计算。

图谱项目 `E-ORCHIDEE-MAN-JAX` generation `u5bd023e1b3be67abg2`
为旧主分支索引，研究路径缺失而 Fortran 子树排除，主包若干调用标记
unresolved。所有上述实际路径及行号已经按本地原文回读。

109.0-107.0 材料化 `used_run.def` 742–743 设置 DT_SECHIBA=1800、
DT_STOMATE=86400，1608 行 LPJ_GAP_CONST_MORT=TRUE，1888 行
OK_LAIDEV__00014=FALSE，1978 行 PFT_TO_MTC__00014=2，2048 行
PHENO_TYPE__00014=1，2376 行 SENESCENCE_TYPE__00014=none，2653
行 STOMATE_OK_DGVM=FALSE。验证运行也确认 PFT14 占据比例为1。

## 独立日候选

`negative_gpp.carbon_step` 保留与 `compact_carbon.carbon_step` 同接口。
原正日、恰零日直接调用原函数；负日使用完整原48值经 `fold` 导出的
signed GPP、温度和水分需求。`negative_day` 先给储备库加
`gpp - demand`，再将零待分配碳、零剩余需求交给原
`carbon_pilot.day` 复用负库补偿、正叶分数、恒定死亡率、周转及叶龄
迁移。返回预算恢复完整原有符号输入与维护需求，`available_carbon=0`
及 `resp_growth=0`；补偿质量对维持呼吸的校正和原 signed NPP 保留。

原有限性、`_valid_stock`（含入口和出口叶碳 >1e-8、正心材及归一
叶龄分数）、HYDROL 水供给、土湿、参数、植被、LAI及输出有限性门
全部沿用，调用者仍需原 checkify 和 <1e-8 活体碳闭合门。恰零或
近零叶库存域的扩展不属于本候选；原模型门、网络、训练标签和原失败
结果完全保留。负的维持呼吸只在源负库补偿满足预算时允许。补偿边界
以及 signed GPP=0 的离散分支为分段导数点，局部导数验证限于实测域。

## 冻结供水监督错误的复现

训练站 `109.0-107.0`（与旧单点109不同），同一 420 步冻结供水监督
模型 `pilot/supply_pre8`，参数和气象均由原 `eval_supply_pre8`
训练清单回执、原物理包和原站点案例读取。原公共1095日块调用返回
原错误，合法前缀重新从原重启通过原入口、检查与活体碳闭合，独立
错误日再次运行原 `daily_reduced.advance(trace=True)`。保存实际
入冠层 humrel、qsurf、温度、辐射、预测 GPP 和原 checkify 错误。
只比较第一个失败日及其合法前缀。原失败以后输出没有用作状态。

base 已复现第90日（1963年90日，半小时源时钟39360）：仅原
`nonnegative_daily_gpp` 谓词失败，前89日原重算与原失效调用合法
前缀逐位相等，原错误单日所有日字段也逐位相等。25个有光半小时
里供水网络仅在0基索引21放行（SW=3.1822902509765787 W m⁻²，
humrel=0.49633268222113186），该半小时同化 −7.164488191433746e-5
gC m⁻²，其余24个有光半小时无供水，日总 GPP 正好等于此负值。
训练物理教师同日25个有光半小时全部正常供水；同一首个弱光半小时
也为负 −0.001063283381655022，但其后24个均为正，日总 GPP
0.3464895824856539 gC m⁻²。此错误的数值原因来自学习供水入门
漏判24个有光半小时，并非气象资料变化。负日碳接口所解决的是已
存在于 Fortran 原源的储备分配路径。学习供水误差本身仍然存在。

## 局部源核及导数比较

实测 day-entry 碳、48个已预测实际温湿水和 signed 同化值及四个
物理参数固定。使用已有 `leaf_tail_check.native_day` 对照完整主包
JAX `npp_closed_update`、`npp_leaf_age_sla_age_update`、
`gap_mortality_step`、`turnover_leaf_age_fall`、
`turnover_tree_fruit_and_sapwood` 与 `vmax_step`。另逐半小时使用
主包 `stomate_gpp_daily_increment_from_veget_cov_max` 和
`stomate_accumulate_daily` 独立重建 signed 日输入。候选经原门
checkify 与日活体碳 <1e-8 硬门执行。比较21维碳状态、LAI、Vcmax、
日 GPP/NPP/维持和增长呼吸/死亡/周转。

四个物理参数乘子及第五个 signed 48值共同尺度的局部 JVP、
输出和的反向 VJP 与主包核比较，并复核 JVP 各方向的输出和与 VJP。
原气象、快状态、entry 植物与 fixed source resource 保持相同，
这是日碳接口条件导数，不是六年学习模型的端到端导数。

| 参数臂 | 原日 GPP | 原物理教师同日 GPP | 候选维持呼吸 | 候选NPP | 源核最大绝对差 | JVP最大差 | VJP最大差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | −7.1644881914e-5 | 0.3464896 | −7.1644884548e-5 | 2.6335e-12 | 1.42e-14 | 7.11e-15 | 7.11e-15 |
| vc110 | −2.5045668034e-4 | 0.3585272 | −2.5045668293e-4 | 2.5945e-12 | 7.11e-15 | 1.42e-14 | 7.11e-15 |
| slow_minus | −1.1738374537e-4 | 0.3484715 | −1.1738374790e-4 | 2.5213e-12 | 1.14e-13 | 7.11e-15 | 7.11e-15 |
| slow_plus | −6.6922470650e-5 | 0.3441605 | −6.6922473381e-5 | 2.7316e-12 | 1.14e-13 | 1.73e-18 | 3.39e-21 |

三臂原前89日与原公开失效调用逐位相等，vc110 原独立错误日最大
差5.55e-17，其余逐位相等。原首失败实际 signed GPP 均精确复现。
三臂同日的网络预测均只开放弱光半小时索引21，物理教师全25个有光
半小时供水。原入储备约9.997e-9，源日 NPP 后补偿至1e-8，
由此维持呼吸略小于原负 GPP、微小 NPP 正值；并非改变输入 GPP
符号或省去其碳质量。三臂候选局部源日活体闭合最大差1.15e-13。
证据 `shared_20261219/negative_gpp/full` 中三份NPZ哈希已读回与
回执完全相同，进程峰1312.79 MiB。该次验证脚本版本完整源归档为
`negative_gpp/source/negative_gpp_check-f8bd0e3ea11e97c4e8c999f651edc0e2b3650eba25075c6dc9b923daf66ba278.py`。
该版本使用独立日折算逐位比较，前三臂精确通过，slow_plus 触发
逐位断言。本项证据保留。后续独立折算明确记录实际差值及逐位判定，
仅允许两个独立编译浮点归约的4 ULP内差异，须保留符号。原域硬门
及固定源核绝对1e-8门均未改变，候选物理函数完全一样。

slow_plus 实际也仅开放弱光索引21，原合法前89日与原独立第90日
各字段逐位相同。原 signed 日 GPP −6.692247064988555e-5，独立
主包时钟折算 −6.692247064988554e-5，差1.3552527156068805e-20，
即1 ULP，符号一致。候选闭合5.85e-14；写盘 `remaining/slow_plus.npz`
的 SHA256 与回执一致。第二次独立验证脚本完整源归档在
`negative_gpp/source/negative_gpp_check-7a99983b831b576943bbd0d9e8ec5838cf3368e0c12032cde0072e231002327e.py`。
至此4个实际负日的正叶库存源驱动分支均通过局部主包对照、JVP/VJP
及原闭合门，校正的维护呼吸负值与原源负库存补偿相符。

## 同日正常参数控制与复现

vc90 在冻结评估中原1095日块无错误，第90日同样仅开放索引21，
但该弱光半小时同化微正4.1976462480065216e-5，故原域合法。
同日原物理教师为0.33544742404949196。原合法前89日及独立第90
日与原公共入口逐位相等；直接比较 jitted 原 `carbon_step` 与候选
整组完整状态/诊断字段逐位相等（max=0）。原/候选 JVP 最大差0，
VJP 最大差1.03e-23。独立主包源核差1.14e-13，JVP/VJP 最大差
均为1.42e-14，活体碳闭合4.73e-14，独立原时钟折算逐位相同。
`control/run.json` 已完成，`control/vc90.npz` 哈希与回执一致，
进程峰1301.75 MiB。

在 `research/efficient-differentiable-hybrid` checkout 中运行，
代码起点 HEAD `2eb43a8638c09fd87e02e832811e69720a788863`，物理
tree `6219279e75803ed1d36847771e56e18689a55001`，主包运行哈希
`b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`。
候选 `negative_gpp.py` SHA256
`6cf1c693c00f924fea0b43869d1d6d3e647ff3275c4addf6649f652a4da53514`。
最终验证脚本 SHA256
`07796c9b009c659e5a38c43421252186602b4e0710e2d723292bfa6a27c277bd`。
冻结模型权重 SHA256
`89baa28ae0d391a3550e9b15c8f8a0ddcb6ede270bc1ae2c5d3282b8e40bae82`。
最终验证脚本可直接运行五个不混合的训练参数臂；使用新输出目录，
单进程 CPU18、x64 ORCJAX。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.negative_gpp_check `
  --root E:/ORCHIDEE-MAN-JAX --cache tmp/horizon_20261219/negative-gpp/cache `
  --panel "$b/compact_20261219/panel" --fit "$b/shared_20261219/pilot/supply_pre8" `
  --evaluation "$b/shared_20261219/pilot/eval_supply_pre8" `
  --output "$b/shared_20261219/negative_gpp/repeat" --cpu 18
```

合成测试区分恰零日与浮点抵消。首轮只有数学和为零的
`-0.001/+0.001` 串被误当作原合法恰零日；实际原编译秒钟归约返回
−4.49743123e-20，原来的严格符号门正确拒绝。修正测试使恰零日为
真正48个零，并新增单独的混合抵消检查保留实际原归约符号。两项
原表达式逐值比较和抵消检查的三项重跑通过，候选函数版本未变。

最终 `tests/test_monthly_negative_gpp.py` 在 ORCJAX CPU18 x64
的完整12项测试全部通过（60.28秒），覆盖富/贫储备的主包局部源核、
原正值及恰零日逐值控制、混合抵消、富/贫储备有符号 GPP 的解析切线
和反传、5类其他非法域的真实 checkify 拒绝。全部三份候选 Python
文件通过 Ruff check 及 format --check。
