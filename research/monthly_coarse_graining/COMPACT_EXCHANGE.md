# 单活动 PFT14 的原式光合与气孔、湿叶交换

[实现](compact_exchange.py) · [测试](../../tests/test_monthly_compact_exchange.py)

接口返回当前半小时真实的能量交换系数和碳通量。光合仍是原 20 层 C3，
没有拟合或替代叶片同化公式。适用域是单活动 PFT14、矿质土柱、自然植被、
无雪和无洪泛蒸发、`OK_LAIDEV=FALSE`、1800 秒步长。盐分和潮淹光合控制
在当前物理输入中保留。露水及凝霜重分配由原 `diffuco_comb` 计算。

## 连续积分接线

- `template_from_run_def(path_or_mapping)` 从实际 materialized
  `used_run.def` 调用原 PFT14 参数解析器和 LAI 光层表生成器。有效
  Vcmax、ARJV、CO₂、温度生长记忆、盐潮、气象及所有植被/水热输入由
  当前状态提供。该模板及纯函数没有读取教师时间序列或 v6 文件。
- `aerodynamics(template, AeroInputs(...))` 接收原 forcing 风分量、气温
  和气压、当前标量和风的观测高度、上一半小时粗糙度和旧地表温湿。
  可单独给出司机降风高所用的 `wind_z0`。返回的 `u,v` 已是 SECHIBA
  标量高度风分量；`speed` 为原最小风速保护后的速度，
  `q_cdrag,q_cdrag_pft,raero,rau` 由原 Louis 稳定度和原空气密度公式计算。
  下一步所需粗糙度仍由 CONDVEG 反馈。
- `exchange(template, ExchangeInputs(...))` 输入上一半小时的
  `temp_sol,qsurf,humrel,qsintveg,rstruct,evap_bare_lim`，以及本步 LAI、
  有效 Vcmax、气象、原粗糙度交换和截留容量。气压 `pb` 为 hPa，
  温度 `t2m,temp_sol` 为 K，`temp_growth` 采用原 C3 的摄氏温度记忆。
  地表饱和比湿取旧地表温度，C3 的饱和比湿另由气温计算；不能将二者代换。
- 输出为原网格 `valpha,vbeta,vbeta1,vbeta4,vbeta5` 和 PFT14 的
  `vbeta_pft,vbeta2,vbeta3,vbeta3pot,vbeta4_pft`。气孔/叶片状态
  `rstruct,rveget,cimean,gsmean,leaf_ci` 与 GPP（g C m⁻² 每半小时）保留原
  含义。露水分支可以清零返回的 `humrel` 与蒸腾系数；此时返回的
  `humrel` 应用于本步下游流程，水文另生成下步的供水状态。
  裸地 PFT 的占用率为零，保留紧凑的索引零槽，以复用原截留和露水函数。

物理依据：

- Fortran `src_driver/dim2_driver.f90` 1011–1020、1144–1180 的风高降算；
  `src_sechiba/diffuco.f90::diffuco_main` 629–646、
  `diffuco_aero` 940–1144、`diffuco_raerod` 3312–3353；
  `sechiba.f90::sechiba_var_init` 3069–3092 的空气密度。
- `src_sechiba/diffuco.f90::diffuco_inter` 1426–1553、
  `diffuco_trans_co2` 2266–2969、`diffuco_bare` 1670–1685、
  `diffuco_comb` 3070–3267。原 C3 参数和光层表由
  `src_parameters/pft_parameters.f90` 与 `constantes_mtc.f90` 归属。
  JAX 原核见 `sechiba/diffuco.py` 1967–2026、2424–2467、
  3129–3493、3729–3963、4097–4306、4791–5025；
  能量条件通量公式见 `src_sechiba/enerbil.f90::enerbil_evapveg`
  1768–1781、1807–1833。

## 原始物理轨迹复算

数据取 109.0-103.0 站 2002 年全年、359.0-071.0 站 1963 年前7日的
116 字段冻结捕获。校验配置、原年末重启包、实际参数文件、源时钟及
捕获 SHA256，再按时间均匀抽取并加入首两日和极值时刻。
109 样本中含43个供水门关闭步和6个湿叶凝露步。
原场景的半小时气象、入步状态、阻力系数及已解地表饱和比湿是条件输入。

| 量的最大绝差 | 109，231帧 | 359，191帧 |
|---|---:|---:|
| GPP（g C m⁻²） | 0 | 2.78e−17 |
| rstruct（s m⁻¹，下一步入口记录） | 3.27e−11 | 1.48e−12 |
| 裸土蒸发（mm） | 2.22e−16 | 1.04e−17 |
| 湿叶蒸发（mm） | 1.04e−17 | 1.67e−16 |
| 蒸腾（mm） | 3.33e−16 | 1.94e−16 |
| 空气密度（kg m⁻³，全部捕获步） | 0 | 0 |

选两站各自最大 GPP 帧，对该步有效 Vcmax 做正向求导。保持全部其他入步
状态固定，原 C3、截留、裸土和露水规则照常执行。

| 导数 | 109，istp 718349 | 359，istp 35042 |
|---|---:|---:|
| GPP | 0.001282174800 | 0.002402913637 |
| rstruct | −0.527515713 | −0.291927346 |
| vbeta3 | 0.001896877 | 0.001024081 |

有效 Vcmax 分别为42.0438104和50.9514061。以有效 Vcmax 的10⁻⁴为相对
中心扰动，三项导数的最大绝差为4.85e−9、2.63e−9。
这是固定半小时入步态的局部方向导数，尚未测独立长期耦合轨迹及
其跨日梯度。条件通量核对亦不单独验证温度求解。

Windows ORCJAX、CPU22、JAX x64、PJRT_NPROC=1；上述读取和复算
进程峰值工作集441.69 MiB。两个可移植合成测试还比较了原14槽
Louis 阻力结果和单 PFT14 的 C3、供水关闭、暖露水行为（峰值426.55 MiB）。

原始报告
`outputs/research/monthly_coarse_graining/compact_20261219/exchange/stage.json`
的 SHA256 为
`b4d6876a1ca32d9186c0fb34423682bd7609b96f502fcc977ac285eb2996b186`。
该计数覆盖本段确定样本，并在报告中记录所有取样 istp，未穷举全部
光合/交换分支。

## 真实 DIFFUCO 边界

两站各连续96帧的新增边界 `compact_20261219/frames-v2/{109,359}`
均经原日账、冻结116字段核查。109 原时钟 718321–718416，
359 为 35041–35136。“风入口”由原司机的主机风高换算函数从原气象及
真实粗糙度重建，以免额外暴露风分量改变原驱动末位。使用每步真实粗糙度、
旧地表温湿和当前气象复算全部空气交换，再接 C3 和 beta。
相比直接读取已算好的风和 drag，重新计算空气交换后得到的以下误差相同。

| 量的最大绝差 | 109，96帧 | 359，96帧 |
|---|---:|---:|
| 修正风分量/速度、raero、rau | 0 | 0 |
| 网格及 PFT drag | 0 | 6.94e−18 |
| GPP（g C m⁻²） | 0 | 2.78e−17 |
| 全部 beta | 5.55e−17 | 1.94e−16 |
| rstruct（s m⁻¹） | 3.41e−13 | 1.02e−12 |
| rveget（s m⁻¹） | 3.41e−13 | 1.65e−12 |
| leaf_ci（20层最大绝差） | 1.31e−12 | 4.21e−12 |

所有 C3 活动门判断逐步相同。新增直接核查的峰值工作集分别为
362.59、353.13 MiB。报告位于 `compact_20261219/exchange/direct-{109,359}/boundary.json`，
SHA256 分别为
`78c4377b33fd8792245fcd42dce239755b51f7bfdaf5814552e858bd55e185e8`、
`03d1a40ba62578f0b16e972400b4c99678da2bc6200170c3425272e1bdb89936`。
原边界数据 SHA256 为
`dbf5a1649079dd78a3c19b912ee47b03bda4db1cc40a9e7d0401eafc9d74cdec`、
`39459c06206a526a5365c7fb215b4d8569ca5de63a59422a6111f079ee66a7da`。
两日复算验证的是各半小时条件入口的精确接线；粗糙度、叶量、土水和
温度的独立连续状态反馈仍由紧凑全模型对照检验。
## 执行

例如在研究 checkout 中运行：

```powershell
$env:PJRT_NPROC = '1'
$root = 'E:/ORCHIDEE-MAN-JAX'
$dest = "$root/outputs/research/monthly_coarse_graining/compact_20261219/exchange-repeat"
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.compact_exchange --root $root --output $dest --cpu 22
```

在`compact_20261219/frames-v2/{109,359}/boundary.npz`已有完整验证捕获时，
指定新目录、`--boundary-only`（可通过 `--sites` 单独选择站点）可直接逐项比较全部返回的 C3 和 beta、
风高修正、Louis 阻力与密度，再用重算 aero 的结果复算 C3。
