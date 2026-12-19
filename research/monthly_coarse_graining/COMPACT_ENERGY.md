# 单活跃植被的 ENERBIL 入口

`compact_energy.step(EnergyInputs(...))` 是 JAX 纯函数，将标量输入变为一个网格、裸地槽与一个活跃植被槽，直接调用原有 `enerbil_explicit_local_step`。适用范围是 PFT14 唯一活跃、`OK_LAIDEV=False`、无积雪或洪泛；PFT 身份及参数由上游 DIFFUCO/C3 输入体现，不能用于有多个活跃 PFT 的情况。`vbeta1` 保留为显式输入，避免丢掉 DIFFUCO 的凝霜分支。其他开关及边界不在此声明内。

地表温度 `temp_sol`、比湿 `qsurf` 是下一步可用的地表状态；`soilcap`、`soilflx` 须取进入本步的土热系数，交付顺序为 DIFFUCO → ENERBIL → HYDROL → THERMOSOIL，不能用本步末 THERMOSOIL 输出替换入口。`driver_air(temp_air, zlev, qair)` 仅对应非 WATCHOUT、无大气松弛驱动，返回输入气温和比湿对应的 PET/PEQ 系数，不适用于其他驱动分支。`swnet` 须由本步真实短波与地表反照率计算，不能把 `swdown` 直接当作净短波。

`bare`、`wet`、`transpir`、`transpot`、`evapot`、`evapot_penm` 为 mm/1800 s；能量通量为 W/m²，温度 K、压力 hPa。`energy_residual` 是净辐射减感热、潜热，加进入土壤的有符号 `soilflx`，减 `soilcap × Δtemp_sol / 1800`。`water_residual` 是 `vevapp` 减网格裸地、降雪、洪泛和植被湿叶、蒸腾分量；在 `valpha` 等系数不同的分支上它是差异诊断，不应预先认定为零。`bare_pft` 是对应 PFT 的裸地诊断，不应与网格 `bare` 再次相加。

原式来源：`fortran_source/ORCHIDEE/src_sechiba/enerbil.f90`，`enerbil_main` 485–545；`enerbil_begin` 735–873；`enerbil_surftemp` 927–1245；`enerbil_flux` 1367–1651；`enerbil_evapveg` 1691–1841。非 WATCHOUT 输入来自 `fortran_source/ORCHIDEE/src_driver/dim2_driver.f90` 914–920、995–1003。底层 JAX 核的 PFT1 中间诊断有未赋值的 NaN，封装只返回原网格值及活跃 PFT14 值。

合成干燥和凝露场景中，将两槽入口与相同条件的原 14 PFT 内核比较了温度、湿度、蒸发、Penman 修正和能量通量；另检查方向导数，并用 15 槽作为扩展对照。测试不能证明实际逐帧或跨日耦合等价。原有 116 字段记录缺同钟 ENERBIL 入口的 `swnet`、`emis`、PET/PEQ 系数及 beta；须使用新捕获入口和同一步原核输出验证，禁止从未来土壤状态补值。完整能量—土热—水文反馈与多年轨迹也未在此单独验证。

109 站补采的首两日 96/96 个半小时均在上述范围内；以同钟入口独立计算，与原核同钟输出比较，地温最大绝差 5.69×10⁻¹⁴ K，蒸腾 2.78×10⁻¹⁷ mm，Penman 修正后潜在蒸发 1.39×10⁻¹⁵ mm，净辐射 3.42×10⁻¹³ W/m²。最大能量残差 2.33×10⁻¹² W/m²，水账分量差 4.28×10⁻¹⁷ mm。

359 站的首两日 96/96 步同样在范围内，地温最大差为零，蒸腾差 8.33×10⁻¹⁷ mm，修正后潜在蒸发差 1.67×10⁻¹⁶ mm，净辐射差 1.14×10⁻¹³ W/m²。最大能量残差 3.42×10⁻¹² W/m²，水账分量差 7.40×10⁻¹⁷ mm。补采的逐日账与旧记录一致；原 116 字段中 `evapot_penm` 有少数数值浮点差，109 站最大 1.11×10⁻¹⁶ mm、359 站最大 5.56×10⁻¹⁷ mm，其余字段逐值相同。`outputs/research/monthly_coarse_graining/compact_20261219/energy/frames-{109,359}.json` 保存全部比较值与输入哈希。此为给定同钟入口的局部核对，不构成连续自主闭合或全季节验证。
