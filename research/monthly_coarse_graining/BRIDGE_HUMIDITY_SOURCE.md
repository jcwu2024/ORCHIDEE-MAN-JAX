# 地表比湿下限的物理来源与计算时钟

本次只读核对以研究树 `8a8bac4ba5c03c13e35ce9cc303384d9d0ff5777`、物理树 `6219279e75803ed1d36847771e56e18689a55001` 为依据。**在已核对的暖区单活跃 PFT14、DIM2 非 WATCHOUT 且无大气松弛的路径上，混合模型按步末气象比湿对地表比湿施加精确下限有原物理方程依据。** 这里的精确指解析公式，物理求解器本身允许浮点舍入差。

## 来源、分支与半小时顺序

- `fortran_source/ORCHIDEE/src_sechiba/sechiba.f90::sechiba_main` 997–1019 先将已有 `qsurf` 送给 DIFFUCO，再由 ENERBIL 改写它。`enerbil.f90::enerbil_main` 507–510、534–538 先求 `qair_new`，再把它传给 `enerbil_flux` 中名为 `qair` 的形参。该例程 1486–1492 的原式为 `qsurf = max([vbeta1*(1−vbeta5)+vbeta5+(1−vbeta1)*(1−vbeta5)*vbeta*valpha]*qsol_sat_new, qair_new)`。这是步末量，单位 kg/kg。`qsol_sat_new` 是按原地表静能变化线性更新的饱和比湿（`enerbil_surftemp` 1197），与当前光合按 2 米温度计算的饱和比湿来源不同。
- 物理教师采用的非松弛 DIM2 驱动在 `src_driver/dim2_driver.f90` 981、995–1003 给定 `qair=qair_obs`、`peqAcoef=0`、`peqBcoef=qair_obs`；`diffuco.f90::diffuco_comb` 3121–3122 令 `valpha=1`。代入 `enerbil_surftemp` 1041–1058、1109–1126、1197、1225–1239，记 `C=chalsu0*vbeta1*(1−vbeta5)+chalev0*((1−vbeta1)*(1−vbeta5)*vbeta+vbeta5)`。非零潜热交换时 `fevap=C*(qair−qsol_sat_new)/zikq`，故 `qair_new=zikq*fevap/C+qsol_sat_new=qair`；零交换分支直接赋 `qair_new=qair`。有大气松弛时驱动 931–963 另计算非零 PEQ_A 与 PEQ_B，WATCHOUT 则读取外部耦合系数，均须按相应源分支重新确定下限。[能量大气接口核查](../../docs/source_audits/enerbil_atmospheric_input_chain.md)
- 气象下限取 `days.air.qair[d,t]`，即生成该步末 `qsurf[d,t]` 时的实际驱动。论文执行脚本 `fortran_run_scripts/paper_250919/sen_reference_arg2_1.0_001.0-071.0/I10/S2_63.206_0.0876_0.2019_50.658/Job_001.0-071.0.sh` 43、327 指向离线 `orchidee_ol` 与 CRUNCEP 两度强迫；`src_driver/readdim2.f90::forcing_read_interpol` 1552 将相邻原气象记录线性插值。物理 JAX `jax_orchidee/driver/domain.py` 837–843、875–891 采用相同 `Qair` 插值，`jax_orchidee/driver/orchestration.py::_paper_compiled_forcing_day` 11715 传气象比湿，`compact_driver.py::collect/validate` 85–108、126–143 核验源时钟、排除 WATCHOUT 和 GCM drag 并将同一字段交给两模型。

在第 t 半小时施加 `qsurf_end[t] = max(qsurf_pred[t], qair[t])` 后，第 t+1 半小时才用这一输出进入光合。因气象会变，第 t+1 步的入口 `qsurf` 可能小于该步的 `qair`，不应使用该步气象再次裁剪入口。连续 48 步内末值、日界与年界均遵循同一滞后。首步沿用真实重启 `qsurf`（`enerbil.f90::enerbil_initialize` 263–268 只有缺失重启值才以当前 qair 初始化）。`daily_labels.py::simulate/validate` 45–64、86–88 按入口记录并核对衔接，`daily_fit.py::sample` 64–74 再恢复步末标签；`daily_boundary.py::inlet` 175–181 正是一步平移。

## 接收过程、混合网络及反传

物理模型中，`diffuco.f90::diffuco_main` 629–671 将入口 `qsurf` 用于局地 `diffuco_aero` 和 CO₂ 光合分支。`diffuco_aero` 1008–1050、1071–1144 由气象比湿与地表比湿分别构造空气、地表虚温，再影响 Richardson 数和阻力。`diffuco_trans_co2` 2267–2276 用当前气温 `t2m` 的饱和比湿与入口 `qsurf` 计算空气水汽压差 VPD。2486–2497 的 `fvpd` 还依赖气孔的供水响应；2721–2783 的 C3 Yin 方程、2820–2842 的层积分和 PFT14 盐潮控制、2896–2897 的 GPP 换算均承接该路径；2921–2969 的阻力及蒸腾 beta 另影响能量、水文与下一步供水。光合活动门由 LAI、覆盖、短波、供水和生长温度等决定（2346–2362），`qsurf` 本身不直接决定该开关。原 VPD 允许有符号值，只在 `fvpd` 的中间响应上作夹限；把 VPD 强制非负或把 `qsurf` 截到 `qsat(t2m)` 会改变源方程。

物理 JAX `jax_orchidee/sechiba/enerbil.py::enerbil_flux_local_diagnostics` 1321–1324 保留原 `maximum`，2438–2453 传入 `surftemp.qair_new`；研究教师 `compact_energy.py::_warm_step` 182–225 在零交换时先安全处理分母以避免反传 0/0，并沿用源公式。`compact_model.py::exchange_step/half_hour` 48–123、140–146、172 将旧 `qsurf` 传给 AERO/C3、更新能量水文后保存新的值。

当前 rooted 网络 `rooted_boundary.py::decode` 81–96、`architecture_model.py::decode` 19–34 使用 `qair + norm.humidity.inverse(logit)` 再施加 `0.001*softplus(q/0.001)`，保证非负并保留绝对湿度正值的平滑导数。它允许 `qsurf<qair`；旧 `daily_boundary.py::emit` 156–167 甚至只有加法残差。残差标准化在 `daily_fit.py` 87、`shared_data.py` 121 基于教师步末 `qsurf−qair`，反标准化含偏移（`daily_boundary.py` 20–28）。正值下限应作用于恢复量纲后的数值。以冻结网络现有输出作 `max(qsurf_pred,qair)` 可保留所有已满足下限的输出，受限段对网络湿度输出的导数为零，边界处不可微。若改成平滑的 `qair+softplus(residual)`，不能产生原公式的有限区间精确相等。保持硬下限的同时也应区分自身梯度通过与原物理参数响应一致。

在 signed/rooted 日循环中 `signed_rooted.py::forcing_at_dawn/advance` 15–35、39–59 先一次解码 48 行，再通过 `inlet` 送 C3，GPP 进入日碳并把末步湿度写回状态。`daily_canopy.py::evaluate` 51–168 的实际路径为入口 qsurf → `diffuco_vpd_boundary_conductance`（`jax_orchidee/sechiba/diffuco.py` 2470–2532）→ `fvpd` → 20 层原积分 → GPP/gsmean。门关闭时使用有限占位数以保留正确零输出和导数。`rooted_boundary.py` 82–90 的当天记忆及土壤湿度、根系、温度在 qsurf 变换前已经计算，同日内没有 AERO、蒸腾或水热反馈。日末 `qsurf` 作为次日第一步光合入口，修正比湿也间接经当日碳、LAI、Vcmax、覆盖和未来 decoder 输入影响后续植物、供水与神经记忆；初始记忆仍使用重启比湿（`daily_boundary.py` 87–97）。因此下限可能改变 GPP/gsmean、碳库、参数梯度与后续自主轨迹，原有根系日内递推方程维持原公式。

## 既有证据与遗漏的过程

旧 [WATER_INTERFACE.md](WATER_INTERFACE.md) §1–2 和 [ROOT_TRANSFER.md](ROOT_TRANSFER.md) §3–4 已比较直接使用上一半小时气象比湿、其他固定比湿及分时段物理残差修正的条件重放。它们保留重启入口，但并未求解由当日耗水导致的物理湿度响应。[CANOPY_BRIDGE.md](CANOPY_BRIDGE.md) 107–134、187–193 已用解析 `qair_new=qair` 恢复条件能量交换，并在 `canopy_bridge.py` 253–259、549–550 用真实地温和已复核 beta 重建步末物理 `qsurf`。B4/B4b/B4c 是物理 qsurf 全值替换，B5 Q 是受光及有供水时的水平损失（`bridge_objective.py` 90–97）。在上述基准提交的研究代码及报告中未查到同一自主 m48 权重仅施加气象下限的专门对照。下限本身不能确定超出下限的正残差大小、持续时间或其对改参产生的响应，也不补回 AERO、蒸腾、能量及日内水文反馈。故物理约束成立与能否改善参数反演是两个分别待验证的问题。
