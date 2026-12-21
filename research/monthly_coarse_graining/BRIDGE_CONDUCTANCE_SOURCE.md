# B11 气孔导度作为日内水热条件修正的物理依据

只读核对研究树 `adfc9d4d5f4a6711654e42b08d256306b0e95c6e`、物理树 `6219279e75803ed1d36847771e56e18689a55001`。依据当前单活动 PFT14、暖区、单矿质土块、USDA2、非大气耦合路径。以下原方程可以解释 `gsmean` 为何携带水热响应信息。候选的两次日内 C3 与神经修正仍需独立验证。

## 导度的含义与原交换过程

`fortran_source/ORCHIDEE/src_sechiba/diffuco.f90::diffuco_trans_co2` 2775–2783 根据 Yin 方程计算叶片 CO₂ 气孔导度 `gs = g0var + (assimi+Rd)/(leaf_ci−ci_star)*fvpd`（分子绝值低于门限时取 `g0var`）。2820–2825 将 20 个原光学层中实际参与计算的 `gs` 乘对应 `ΔLAI` 并累加为 `gstot`。2884–2885 赋值 `gsmean=gstot`。因此 `gsmean` 的源单位为 mol CO₂ m⁻²(PFT 地面面积) s⁻¹，是冠层积分而没有再除 LAI、乘 `veget_max` 或乘时间步长。该文件 2087 的形参注释写 umol，与 398、2884 及随后 2915 的 mol/m²/s 换算不一致，应按实际计算和赋值判断。它不是蒸腾通量。

原有硬活动门依据 LAI（自然植被 >0.01）、正覆盖及最大覆盖、短波、入口 `humrel` 和允许的生长温度（2346–2362）。非同化时 GPP、gsmean、蒸腾 beta 初始化为零（2284–2292、2327–2328）。有活动时，VPD 由入口 `qsurf`、当前气压及 2 m 温度的饱和湿度计算；原 `fvpd`、`g0var` 及光合能力同时受供应水限制（2267–2276、2470–2497、2545–2550）。PFT14 盐度与潮淹的直接控制只乘入已经积分的 `assimtot`（2834–2844）。其后的 `gsmean` 仍取原积分，GPP 另作碳量、面积与半小时时间换算（2896–2897）。盐潮系数于首次调用计算，潮淹受原根系分布、潮位与通气根生物量影响（`diffuco_main` 445–622），在连续研究路径按年界恢复（`daily_reduced.py::annual` 63–80）。盐潮仍可经过去碳和冠层状态间接改变后续导度。

原半小时顺序（t 表示当前步）如下。

1. `sechiba.f90::sechiba_main` 997–1019、1049–1072 先 DIFFUCO、后 ENERBIL、再 HYDROL。DIFFUCO 本步从旧 `humrel`、`qsurf` 和地表状态、当前气象、本日冠层求 GPP/导度；截留计算先读取旧 `rstruct`（`diffuco_main` 659–671，`diffuco_inter` 1496–1498）。
2. 同一个 `gstot` 在赋 `gsmean` 后才按 `k=mol_to_m_1*(t2m/tp_00)*(pb_std/pb)*ratio_H2O_to_CO2` 转为水汽导度 m/s。顶叶导度按同一因子与 `laitab(ilai+1)` 换算得到 `gstop`。用 `rveget=1/gstop`，`rstruct=max(1/gstot_m−rveget,min_sechiba)`，故 `gsmean` 一项仍缺顶叶及冠层层数信息（2915–2931）。之后由实际风速、拖曳与两类阻力求 `C=1/(1+speed*q_cdrag*rveg_pft*(rveget+rstruct))`，用湿叶截留比例及其剩余交换量求 `vbeta3=veget_max*(1−z)*C+min(vbeta23,veget_max*z*C)`（2935–2969）。无供水门、湿冠层、旧地温饱和湿度低于气象比湿时的凝露/霜、总 beta 极小清零都能限制输出。`diffuco_comb` 3237–3267 在凝露时清零实际蒸腾及 `humrel`，且 `vbeta=vbeta4+sum(vbeta2)+sum(vbeta3)`。供水及蒸腾判断有先后。
3. ENERBIL 接受 **beta 系数**，本步重新平衡能量。对自然植被，`enerbil.f90::enerbil_evapveg` 1807–1832 以 `transpir=1800*(1−vbeta1)*(qsol_sat_new−qair_new)*rau*speed*q_cdrag*vbeta3` 得到每半小时网格蒸腾 mm，气孔导度自身无法决定实际耗水。`enerbil_flux` 1486–1492 由总 beta、新表面饱和湿度和气象下限诊断本步末 `qsurf`。见 [比湿源核查](BRIDGE_HUMIDITY_SOURCE.md)。能量计算还依赖旧地表温度、土热通量、长短波、湿叶及裸地蒸发等。
4. `hydrol.f90::hydrol_main` 1233–1283 先结算湿叶与降雨截留，再送蒸腾等通量入土壤。`hydrol_soil` 5698 调 `hydrol_split_soil`，后者 8737–8773 按**入口**的 `us/humrel` 和土块面积分摊蒸腾到各层；5958–6004 的水分矩阵扣减实际根吸收。随后 6584–6685 由新的层湿度更新 `nroot`、`us`、供水和生长水分指标，保持原年内失去根层后不可恢复规则；6699–6714 对低于残余含水量的土块清零用水，`hydrol_diag_soil` 9043、9106–9107 汇总供水。新 `humrel`、新 `qsurf` 进入 t+1 步光合，新 `rstruct` 进入下一步湿叶交换。年界重置根权，仍从前一步携带光合供水、取水系数及比湿（`compact_prepare.py::reset` 208–225）。

JAX 保留上述方程：`jax_orchidee/sechiba/diffuco.py` 2765–2773、2942–2947、3085–3125 分别计算叶片 gs、冠层积分、阻力和 beta；`compact_exchange.py` 187–208 同时返回原 `gsmean`、转换后的两类导度、阻力及组合后的 beta；`compact_model.py::exchange_step/half_hour` 48–123、140–189 按同钟先交换及能量、后水热过程，并在 `Fast` 写回地温、比湿、`rstruct`、供水。`compact_water.py` 124–154、264–320 按旧根吸水系数结算蒸腾，再计算新湿度与根权。在研究 `daily_labels.py` 45–68 中，`gsmean` 与 GPP/蒸腾为本步结果，h/q 为同一步的入口，`next_humrel/next_qsurf` 保存当日日末。可直接按原半小时对齐这些量。

## 两次 C3 的适用含义

源 VCMAX25 通过 `stomate_vmax.f90::vmax` 320–356 的叶龄效率加权影响有效 `vcmax`，`stomate.f90` 4566–4570 写入 `assim_param`，下一日 DIFFUCO 2240–2246 读取；2453–2472、2545–2550 同时进入羧化、电子传递和叶片呼吸。因而 `assimi`、`gs`、阻力、总 beta、能量及后续供水均可能响应 VCMAX25，但每步作用还受上述活动与耗水条件限制。现有混合日碳 `feedback.py::canopy` 32–36、`compact_carbon.py` 213–215 与有符号 `negative_gpp.py` 55–66 同样在日末重算有效 Vcmax，相同初态的首日不应提前注入新参数计算出的 Vcmax。原 M48 已在 `daily_boundary.py::canopy` 66–84 把日初有效 Vcmax 输入网络。

在现有 `signed_rooted.py::forcing_at_dawn/advance` 15–35、39–59，M48 一次给出 48 行步末场，再经 `daily_boundary.py::inlet` 175–181 平移 h/q 后调用 `daily_canopy.evaluate`。原 C3 返回 `gsmean`（51–168），`gs_sum` 仅写入诊断，日内神经水热不会消费实际导度。B11 的候选在首次场上按同一日初植被与本条轨迹携带的前步 h/q 进行 C3（序列首步用原重启），得到 48 个 `gsmean`，将其连同气象及首次预测供给修正网络，再用修正支路自己的前一步 h/q 和修正后的步末场、同一份日初植被重算 C3。日碳仅更新一次，使用复算 GPP 和相关修正场，两条支路分别携带自己的根和水热状态，只有模拟首步共享原重启的供水和比湿。若修正湿度剖面，应保持 `rooted_boundary.py::uptake` 65–78 的根系支持、光合供水与生长供水共同一致。直接修正 h 而未重算相应剖面/根权会留下不同的物理状态定义。

`gsmean[t]` 表示第 t 步交换，可用于估计从该步末开始的水热变化。首次 C3 使用的 h/q 仍是候选场，修正后再次计算的气孔值可能不同；如果校正器使用当天所有 48 个导度去改前面时段，结构是在全天已知气象上的一次联合修正，源模型实际每半小时的因果水量结算不自动成立。哪段参数灵敏度新增由网络学习决定，若求导保留首次 C3 到修正场的链路则存在显式导度中介。它也受活动门、硬根支持、叶层阈值、凝露、下限和导度极端值影响。仍需实测自身梯度、原物理响应和回代、额外算力及训练稳定性。

## 既有验证与风险

- [DAILY_CANOPY.md](DAILY_CANOPY.md) 的 336 半小时条件核对覆盖原 GPP、gsmean 和方向导数，与完整交换通过已记录的局部比较。原 [CANOPY_BRIDGE.md](CANOPY_BRIDGE.md) 还实现了导度、顶叶和结构阻力、蒸腾及能量湿度接口；在给定必要条件的七日局部比较和训练站 021 原配置完整一年中核对过蒸腾及步末比湿。该年使用了已记录地温、湿叶和裸地等边界，不能据此判断 B11 的自主预测已验证。早期 [CAUSAL_WATER.md](CAUSAL_WATER.md) 使用导度和气象作岭回归估计蒸腾，同样是另一种结构。
- [INTRADAY_RESULTS.md](INTRADAY_RESULTS.md) 已在训练域 58 站、固定 ARJV 的同初态物理三臂看到首日相同、第二日持续增加 VCMAX25 后蒸腾响应及后续连续供水变化。供水门不变但幅度变化的日子贡献相当部分历史混合 GPP 响应误差，支持考察连续导度信息。该检验没有把同现误差归给单一因果分支。
- [DAILY_REPLAY.md](DAILY_REPLAY.md) 原始 gsmean 超过原绝差门，且记录了 `leaf_ci−ci_star` 接近零放大的标量/矢量舍入差。某源记录导度约 6.96×10⁶，远大于通常尺度。`gs` 公式没有对该分母作新的最小绝值保护（`diffuco.py` 2769–2773）。B4 [条件替换](BRIDGE_SWAP_RESULTS.md) 中导度也有超门限差，原先作为未反馈诊断单独保留。B11 将其引入预测时需核对完整导度范围、零值和有限性、所用输入变换及梯度传播。任何缩放或变换须明确记录并与原尺度核对，不能暗改、裁剪源光合算式后声称等价。原阻力/交换映射对很大的正导度具有不同敏感性，网络直接使用 gsmean 未必自动获得这种性质。
