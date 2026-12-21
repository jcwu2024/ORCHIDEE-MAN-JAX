# 土壤节点含水率、诊断湿度与下一步供水的源关系

本核对的研究起点为 `cfbe87c60e00091d21f64f6638cb20e5d6e58597`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。讨论对象为本项目已接纳的暖区单活跃 PFT14、矿质 USDA2、11 节点 2 m CWRR 路径。用封存 B3 两个延长种子的训练目录核对 021.0-111.0 和 249.0-111.0 最初六年五个参数组的已有标签。只调用原诊断函数，无时间推进、网络预测或新物理参考。

## 归档量与源时序

- `compact_model.py::Daily/advance` 37–44、224–235 将最后一次水文更新的 `fast.soil.soil.mc` 写入 `moisture`，将同一时刻的 `roots` 一同保存。`moisture` 是 11 个节点的总含水率，单位 m³ m⁻³。重启中的 `moistc` 直接进入此状态（`compact_prepare.py::initialize` 170–189）。源 `hydrol.f90::hydrol_init` 2667–2678、2810–2832 读取 `moistc`、`moistcl` 和 `us`，只在缺值时初始化。
- `daily_labels.py::simulate` 41–73 保存 `shumdiag[d,t,:]` 和 `growth[d,t]` 的当步水文输出，保存 `humrel[d,t]` 和 `qsurf[d,t]` 的当步 C3 入口。每天最后一次水文更新的 `humrel` 另存为 `next_humrel[d]`，`us[d,:]`、冠层截留 `store[d]` 也是步末值。因此 `moisture[d]` 与 `shumdiag[d,47,:]`、`growth[d,47]`、`next_humrel[d]`、`roots[d]`、`us[d]` 配对，次日第一步 C3 读取 `next_humrel[d]`。`daily_fit.py::sample` 64–74 将入口湿度换回步末标签。
- 源 `sechiba.f90::sechiba_main` 996–1019、1046–1068 按 DIFFUCO、ENERBIL、HYDROL 顺序运行。`compact_model.py::half_hour` 140–176 同样先消费上一步水状态、后求本步供水和温湿度。`advance` 207–208 在整日 48 步后更新植株。日末水状态对应更新植株前最后一次地表交换。

## 从节点含水率得到诊断湿度

当前紧凑教师 `compact_prepare.py::check_domain` 57–104 要求 USDA2、单活跃矿质土层、无冰起始态、无强制水位等，`compact_water.py` 67–89、124–155、208–232 强制使用其对应固定网格、矿质阈值和全液态条件。历史论文示例脚本 `fortran_run_scripts/paper_250919/sen_reference_arg2_1.0_001.0-071.0/I10/S2_63.206_0.0876_0.2019_50.658/Job_001.0-071.0.sh` 112、131、137、196、240 设 SOC 水文修正关闭、动态根开启、`PEAT_HYDRO=y`、`PEAT_OCCUR=n`。已接纳 JAX 运行的有效土壤泥炭分支由 `jax_orchidee/driver/orchestration.py` 95、984 固定为关闭，紧凑教师据此执行矿质分支。这里的关系针对这个有效配置，泥炭、SOC 修正、冻结、混合土壤以及其他水胁迫模式分别需要原源分支。

令 \(m_j\) 为节点总含水率，\(\ell_j\) 为节点液态含水率，\(F_j\) 为冻结比例，\(d_j\) 为源 `dz` 节点距离（mm）。源 `hydrol.f90::hydrol_soil` 6316–6328 为

\[
\ell_j=\min\{m_j,m_{cr}+(1-F_j)(m_j-m_{cr})\}.
\]

在当前无冰路径，\(\ell_j=m_j\)（实数关系）。对应正式 JAX 函数 `hydrol_mc_to_mcl` 12244–12266。`hydrol_var_init` 4062–4091 给定距离和有效阈值，在关闭 SOC 水文修正时有效与矿质阈值相同。`constantes_soil_var.f90` 260–294 的 USDA2 值为 \(m_{cr}=m_w=0.057\)、\(m_f=0.071\)、\(m_s=0.41\)、\(p=0.8\)。

定义原 `hydrol_soil` 6473–6536 的正线性层积分 \(L_j(x)\)（kg m⁻²），首层、内部层、末层分别为

\[
\begin{aligned}
L_1(x)&=d_2(3x_1+x_2)/8,\\
L_j(x)&=d_j(3x_j+x_{j-1})/8+d_{j+1}(3x_j+x_{j+1})/8,\\
L_{11}(x)&=d_{11}(3x_{11}+x_{10})/8.
\end{aligned}
\]

层厚 \(a_j=L_j(1)\) 为首层 \(d_2/2\)、内部 \((d_j+d_{j+1})/2\)、末层 \(d_{11}/2\)。因此实际诊断层液态含水率是 \(\theta_j=L_j(\ell)/a_j\)，受相邻节点共同影响。JAX 对应 `hydrol_layer_moisture_content` 7312–7342，`hydrol_soil_layer_diagnostics` 7375–7464。

记 \(S_j=L_j(\ell)\)，\(S_w,S_f,S_s\) 为各层常数阈值的同一积分。源 `hydrol_soil` 6554–6562 先计算湿度比例

\[
u_j=\operatorname{clip}_{[0,1]}\left(\frac{(S_j-S_{w,j}^{tmp})(S_{s,j}-S_{w,j})}{(S_{s,j}^{tmp}-S_{w,j}^{tmp})^2}\right).
\]

该值在 6716–6722 的全柱低残余标志下清零。`hydrol_diag_soil` 9254–9271 将它按各土壤面积加权，并转换至生长阈值范围。单矿质土柱的面积权重为一，实数关系化简为

\[
D_j=\operatorname{clip}_{[0,1]}\left[u_j\frac{m_s-m_w}{m_f-m_w}\right]
=\operatorname{clip}_{[0,1]}\left(\frac{\theta_j-0.057}{0.014}\right).
\]

这里 \(D_j\) 为 `shumdiag`，零湿和饱和生长诊断的节点加权层阈值分别是 \(\theta_j\le0.057\)、\(\theta_j\ge0.071\)。实际计算依次调用原 `hydrol_soil_layer_diagnostics` 7375–7464、`hydrol_water_stress_diagnostics` 7467–7628、`hydrol_soilmoist_aggregates` 7651–7693、`hydrol_shumdiag` 7696–7779，见 `compact_water.py::moisture_diagnostics` 124–155。两步夹限、计算顺序和精确开关以原函数为准，化简式用于解释阈值。另一个供热诊断 `shumdiag_perma` 在 `hydrol_diag_soil` 9273–9284 使用 `soilmoist/dh` 及饱和阈值的矿质换算，本路径的实数值为夹限后的层总含水率，与这里的生长湿度比例具有不同含义。

## 根系、供水速率和开关

原 `hydrol_soil` 6571–6602、6641–6672 的旧水胁迫公式在非顶部诊断层可化为

\[
s_j=\operatorname{clip}_{[0,1]}\left(\frac{\theta_j-m_w}{p(m_f-m_w)}\right),\qquad s_1=0.
\]

当层平均液态含水率达到 \(0.057+0.8(0.071-0.057)=0.0682\) 时，层供水因子 \(s_j\) 达到 1。冠层生长水胁迫的层因子则要达到 0.071 才为 1（6680–6682）。有效根系的进入权重记作 \(r_j\)。动态树根使用 \(c_j=s_j\mathbf1_{r_j\ne0}\)，若 \(\sum c_j>0\)，更新 \(r'_j=c_j/\sum c_j\)。若和为严格零，保持原 \(r_j\)。这是源 6584–6602 的严格判断，支持消失以后在同年内无法从同一动态规则重新出现。草地还存在深度条件，指数新水胁迫在 6648–6657，泥炭的动态根和水胁迫阈值亦有区别。`constantes_var.f90` 679–680 默认 `NEW_WATSTRESS=.FALSE.`，`constantes.f90` 681–682 读取配置，当前紧凑矿质调用使用默认旧公式。

同一水文末步的已更新 \(r'_j\) 给出 \(us_j=r'_js_j\)、\(humrel=\sum us_j\) 和 \(growth=\sum r'_jD_j\)，单活跃 PFT 无额外土柱加权（`hydrol_soil` 6664–6697、`hydrol_diag_soil` 9092–9110）。真实 C3 活动门是 `humrel > min_sechiba`，并受覆盖、短波及生长温度等条件限制（`diffuco.f90::diffuco_trans_co2` 2358–2364、2400）。`constantes_var.f90` 174 给 `min_sechiba=1e-8`。下一步水文 `hydrol_split_soil` 8757–8773 在同一严格 `humrel>1e-8` 和有效土面积条件下，将实际蒸腾需求乘 \(us_j/humrel\) 分配给根层。某些与蒸腾相关的 DIFFUCO beta 分支则用 `humrel >= min_sechiba`（`diffuco.f90` 1527、2956）。这些都是原浮点严格条件。

已知日末总含水率、网格、配置以及同日**已更新**的归档根权重，可以复原当末步 `us`、`humrel` 和 `growth`，并据此得到次日第一步的光合入口及层根吸水比例。只根据节点湿度无法识别根系支持历史。在同一个湿度剖面上，若两个根层具有不同 \(s_j\)，从仅剩该层的两种合法历史分别进入，就得到不同的 \(r'\) 与 `humrel`。干旱至所有 \(c_j=0\) 时保留旧分布，湿度不能确定旧分布的权重。计算绝对根吸水量还需要下一步真实蒸腾。日末的一次剖面不能确定当天另外 47 次水文更新及供水轨迹。

## 含水率边界、低残余和年度重启

`hydrol_soil` 6076–6092 明确调用较新的 `hydrol_soil_smooth_over_mcs2`。该子程序 7982–8009 扣除节点超过饱和含水率的正量，转换为水通量补偿。6183–6186 随后调用 `hydrol_soil_smooth_under_mcr`。后者 7664–7718 先自上向下、再自下向上转移残余亏缺。顶层剩余亏缺 \(E=\max(m_{cr}-m_1,0)\) 由 7720–7732 得到，`is_under_mcr = (E > 1e-8)`，7734–7745 则在所有节点减去一致的 \(\delta=Ed_2/(2z_{max}1000)\)。这一过程保持全柱水量，允许 \(m_j<m_{cr}\)。只要顶层仍有亏缺，双向扫掠后各层的实数值都为残余，随后均匀减去 \(\delta\)。在这条分支中，\(m_{cr}=m_w\)，无冰且层积分为正，故所有原始湿度和根供水因子均已为零。全柱标志开启时 `us`、`humrelv`、`soil_wet_ns` 另被清零（6699–6727），已算好的根权重和 `vegstressv` 保持原计算结果。对应 JAX `hydrol_soil_clip_over_mcs2` 12874–12903、`hydrol_soil_smooth_under_mcr` 13248–13335。

本配置的首节点间距 1.955034214 mm、总深 2000 mm，使标志的顶层阈值在平均均匀亏缺中对应约 \(4.887585535\times10^{-12}\) m³ m⁻³。由于只保存均匀扣减完成后的体积值，紧贴该极小阈值时的原顶层严格比较可能已丢失浮点信息。真实源的全柱低残余剖面本身仍足以得到上述零湿和零供水结果。若任意学习输出出现非均匀低残余剖面，原双向亏缺转移的前提未满足，不能由一个局部低节点直接替代全柱标志。

|量|本配置的源范围及状态含义|
|---|---|
|`mc` / `mcl`|紧凑教师要求有限且严格正（`compact_water.py` 277–279），源饱和上限为 0.41，允许饱和裁正的舍入。0.057 是残余再分配阈值，接受的全柱亏缺可以低于它。实数后态为全部在 [0.057,0.41] 或全柱等量亏缺至 (0,0.057)。源平滑自身没有普适零下限，异常非正解由本教师入口排除。|
|`roots`|非负、根权重和为 1，首层严格为 0，同年只能减少支持。无入水时保留旧分布。|
|`us` / `humrel`|\(0\le us_j\le r'_j\)，\(humrel=\sum us_j\in[0,1]\)，首层 `us=0`。和值允许浮点舍入。|
|`shumdiag` / `growth`|`shumdiag` 每层由源夹限为 [0,1]。`growth` 是该分布按根权重的加权均值，范围 [0,1]（允许舍入）。|
|`store`|`qsintveg`，mm。`hydrol_canop` 5046–5059 先扣湿冠蒸发、加截留雨，5076–5082 以 `MIN(qsintveg,qsintmax)` 限定上边界。`slowproc.f90::slowproc_derivvar` 2667–2671 给容量 `qsintcst*veget*lai`。原式没有零下限，已有教师标签有负值（下节）。末步容量按交换时的植株确定。|
|`limit` / `ae`|前一步裸地蒸发 beta 与裸土通量，分别为无量纲 [0,1]（`hydrol_soil` 7130–7163）及带符号 kg m⁻²/步（`hydrol_split_soil` 8677–8723）。`ae` 无单纯由土壤含水率给出的固定范围。`limit` 的实际值还依赖原虚拟蒸发积分和大气蒸发需求（`compact_water.py` 170–189、234–250）。|
|`qsurf`|单独的地表能量输出，已验证的离线源分支有步末气象比湿下限。见 [BRIDGE_HUMIDITY_SOURCE.md](BRIDGE_HUMIDITY_SOURCE.md)。|

论文示例脚本 313–327、339–342 每年将重启输出移到下一次输入、读取下一年度强迫并重新启动。`sechiba.f90::sechiba_initialize` 634–675 首次初始化能量与 HYDROL，`hydrol_initialize` 659–676 调用 `hydrol_init` 和 `hydrol_var_init`。`hydrol_init` 2667–2678、3040–3074 阅读并保留已有 `mc/us/humrel`，仅缺失时重建。`hydrol_var_init` 4097–4143 由 `humcste` 与活动层深度初始化根分布（首层为零）。紧凑教师 `compact_prepare.py::reset` 208–255 同样重置 roots 并恢复温度诊断，水状态的 `mc/us`、入口 `humrel/qsurf` 继续携带。225 行的诊断重算只取供热所需的 `agg/shumdiag_perma`，没有用重置根提前替换入口供水。到年后第一个 HYDROL 末步才用初始化 roots 更新下一步 `us/humrel`。因此回代前一年末供水时使用上一末步的 roots，年界新 roots 从该年首次水文更新开始起作用。

## 从节点水量映射的有限精度检查

源 `hydrol_soil` 6300–6314 将所有诊断层水量积分求和。可用同一积分的节点存储权重 \(a_j=(d_j+d_{j+1})/2\)（边缘缺项设零）写为 \(\sum_j a_jm_j\)，见 `water_ledger.py::weights` 42–45。节点水量 \(V_j=a_jm_j\) 与 `mc` 向量实数上可互换，单位 mm 或 kg m⁻²。诊断层水量 \(S_j=L_j(\ell)\) 则含相邻节点贡献。知道单个全柱水量 \(\sum V_j\) 无法确定垂直诊断湿度。

在 021 和 249 的已有 21,900 个日末，直接使用存档 `mc/roots`，在 ORCJAX 双精度调用原 JAX 诊断函数。传入末步已更新根权重并关闭再次动态根更新，使诊断使用实际根权。全柱低残余标志未另行传入，以核对其在这条物理路径上的诊断冗余。两个 B3 延长种子的封存训练目录及参数组标识均核实，未读其预测数组。最大绝差如下。

|训练站|`shumdiag`|`humrel`|`growth`|`us`|末步全11节点低残余日数|
|---|---:|---:|---:|---:|---:|
|021|2.22e−16|2.22e−16|2.22e−16|1.11e−16|74|
|249|2.22e−16|2.22e−16|2.22e−16|1.67e−16|2221|

两站共 240,900 个逐层湿度及 `us`，21,900 个 `humrel` 和 `growth`。正湿、`shumdiag==1`、正生长、生长满值、正 `us` 和 `humrel>1e−8` 均无离散差异。所有严格低于残余的日末均为全柱 11 节点低残余，组内节点差最大 6.94e−18，全部有显著均匀亏缺且原湿度、供水和增长均精确为零。021 的 `mc` 范围 0.05697537–0.36031924，249 为 0.05690870–0.34092562。年界根支持恢复合计 300 个，在非年界恢复数为零。所有 21,890 个跨日供水衔接（其中 50 个年界）逐位一致。两个站的 `store` 日末最低分别 −0.01830、−0.07007 mm，与原冠层方程缺少零下界一致。

再做纯浮点表示往返，使用源节点权重计算 \(V_j=a_jm_j\)，随后 \(m_j'=V_j/a_j\)，再以同一原 JAX 诊断函数比较原标签。240,900 节点值中 31,165 个往返后不完全相同，最大改变量 5.55e−17。重算值与教师的最大绝差为 1.78e−15。此批所有上述湿、全湿、供水和 C3 硬门仍精确相同。数值证据为这些归档日末。由于 \(L_j/a_j\) 的非负权重和为 1，实数层平均含水率的误差至多为相邻节点最大误差，超过这一误差界的阈值距离才保证分类稳定。临近阈值的预测水量和浮点往返都可能改变严格正值、C3 活动和不可逆根支持判据。特别是全柱候选根权和刚好为零时，任意小的正候选可触发归一化和支持删除。正值门附近需使用已知网格和实际预测的 `mc` 调用原物理函数，保留其严格计算顺序并验证开关。

现有 `rooted_boundary.py::decode` 81–96 的剖面由湿度门与正值网络头直接预测，辅助 `moisture` 在 95 行由 `sigmoid(aux)` 得到并在 136 行计算日末节点含水率损失。自主 `signed_rooted.py::advance` 39–59 未将它作为土柱水状态携带。日末 `mc` 只对应当天最后一行湿度标签。要恢复其他日内水文量还需要每半小时的含水率演变，且节点水量状态不会自行给出 AERO、ENERBIL、土壤导水、蒸发、排水、冠层截留和土温的实际演变。因而诊断关系本身只闭合同一时刻的水分诊断量，水量守恒及长期重演需要另有通量和状态证据。

## 可复核材料

源文件 SHA-256、两种子 B3 目录凭证、训练标签与逐臂元素级控制均在 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/soil/source/volume/run.json` 中。原无水量往返的首次结果和当时程序原文留于父目录。两个纯标签诊断工作分别用 17.95 与 17.63 CPU 秒，峰值 369.2 与 382.7 MiB（ORCJAX 单 CPU18）。[原检查和最终体积往返输出](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/soil/source)。

执行时从研究 checkout 使用 `conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_soil_source --root E:/ORCHIDEE-MAN-JAX --trace E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/trace --cache tmp/bridge_traces/cache --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/soil/source/volume --cpu 18`，双精度 CPU，OMP/MKL/OpenBLAS/PJRT_NPROC 各为 1。独立原始标签核对脚本见 [bridge_soil_source.py](bridge_soil_source.py)。
