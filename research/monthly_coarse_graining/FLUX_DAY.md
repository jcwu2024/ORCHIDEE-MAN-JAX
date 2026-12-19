# 日内截留与蒸腾算子

## 极干时的求导与守恒控制

原算子版本在提交 20e5e8c7。用 [自推反馈模型](FLUX_MODEL.md) 的零连接初值复测时，313.0-079.0 首年的前向量全部有限，但反传失败。将每天的轨迹入口保持不变，只分别对当天初始冠层存水求湿蒸发、蒸腾和末存水之和的导数，365 天中只有第 244 天出现非有限结果。该日有 36 步的正蒸发估计量小于 1e−154 mm。第 37 步入步存水 3.73e−179 mm，估计量 1.40e−179 mm。在 x64 下直接微分比值会用到估计量的平方，极小量下溢后，即使未选中的分支也能污染反传。

正向仍按源次序计算估计量，保留严格正门、严格小于一的比值门及其乘法。设存水 S、初始湿 beta 为 b、蒸发估计 E = Δt · b · 风速阻力乘积 · 空气密度 · 饱和比湿差。限水时的 b · S/E 可消去 b，故在该分支对 S/(Δt · 风速阻力乘积 · 空气密度 · 饱和比湿差) 求导。其余分支直接对 b 求导。开关本身不微分。没有增加存水下限，也没有替换非有限梯度。

修后该日导数为 0.6001891905，全年无非有限日。用初始量 0.06、1.4e−154、1e−179、1e−297 以及限水和不限水两分支，对六个独立乘数验证前向逐值相同、解析方向、JVP、VJP 和相对中心差分。另核对真实 48 步算子极干无雨下的闭合切线。共 13 项单测通过。

首站全年重放在同一 CPU14 再跑。原标签误差、原条件链误差、全部零门、湿通量差异案例和 JVP/VJP 与下文原测记录相同。新算子 SHA-256 为 534e0060acbce30d87b14d955db41e70d5b435c1ba45059ce961f95292711610，同级 flux_day/derivative/run.json 摘要为 bbc9bd8b5cba7dcdcc9bd98a71499a7e8963097696de329549ea8f81440efbb7。早期运行记录仍按各自的源码字节保留。

## 物理接口

`flux_day.exchange(site, plant, air, humrel, canopy, store, previous_rstruct, temp_sol_old, speed_drag, evap_bare_lim, energy_exchange)` 按 48 个半小时执行原暖域单活跃 PFT14、单矿土块的截留、蒸腾和裸土通量分配。它接收 `canopy_bridge.evaluate` 已计算的一日真实 20 层 C3 结果，不重新运行 C3；只在 `lax.scan` 里携带一个冠层水标量。日终传 `result.store[-1]` 和 `canopy.rstruct[-1]` 给下一日，水量不能每天重置。

`store`、`previous_rstruct` 为日初标量；其余逐时变量为 `(48,)`。`temp_sol_old` 是入步旧地表温度 K，`speed_drag` 是源的有下限风速乘阻力系数，`evap_bare_lim` 是入步裸土限制，`energy_exchange` 是**尚未乘 `(1-vbeta1)`** 的有符号每步 ENERBIL 通量因子。输出 `Flux` 的 `transpir`、`wet`、`bare`、`ground`、`store` 和 `balance` 均为 `(48,)`，单位 mm/半小时；`store` 是每步末状态，`balance` 是 `新存水−旧存水+wet+ground−rain`。另返回源组合后的 `vbeta1`–`vbeta4` 便于诊断。严格使用源阈值，允许露及其他负通量；不对微小存水做人为截断。

公式顺序是 DIFFUCO_INTER（旧 rstruct 与入步存水）→ 给定 C3 阻力的蒸腾 beta → DIFFUCO_BARE → DIFFUCO_COMB 的露/霜和总 beta 门 → ENERBIL 蒸腾/湿/裸通量 → HYDROL 冠层截留与落地水。原始依据分别为 `diffuco.f90::diffuco_inter` 相关截留门、`diffuco_trans_co2` 2915–2969、`diffuco_bare` 1670–1685、`diffuco_comb` 3126–3267；`enerbil.f90::enerbil_evapveg` 1790–1841；`hydrol.f90::hydrol_canop` 5030–5083。饱和湿度、空气密度和 C3 阻力因子先矢量计算；INTER 的存水限制与冠层更新逐步计算。植被/土块、雪、冻结等范围以已有紧凑物理分支为准，当前函数不能单独替代完整能量、土壤水或全球模型。

## 一年回放和严格门限制

只读取固定训练面板 `021.0-111.0` 的 base，以及 `canopy_bridge/training-year-exact` 的 365 日已存条件边界。植物量、入步湿度、能量和大气阻力均为条件输入，初始截留量从原初态开始独立自滚全年；不读测试、验证或混合臂。已存边界没有可识别的每步原始 HYDROL `evap_bare_lim`，回放采用从已存裸蒸发反解的**有效 post-COMB beta**，仅在能量可识别时作为条件值；这不是可自主预测的裸土水限制，也不构成闭环模型评估。

对原本保存的标签，17,520 步蒸腾、湿蒸发、裸蒸发最大绝对误差依次为 `4.85e-14`、`2.75e-13`、`1.76e-17 mm`，三者精确零标记差异均为 0；日末存水最大差 `1.32e-15 mm`，入步存水最大差 `2.74e-13 mm`，冠层账最大残差 `8.89e-16 mm`。全年有 252 个负湿通量和 9,579 个蒸腾零步；跨日连续回放。标签只保存日末存水，落地水则对照逐步完整源链计算，最大差 `7.04e-14 mm`。人工单元测试另外覆盖原输入零存水的严格零门、暖露负湿通量、满冠层溢流和跨日交接。

完整源链逐步条件比较使用保存/重建的 `store_in`、`rstruct_in` 和边界，重新执行 `compact_safe_c3.exchange` 的真实 C3、原 beta 组合及 `compact_water.interception`。其与自滚预测的最大绝对差：蒸腾 `4.83e-14`、湿 `7.31e-14`、裸 `1.50e-19`、步末存水 `2.34e-13 mm`，但湿通量精确零门有 **4 个差异**。这些发生在第 317 日第 5–8 步：条件源采用从标签湿通量回放的入步存水约 `-1e-17`，自滚值约 `+1e-18`；源的严格 `store>0` 让前者为零、后者产生约 `3e-19` 至 `6e-18 mm` 的正通量。原保存标签的零门与自滚结果一致，但源条件比较的四个差异仍保留在 `wet_gate_cases`，不能称为逐位或所有输入完全一致。未使用人为容差夹零；如需判定此极小符号由哪一级运算顺序造成，需额外获取源每步真实进入存水和完整未恢复的能量边界，当前重建边界不足以区分。

## 运行、梯度和成本

固定源码 `flux_day.py` SHA256 `03d8829a75be0b46007d330e788ca964ce3b8946d838ab2219edea84db96776e`。Windows、ORCJAX Python、JAX CPU x64、单逻辑 CPU 14，`PJRT_NPROC=1`、OMP/BLAS 单线程；JIT 一年嵌套扫描编译 2.23 秒，执行墙钟 36.1 ms，整个验证进程峰值 455.97 MiB。固定第一日边界、以日初冠层水为变量的 JVP 与 VJP 点积差 `2.22e-16`，二者均有限；这只验证所选平滑点的导数一致，严格门位置的导数另需特别处理。

以同一第一日、JIT 预热后交错执行 5 组各 100 次，中位墙钟 `flux_day` 为 0.645 ms/日，条件完整源链为 1.127 ms/日。前者接收已算好的 C3，后者重新计算 C3 且使用记录的逐步存水，两者工作量及因果状态不同；不能将比值当作完整日模型加速比。原始样本、输入、源码哈希、逐门差异及运行环境见 `outputs/research/monthly_coarse_graining/shared_20261219/canopy_bridge/training-year-exact/flux_day/final/run.json`，SHA256 `ab4ce13f4e0afe00f38b5f43bedbc862239625a43a818609884945c469e65fb8`；保留第一轮 `flux_day/uncorrected/run.json`。

在研究工作树设定上述环境后，可用 `conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.flux_day_check --root E:/ORCHIDEE-MAN-JAX --panel E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel --cache tmp/horizon_20261219/flux-day/cache --boundary E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/canopy_bridge/training-year-exact --output <新的空输出目录> --cpu 14` 复算。只消费原有文件，不重跑教师。
