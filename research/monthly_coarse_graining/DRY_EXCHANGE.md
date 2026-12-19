# 日内截留、实际扣水与残余水门

`dry_exchange.exchange(site, plant, air, humrel, canopy, store, previous_rstruct,
temp_sol_old, speed_drag, evap_bare_lim, energy_exchange, ae, soil_mm, discharge,
*, restrict=True)` 的前十一项与 [flux_day.py](flux_day.py) 一致。`ae`
是前一步实际裸土蒸发、`soil_mm` 是入步土柱总水量，均为标量 mm。
每个动态入步条件为48个半小时。`discharge(i, available)` 接收0基
步索引和当前步扣除实际蒸发/根吸之后的水量，返回当前步 `runoff,
drainage, under`，单位前两项 mm/半小时，第三项布尔量。外部调用
者确定该总水量诊断、排水及其物理可行域。

输出为 `DryExchange`，所有字段均有48个半小时。`flux` 沿用
`flux_day.Flux`，`ae`、`uptake` 是实际扣水；`soil_mm`、`runoff`、
`drainage`、`under` 是当前步结算结果。`humrel`、`active` 是实际
进入 C3 的供水及活动门，`rstruct` 是当前步实际生成的结构阻力，
可供下一步 INTER 使用。

首步完全使用调用者传入的 `humrel`、裸土蒸发限制、冠层状态，
INTER 使用上一日末的实际 `previous_rstruct`。其后若 `restrict`
开启且上一半小时 `under=True`，当前入步供水和裸限严格为0、
`active=False`、当前结构阻力为 `rstruct_const`，并使本步气孔
导通量为0。当前步残余门影响下一步。关门后 INTER 仍使用前一步
产生的实际结构阻力，允许截留蒸发或暖露。开启状态在后续恢复时
恢复使用调用者给出的逐步入步条件和冠层解。

顺序沿用 `flux_day.exchange` 的 INTER、C3 蒸腾 beta、BARE、COMB、
储水和穿透雨；复用 `_limited_beta` 的小正截留库稳定导数。下一步
递推实际阻力、截留库、实际裸蒸发、土水量及残余标志。复用
`compact_water.split_evaporation` 的原裸蒸发分配门、`humrel > 1e-8`
单活跃土块根吸门。每一步水量按如下固定顺序计算。

```
available = soil_mm + ground - ae - uptake
runoff, drainage, under = discharge(i, available)
soil_mm = available - runoff - drainage
```

负蒸发、暖露和负水余量保留原符号，未增添库存裁剪。下一日由调用者
传入 `flux.store[-1]`、`rstruct[-1]`、`ae[-1]`、`soil_mm[-1]`，并由
上一日末真实状态形成下一日首步的供水和裸限等边界。此处不重复计算
其日际条件。

## 源依据和适用范围

- `src_sechiba/diffuco.f90::diffuco_main` 659–709：INTER 后计算 CO2
  交换、BARE、COMB。`diffuco_inter` 1474–1539：湿比例、上一
  结构阻力、估计蒸发及截留水量限制，供水门 `>= min_sechiba`。
- `diffuco_trans_co2` 2327 行重置非活动源结构阻力，2358–2364 的
  供水活动门严格 `> min_sechiba`；2947–2966 的气孔传输和蒸腾
  beta 门 `>= min_sechiba`。此接口调整由真实入步不足水导致的
  活动门，原预计算 C3 其他活动限制仍然保留。
- `diffuco_bare` 1669–1685：CWRR 裸地蒸发限制和可用 beta；
  `diffuco_comb` 3126–3149、3157–3183、3212–3254：暖露回灌
  冠层和裸地、饱和空气蒸腾清零。相应主 JAX 原函数为
  `diffuco_bare_cwrr_beta`、`diffuco_comb_explicit`。
- `src_sechiba/hydrol.f90::hydrol_canop` 5048–5086、5109–5112：
  截留扣水、降雨、最大截留量及穿透雨。`hydrol_split_soil`
  8695–8723：依前一步实际蒸发、裸地比例和裸限的原扣水比例；
  8737–8769：根吸使用严格正供水门，暖域单位面积单活跃土块的
  总根吸等于该 PFT 蒸腾（允许根层求和舍入）。
- `hydrol_soil` 6186 调用原残余水阈值处理，6699–6725 将
  `is_under_mcr` 对应根水和土壤/植被供水设为零，7159–7163
  设置下一半小时裸土限制为零。这是半小时后一步门的依据；本接口
  采用调用者的土柱总量 `under` 诊断及排水函数，计算成本和状态数
  均为标量回路，完整 CWRR 的层水扩散、冻结、氯盐和能量过程不在
  该接口的计算范围内。

图谱在当前研究 checkout 滞后，项目 `E-ORCHIDEE-MAN-JAX` generation
`u5bd023e1b3be67abg2` 的这些研究路径缺失、Fortran 子树排除，
主包若干调用未解析。上述相关源码已在研究 checkout 或物理 Fortran
参考树直接回读。

## 合成验证

仅使用手工构造的暖域单活跃土块48步边界，无真实面板数据。测试覆盖
七项。

- 开启/关闭限制模式中的全开基线相对 `flux_day.exchange` 和
  `daily_evap.split` 的每字段绝对误差在1e-12内。关闭限制时仍逐步
  返回实际排水和残余标志，供水/活动/阻力保留原值。
- 人工关闭及恢复产生恰一半小时延迟，与将相同有效入步供水、裸限
  及阻力传给原交换函数的参考轨迹一致。验证实际上一半小时阻力
  影响本步湿蒸发，并保留严格零活动、零根吸。
- 实际 signed 土水亏损触发下一步关门，负总水量保留，无额外水源，
  关闭后无雨无露时实际裸蒸发和根吸均为零。
- 暖露时即使关门，负湿蒸发、负裸蒸发依原路径更新截留库与土水。
  蒸腾为零，截留加土柱总水闭合误差在1e-12内。
- 日际通过真实末状态继续换算，首步使用调用者的新入口。
- 平滑区的初始截留库、结构阻力、实际蒸发、总水量及能量尺度五
  方向的 JVP/VJP 点积一致，中心有限差分通过。离散门切换点不属于
  该局部导数结论。

ORCJAX x64、CPU22、PJRT/OMP/BLAS 单线程，七项单元测试全通过
（29.78 s）。运行时 `sys.executable` 为
`C:/Users/admin/.conda/envs/ORCJAX/python.exe`，`jax_orchidee.__file__`
来自指定研究 checkout。运行代码起点 HEAD
`37d1fd69a9c5a014ea17dcccd98dfc45e29df7e7`。

验证后对两个 Python 文件仅运行 Ruff 格式化，其后 `ruff check`
和 `ruff format --check` 均通过。最终候选脚本 SHA256
`b7ca2c8e0afd39d0c3aecb5c9c17109d852f3751aa808f05e6bab5a840463a78`，
测试 SHA256
`2c8c628bc8a2743d3614d7d69bf98c6e0d681ea245f07c4ef58fcde7dfc8de76`。
可在研究 checkout 内使用以下命令复现合成测试。

```powershell
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
conda run -n ORCJAX --no-capture-output python -B -c "import psutil,sys; psutil.Process().cpu_affinity([22]); import jax_orchidee,pytest; print(sys.executable,jax_orchidee.__file__,flush=True); raise SystemExit(pytest.main(['-q','--basetemp','tmp/horizon_20261219/dry-exchange/pytest','tests/test_monthly_dry_exchange.py']))"
```
