# PFT14 非同化分支的反向可微保护

[实现](compact_safe_c3.py) · [原交换模块](compact_exchange.py) · [测试](../../tests/test_monthly_compact_safe_c3.py)

## 可复现的原反传故障

两个站各前两日的完整 DIFFUCO 捕获（`compact_20261219/frames-v2`），
原交换的13项下游输出分别对25个入口实数做反向 Jacobian。109的50个
非同化半小时和359的44个非同化半小时出现非有限值，坏输入列为气温
与气压；98个同化半小时的 Jacobian 有限。代表性非同化帧的正向
Jacobian 有限。本轮对原 Louis 阻力的13个实数入口所做两站96帧反向
核对也均有限。

原 `jax_orchidee/sechiba/diffuco.py::diffuco_trans_co2_outputs_from_fvcb`
3085–3125 先用 `1/gstop_m` 与 `1/gstot_m` 计算阻力，再以
`jnp.where(assimilate, ...)` 选择失活常量。非同化时两个导度为0，
正向选择失活常量正常，反传可能对未选中的倒数传播零乘无穷大。
109站全年冻存轨迹还含2580个零供水且零短波步、3245个有光零供水步。
抽取真实首/中/末暗且零供水帧（如 718654、721311、730629）时，
原函数的坏梯度输入扩展至 Vcmax、ARJV、温度生长记忆与 humrel。
`diffuco_c3_canopy_layer_integrals` 2894–2974 的光合电子输运
`sqrt(max(radical,0))` 在该条件下的 radical 恰为0，所以不能
依靠末端对失活叶片的数值掩膜保护梯度。

## 独立实现

新 `exchange(template,x)` 保持原签名及整个 `ExchangeResult`；
原交换及物理包源文件保持独立。首先调用原
`diffuco_trans_co2_activity` 2319–2397，以本步原植被、供水、光照、
生长温度与湿叶输入判定活动。原 Fortran 对应
`src_sechiba/diffuco.f90::diffuco_trans_co2` 2338–2406。
单格通过 `jax.lax.cond` 进入以下分支。

- 活跃：执行未改动的 `compact_exchange.exchange`，其中原20层 C3、
  截留、裸土限速、露水和蒸腾全部照原式计算。
- 失活：根据原 `diffuco_trans_co2_outputs_from_fvcb` 3085–3125
  与 `diffuco_c3_canopy_layer_integrals` 2940–2974 的失活初始化，
  令 GPP、gsmean、新的两类蒸腾系数和导度为0，rveget 为1e20，
  rstruct 为原 `rstruct_const`，平均和20层叶片 CI 为实际 Ca。
  原 `diffuco_inter_explicit`、`diffuco_bare_cwrr_beta` 和
  `diffuco_comb_explicit` 仍使用实际输入并计算实际限速、湿叶、
  露水、humrel 和所有最终 beta。失活分支不执行 C3 的奇异运算。

对于逐点 `vmap`，JAX 把批次条件降低为两支表达式的选择；若只写
`cond`，死分支仍可能在反传产生未定义中间量。因此仅对不被选择的
活动分支准备温暖、有光、供水充足且光合门打开的有限工作输入。
这些工作值仅用于未被选中的计算，其原入步状态、输出和导数取自
失活表达式；实测活动行使用自己的原动态模板与全部真实输入。
批量测试同时核对逐点反传和实际 `grad(vmap(...))`。单点顺序 scan
仍可跳过非同化行的 C3，批量条件可能执行两支，需据实评估吞吐。

精确静风时紧凑交换仅将入核风分量表示为 `(min_wind,0)`，因原
`diffuco_inter_explicit` 3798 以及 C3 3104 附近均使用同一风速
下限。该表示在源下限以内选择零局部风梯度并保留全部交换前向值。
原气动力学 `aerodynamics` 完全不变；合成精确静风的气动力学反传
及其相邻中性稳定度支需要独立核验。两站真实前两日气动力学已通过
原始函数的反向核查，这不保证其他时段的所有气动边界都有限。

## 验证

运行以下独立只读复算，输出保存在新目录下；不需要启动原始驱动或
多年紧凑模型。

```powershell
$env:PJRT_NPROC = '1'
$root = 'E:/ORCHIDEE-MAN-JAX'
$out = "$root/outputs/research/monthly_coarse_graining/compact_20261219/safe-c3-repeat"
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.compact_safe_c3 --root $root --output $out --cpu 22
```

合成测试覆盖正常活动、非同化、零供水、零供水暗时、夜间零有效
Vcmax、露水、零LAI和精确静风。原式与新式逐点及混合批量前向逐值
相同；全部连续输出对25个实数入口的反向 Jacobian 有限，批量反传与
逐点梯度相符。动态模板的失活常量梯度亦按解析式检验（结构阻力常数
导数为1，平均及20层 CI 相对 Ca 的总导数为21）。CPU22，ORCJAX x64，
两项测试完成，峰值工作集650 MiB。

两站已验收的两日边界均使用同一站的实际 `used_run.def` 生成动态
模板，核验存档边界摘要与source clock。全部输出（含41个连续实数
和1个活动布尔值）的逐点前向与原交换逐值相同；所有连续实数输出对25
个入步实数的反向 Jacobian 有限。

| 站点/样本 | 活跃 / 失活 | 逐点非有限梯度帧 | 批量非有限梯度帧 | 批量前向最大绝差 |
|---|---:|---:|---:|---:|
| 109 前两日，96帧 | 46 / 50 | 0 | 0 | 1.39e−17（vbeta2） |
| 359 前两日，96帧 | 52 / 44 | 0 | 0 | 0 |

对每批8帧的实际 `grad(vmap(...))`，全部输出和的状态梯度与逐点
Jacobian 行和通过相对1e−10、绝对2e−9的数值对照，最大绝差分别
9.30e−8、6.83e−7。数值差涉及不同物理单位及梯度幅度。
109全年捕获还对零供水暗时、零供水有光、有供水暗时各选首中末一帧
（共9帧）；另对真实活动入口修改6组极端输入（干暗、零Vc暗、
零Vc有光、零LAI、精确静风、凝露）。原/新逐点完整输出均逐值相同，
全部实数入口反传有限。CLI报告峰值701.33 MiB。

证据位于 `compact_20261219/safe-c3/run.json`，SHA256
`2803c6c18a2e4fdba2c039d848b01c4322a9e5d2ff0ed1742dbfb3c3d9d97a5f`。
记录原交换脚本摘要
`2fd24bbc18652061e706d9a0c7458fa83dea1288cd714e3caf13814e4791edbb`，
新安全交换脚本摘要
`0b832385a292c82d82de824a635d64241d764e6b4e239926838887af2145895b`
以及所有源捕获、配置及样本时钟。

该模块只验证光合和交换的相应局部导数；四物理参数通过碳、土水、
热及空气反馈的多年反向路径由组合模型独立对照。
