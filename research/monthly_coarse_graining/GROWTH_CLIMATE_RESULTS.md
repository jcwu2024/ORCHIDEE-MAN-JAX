# D4　M96 长期误差的气候、原参数与林龄关联

固定 D3 全批 `P3-m96` 第 702 步和原参数，与同一初态、同站气象的紧凑物理列比较。主分析用四模型共同严格通过的 66 个长训练站。允许微负日 GPP 的同一模型结果覆盖全部 74 个长训练站，用于敏感性核查。未纳入严格共同样本的八站中，M96 本身有两站因负日 GPP 失败，其余六站仅因共同样本规则排除。所有站都属于 D3 训练集，1961–1995 为训练时段，1996–2010 为连续时间外推。分析仅读冻结日值、年水热评分和同站外部气象。 [固定名单](LARGE_ANNUAL_MANIFEST.json) · [评价细则](LARGE_EVAL_METHOD.md)

## 哪些误差随时间积累

| 年份 | AGB / BGB 的站中位年末 MAE，t 干物质/ha | 占各站物理 2010 库存的中位比例 | 供水系数 / 土壤相对湿度 MAE | 地表比湿 MAE，g/kg | 土温 MAE，K |
|---|---:|---:|---:|---:|---:|
| 1961–1970 | 0.22 / 0.20 | 0.35% / 0.82% | 0.0221 / 0.0610 | 0.437 | 0.800 |
| 1971–1995 | 1.15 / 0.56 | 1.70% / 2.59% | 0.0149 / 0.0514 | 0.420 | 0.841 |
| 1996–2010 | 3.55 / 1.34 | 5.60% / 5.37% | 0.0324 / 0.0733 | 0.231 | 0.910 |

从训练中后段进入后 15 年，59/66 站 AGB、55/66 站 BGB 的平均年末绝差增加，供水和土壤湿度各有 48/66 站误差增加，地表比湿仅 5/66 站误差增加。除以各自物理末年库存后，两库误差随时间增加的趋势仍见于站中位数。模型的生长阶段、年代气象与训练边界重合，三个年龄段的差异需要与干预结果一起解释。有符号入口下后两段两库绝差增加的站数分别为 66/74、60/74。 [逐站分期结果](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/age_stations.tsv) · [分期统计](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/age_summary.tsv)

两种入口中，293.0-085.0、301.0-081.0、305.0-087.0 同为两库 2010 绝偏差最大的三站，误差方向有正有负。严格组排除这三站后，后 15 年站均 AGB/BGB 年末 MAE 从 5.97/2.25 降到 4.45/1.72 t 干物质/ha，2010 年的站均有符号偏差从 +0.94/+0.39 降到 +0.004/+0.052。后 15 年 NPP 平均有符号偏差从 +2.45 翻为 −1.58 g C/m²/年，站中位数分别是 −0.76 和 −0.81 g C/m²/年。两个长期库存的平均偏差应与站间分布同看。 [分期统计](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/age_summary.tsv)

## 哪些站更容易出现误差

气候最清楚的关系出现在相对库存误差上。严格组后 15 年，相对 AGB/BGB MAE 与全期平均大气 VPD 的 Spearman ρ 为 +0.40/+0.44，与年降雨量为 −0.42/−0.39。最低 VPD 四分位（≤0.624 kPa）的两库中位误差约占参考末年库存的 1.6%/1.5%，最高四分位（≥0.861 kPa）为 7.6%/6.4%。低雨量四分位（≤1,377 mm/年）为 11.6%/9.6%，高雨量四分位（≥2,534 mm/年）为 2.5%/3.1%。排除三极端站后四项相关绝对值仍为 0.44–0.48。74 站有符号入口下分别为 +0.34/+0.37 和 −0.40/−0.37。

以 t 干物质/ha 衡量时，VPD 与后 15 年 AGB/BGB MAE 关联较弱（+0.21/+0.28），年降雨量也较弱（−0.17/−0.15）。VPD、雨量与两库同段**有符号**净增长偏差的 |ρ| 均不超过 0.06。气候较干的站可以优先检查相对误差，但气候不能判断本站会过长还是少长。相对误差同时受各站物理末年库存分母影响。三极端站全年雨量 2,045–2,531 mm，VPD 0.59–0.82 kPa，也说明绝对偏差的大站并不集中在干端。

原参数对绝对库存 MAE 的单轴关联较弱。树木留存年限与后 15 年两库有符号净增偏差的 ρ 约 +0.20/+0.22，控制物理净增的秩后为 +0.22/+0.28。有符号入口复算为 +0.21/+0.21。维护呼吸参数与降雨量本身相关（+0.55），留存年限与气温季节性相关（−0.54），原参中的 VCMAX25 和 ARJV 在严格组的秩完全反向。原参、站点和气候随站变化，当前比较无法将某个原参数组合判定为误差成因。 [站级气候、原参和网格特征](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/site_features.tsv) · [关联和逐站剔除范围](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/associations.tsv)

## 水热误差怎样与碳吸收、呼吸和净增长一起变化

| 1996–2010 年，严格 66 站 | ρ | 剔除三极端站后 | 有符号 74 站 |
|---|---:|---:|---:|
| 供水系数 MAE 与 NPP 多年平均偏差的绝对值 | 0.24 | 0.25 | 0.25 |
| 土壤相对湿度 MAE 与 NPP 多年平均偏差的绝对值 | 0.27 | 0.28 | 0.27 |
| 地表比湿 MAE 与维持呼吸多年平均偏差的绝对值 | 0.40 | 0.38 | 0.40 |
| 土温 MAE 与 NPP 多年平均偏差的绝对值 | 0.16 | 0.19 | 0.17 |
| GPP 有符号年均偏差与 AGB / BGB 净增长偏差 | 0.86 / 0.76 | 0.84 / 0.73 | 0.86 / 0.75 |
| NPP 有符号年均偏差与 AGB / BGB 净增长偏差 | 0.90 / 0.78 | 0.88 / 0.75 | 0.90 / 0.79 |
| 生长呼吸有符号年均偏差与 AGB / BGB 净增长偏差 | 0.91 / 0.82 | 0.89 / 0.79 | 0.91 / 0.80 |
| 维持呼吸有符号年均偏差与 AGB / BGB 净增长偏差 | 0.50 / 0.48 | 0.49 / 0.47 | 0.42 / 0.39 |

与 GPP 持续偏差绝对值的关联最强是地表比湿 MAE（0.24），供水和土壤相对湿度为 0.15、0.17，土温接近零。控制对应物理通量量级的秩之后，地表比湿与维持呼吸绝偏差仍为 0.40。供水和土湿 MAE 与库存 MAE 几乎同量级（AGB 0.25/0.26、BGB 0.29/0.29），与净增偏差方向的秩关联绝对值不超过 0.03（供水）和 0.04（土湿）。逐站的碳账有 GPP − 维持呼吸 − 生长呼吸 = NPP，生长呼吸和净增长的正相关还反映了两者共同变化。AGB/BGB 只含规定的活体器官，净增长也取决于分配、周转和死亡。水热 MAE 只有误差幅度。过程替换才能回答某一偏差是否通过光合、呼吸及后续反馈引起库存偏差。 [逐站及统计](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/associations.tsv) · [碳库定义](carbon_pilot.py#L113)

联合目标已有日、月、年碳通量及日库存、年末库存五项，继续只增加某一尺度的库存权重未必区别短时波动与跨多年的持续净增长误差。实际目标等权汇总时期，水热对日内时段和层位也主要取均值。故应以当前两个库的分期结果衡量延长原训练的收益，再用过程替换核对是否要针对湿度、供水和碳净增做局部改进。网络有前一日供水系数、根系权重和隐状态，明确的前一日各层土壤水热库存仅在初态输入中出现部分信息。统计无法分辨每日显式水热记忆、有效降水或潮汐信息与网络容量各自的作用，尤其不能将相关最强的比湿直接当作首要改动依据。 [碳损失](daily_joint.py#L37) · [联合目标](projection_fit.py#L87) · [水热与根系损失](rooted_boundary.py#L114) · [跨日输入](large_model.py#L43) · [根权和湿度解码](rooted_boundary.py#L81)

## 复算和单位

- 先核验 `LARGE_ANNUAL_MANIFEST.json`、D3 末步与站点收据，逐站从完整无闰日轨迹复算年值。D3 发布表中 M96 的物理均值、偏差、碳 MAE 和水热 MAE 在两种入口的 50 个年度全部核对通过。每站先在期内汇总再作秩比较。输出逐一去站的 ρ 全范围、删除每库 2010 绝偏差最大三站的并集后的 ρ，以及可用时给定相应物理量级的秩残差相关。四分位仅用来报告量级，没有逐年或逐日独立样本推断。74 个站对应 74 个不同强迫网格，邻站仍可能共享区域气候。 [读取和计算代码](growth_climate.py)
- 气候从每五年封存的原半小时气象按源时钟合计，不用网络的水热输出计算气候。年雨量以已积分的 mm/步求和，温度转 °C，比湿转 g/kg，短波以 W/m² 保持，月气温气候态标准差和月日均降水变异系数表示季节性。VPD 用气温计算饱和汽压，用气压和比湿计算实际汽压，差取非负。降雨积分和气压转换在 JAX `orchestration.py::_paper_compiled_forcing_day` 11706–11725，对应 Fortran `src_sechiba/intersurf.f90` 581–586 的输入降雨积分。 [JAX 驱动](../../jax_orchidee/driver/orchestration.py#L11706)
- 原参顺序为 `VCMAX25`（µmol CO₂ m⁻² s⁻¹）、`MAINT_RESP_SLOPE_C`（原 Fortran 维护呼吸方程系数，保留输入数值）、`ALLOC_MIN`（分配比例）、`RESIDENCE_TIME`（年）、`ARJV`（Jmax25/Vcmax25 线性式截距），与源 `pft_parameters.f90` 3234–3248、4163–4169、4220–4226、4532–4538 对照。`qsurf` 是 kg/kg，`humrel` 是 0–1 无量纲（Fortran `diffuco.f90` 341、409）；`shumdiag` 是 0–1 相对土壤湿度（`hydrol.f90` 1043、9262–9268），`stempdiag` 是 K（`thermosoil.f90` 273）。归档株量已为 t 干物质/ha。GPP、NPP、两项呼吸是按年积分的 g C/m²/年。 [物理量定义](E:/ORCHIDEE-MAN-JAX/fortran_source/ORCHIDEE/src_parameters/pft_parameters.f90:3234) · [原评分方法](large_eval_core.py#L239)

在当前研究工作树用 ORCJAX 单核 18 复算。三项轻测试通过，数据读取、统计和写表共 37.0 秒，峰值工作集 424.7 MiB。以下示例将复算表写入一个新目录。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.growth_climate --root E:/ORCHIDEE-MAN-JAX --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate-reproduction
```

正式结果收据 SHA-256 为 `475e582ecfeedf1aab728a2a14a9694c2b1b05d22fbe3147282927a5c363049d`。 [运行收据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/run.json) · [完整分母与失败原因](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/coverage.tsv)

复检收据 SHA-256 为 `24f2a5caefd5d7189ab7d284ef785dda0b044c83f7fcc10ee213564d2923b683`。使用当前脚本只读复算后五份表逐字节相同。 [复检收据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/climate/recheck-01/run.json)
