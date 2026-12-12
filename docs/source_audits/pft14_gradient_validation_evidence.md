# PFT14 参数梯度验证的补充结果与复算记录

本文保存站点实测数值、已知差异、源码版本和复算入口。可供论文引用的实验设计与计算公式见[参数梯度验证方法](pft14_gradient_validation.md)。

记录截至 2026-12-12。研究问题是红树林参数的小幅变化如何影响 GPP、NPP、地上生物量（AGB）和地下生物量（BGB），以及同一导数能否用于估计参数。原 Fortran 提供选定活动过程的独立参照。全年及跨年的参照来自普通 JAX 模型在正、负参数扰动下的实际积分。合成观测另用于检验参数能否找回。

## 可复现的实验定义

- **站点和版本。** 主站 `359.0-071.0`（179°E、19°S）从已验的 1962 年末状态 `k35040` 开始，使用论文校准、1963 年 CRUNCEP 气象与 318.57 ppm CO₂。每年 365 日，每日 48 个半小时，1963 年末为 `k52560`。环境为 Windows、ORCJAX、JAX/jaxlib 0.10.1、CPU x64。过程及全年实验固定 `6cd1b09f`，其生产源码与 `54eb05b9` 相同。跨年修复及校准试验使用 `c18bf138`。第二站 `109.0-103.0` 用本站 1961 年末 `k17520` 接入 1962 年。[站点、源码及实际入口](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/README.md) · [跨年修复版本](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/local-commit.json)
- **参数和指标。** 每次对一个参数的一个物理单位求导。全年 GPP、NPP 取 365 个 PFT14 日碳通量的均值，单位为 g C m⁻² d⁻¹。AGB、BGB 按论文的地上、地下组织碳库分组换算，报告 365 日平均存量，单位为 Mg 干物质 ha⁻¹。短窗写明用日值还是累计量。[输出定义、参数及原 Fortran 例程](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/README.md)
- **扰动和比对。** 对给定输出 F、参数向量 θ 和扰动方向 v，以 `JVP = Jv` 计算前向方向导数，用 `[F(θ+h·v) − F(θ−h·v)]/(2h)` 独立估算同一斜率。普通正负轨迹从共同初态出发，随后各自承接实际生成的水、热和碳状态。组件试验另固定同一半小时实测入参，比较 JAX 正反向自动微分和原 Fortran 多步长差分。判读时同时列出步长、绝差、可分辨响应的相对差和实际过程分支。光合关闭时检验零响应，近零斜率用有单位的绝差描述。Lahlou、Hawkins 和 Gentine（2026）在 §4.2 用中心差分核对陆面过程梯度，附录 C 表 2 整理了求导故障类型。本项目的扰动步长和结果见实测记录。[方法文献，arXiv:2606.07681v1](https://arxiv.org/abs/2606.07681v1) · [同输入复算](../../outputs/reviews/main-physics-20261211/vcmax25-gradients/README.md)
- **普通运行对照。** 同一状态、参数、气象、时钟和计算模式下，先将加观测的普通结果或 AD 返回的原值，与正常入口的输出、日末或年末数组核对，再解释导数。零改值对照及已观察的浮点差保存在各实验中。各扰动轨迹的逐日 GPP 零值掩码相同，对半小时内部条件分支的观察限于实际采样窗口。[两块和全年对照](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/annual/README.md) · [跨年原值复核](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/independent-review/README.md)

## 由过程到全年

359 站的白天 `k35089` 有 12 个活动叶层，夜间 `k35102` 的零辐射关闭光合。冻结实参后，对 `vcmax25` 使用六个绝对步长 1、0.25、0.0625、0.015625、0.00390625、0.0009765625。本机 GNU Fortran 16.1.0 执行原 `vmax`、`qsatcalc`、`diffuco_trans_co2`。白天半小时 PFT14 GPP 的反向 AD 为 0.001926043172296，在 `h=0.00390625` 时原 Fortran 差分为 0.001926043172425，绝差 1.29×10⁻¹³，单位为半小时 g C m⁻² 每单位 `vcmax25`。夜间两边 GPP 和各自斜率均为零。维持呼吸、分配、死亡另用真实日内或日末入参运行原组件。[白天、夜间及六档步长](../../outputs/reviews/main-physics-20261211/vcmax25-gradients/audit/verified.json) · [呼吸与日 NPP](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/respiration/actual-ages/README.md) · [分配与死亡](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/allocation-turnover/actual-gradients.json)

将真实首日日末状态固定，先对两个连续七日生产块检验四个参数，块间同时传状态及其导数，用相对步长 10⁻³、10⁻⁴、10⁻⁵ 对照。全年试验另从真实年初计入首日的参数响应，接续 52 个七日块。普通前向共 19 条完整轨迹，包括基准一条、四参数各 ±0.1% 与 ±0.05%，以及 `vcmax25` 的 ±0.01%。下表给出 359/1963 的全年 JVP，每个单元格的单位为该列年度指标单位除以该行参数单位。[两个七日块](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/blocks-recomputed.json) · [19 条普通轨迹和步长](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/README.md) · [全年 JVP 逐项原值](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/annual-ad/verified-annual.json)

| 参数 | 359 基准值及单位 | GPP | NPP | AGB | BGB |
|---|---|---:|---:|---:|---:|
| `vcmax25` | 63.292943 µmol CO₂ m⁻² 叶面积 s⁻¹ | +0.03095982 | +0.02089740 | +0.03470697 | +0.03605983 |
| `maint_resp_slope_c` | 0.0296371 K⁻¹ | −1.545639 | −10.33849 | −17.62803 | −18.20640 |
| `alloc_min` | 0.2323072，无量纲 | +6.19801×10⁻⁶ | +2.66135×10⁻⁵ | +2.323318 | −2.323211 |
| `residence_time` | 12.6732218 年 | −5.62329×10⁻⁴ | −0.00166194 | +0.02898298 | +0.03162788 |

四参数 × 四输出共 16 个年度响应与差分同号。`alloc_min` 对 GPP 的响应很弱，JVP 与 ±0.05% 差分的绝差为 4.06×10⁻¹¹。`vcmax25` 的最细档四项相对差为 0.27%–0.52%，比前两档大，现有证据支持方向和量级，精确收敛仍待核。第 296–298 日占最细档全年 GPP 有符号导数差的 57.5%。[逐参数差值](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/README.md) · [逐日误差贡献](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/vcmax-residual/daily-budget.json)

## 跨年状态与校准

**跨年。** 将 `vcmax25` 在 1963 全年实际产生的年末状态导数随原状态传入 1964，按 319.17 ppm CO₂ 和当年气象走完前两日。只继承上年状态变化、只改变当年参数、两者同时发生，对两日累计 GPP 的 JVP 分别为 0.05528669、0.03469423、0.08998092。前两项之和复现第三项。让正负参数在两年持续生效且各自重跑，得到同一输出的割线斜率 0.08990597。状态导数随内存计算传递，文件重启另核了前向实值。`c18bf138` 修复了年初重启读口和首日 47 步扫描输出将被跟踪的数值转成 NumPy 的问题，172 项相邻回归通过。[三个方向及源钟](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/year-boundary/run-candidate/jvp.json) · [两年正负扰动](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/year-boundary/annual-history-v2/result.json) · [修复及复验](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/README.md)

**导数边界。** 次年首日第 4 土块第 7 节点液水的正侧斜率接近 JVP，负侧出现约 7.31×10⁻⁶ 的近固定状态偏移，中心差分随步长减小而偏离。触发这一行为的水文条件仍待观测。对两日叶碳、根碳平均值已从历史输出读口反传，并与真实两日状态的前向导数做内积核对。该反向核对覆盖输出读口，完整物理轨迹的反向梯度待验。[单边水量实值](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/year-boundary/mc-screen/mc.json) · [碳库读口的转置核对](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/stock-adjoint/verified.json)

**参数找回。** 用同模型、无噪声合成 GPP，在 359 站封存真值 `vcmax25=63.292943`。固定 1963-12-30 末态，每个候选参数重算 12 月 31 日，用自产状态进入 1964。用 1 月 1–2 日拟合，1 月 3–4 日留出。目标为拟合日 GPP 残差均方的一半，采用带阻尼的单参数 Gauss–Newton，参数界 `[35, 90]`，初始步长系数 0.9，拟合 RMSE 停止值为 2×10⁻⁶ g C m⁻² d⁻¹。初值 54 与 72 分别经 6 次、5 次更新达到 63.29292886 与 63.29299046。普通前向独立评分的留出 RMSE 分别从 0.332518 降到 4.82×10⁻⁷、从 0.282991 降到 1.62×10⁻⁶。109 站的一次独立更新使第 2 日 GPP 绝差下降 87.56%。这些试验检验了短窗、固定前史的单参数估计，真实观测的误差和季节外预测需另行评估。[预设方案](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/design.json) · [实际迭代](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/iterations.json) · [留出评分](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/scores/scores.json) · [109 独立核对](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/109/independent-scalar-check.json)

## 后续验证及收尾条件

1. **真实 GPP 单站试点已启动。** 先核涡度通量站 GPP 分解产品、质量标志、面积和时间口径、塔站代表范围及与模型气象重合的时段。预先划定拟合和留出时段，用相同气象、前史及普通运行评估校准前后的偏差和 RMSE。档案保留基准、全迭代和留出结果，包括改善有限的情形。观测检验参数的应用价值，导数的数值正确性由下项独立核对。
2. **优先验证同化实际会调用的标量损失。** 先在 359 站的平滑活动窗口，从生产入口对损失反传到参数，覆盖完整水碳状态更新。选按参数量纲缩放的混合方向 v，比较反向所得 `∇L·v`、独立前向 JVP 和数档中心差分。若从输出向量求导，用同一损失的输出权重 w 核 `⟨w,Jv⟩ = ⟨Jᵀw,v⟩`。将窗口延至实际跨年交接，分别核继承上年状态、只改变当年参数的贡献。在 109 或观测站另取一个有响应的窗口复核。若拟用生物量曲线约束分配、周转，加入能分辨慢参数响应的库存目标及季节或年度窗口。
3. **用已知偏差决定是否追加实验。** 土柱液水以左右单边差分和实际分支核对。若年度 `vcmax25` 精度影响损失或更新方向，优先从正负扰动各自的真实第 295 日末状态复算第 296–298 日。对选定的损失、窗口、方向事先记录可分辨信号、绝对／相对误差尺度及判据。平滑窗口中正反向一致、在一段差分步长上稳定，并经普通运行核实参数更新效果，即可交付该范围的 CPU 梯度，转入 GPU 同输入对照。对跨阈值窗口单列适用方向及影响。

## 复算与论文留档

从仓库根使用 `conda run -n ORCJAX`。四个包的 README 给出实际命令、版本、输入身份和独立复算入口。原始数组、扰动输出与运行日志保存在项目 `outputs/`，下表记录本地封存清单自身的 SHA-256，便于迁移后辨认同一套证据。

| 实验与复算命令 | 封存清单 | 清单 SHA-256 |
|---|---|---|
| [半小时光合](../../outputs/reviews/main-physics-20261211/vcmax25-gradients/README.md) | [manifest.sha256](../../outputs/reviews/main-physics-20261211/vcmax25-gradients/manifest.sha256) | `a77874c9b49420b4680a7400cff00c93b23c03d1ae5c2cd103ff6330ef5f4f0a` |
| [四参数短窗与普通年度扰动](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/README.md) | [sha256-manifest.txt](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/sha256-manifest.txt) | `0960d9d7031b5a2ad61e99ccfbb355c4a3b6aeb336eeb6694fac4258eb4ad9d5` |
| [全年 JVP 与跨年](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/README.md) | [sha256-manifest.txt](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/sha256-manifest.txt) | `d759510e7029f6a5ec2a9ef6ad3b9e3a09d7b808a5e1d4ea12778ae9decd82bc` |
| [合成观测参数找回](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/README.md) | [manifest.sha256](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/manifest.sha256) | `08a44f48ba311552a93cbe617e979c1cb75ea1ce9b2833a20150de9817c94f71` |

例如，在 PowerShell 从已存样本重算第一组白天、夜间斜率，可把结果写入项目临时目录。

```powershell
$gradCheck = New-Item -ItemType Directory -Force -Path 'tmp/pft14-gradient-readback'
conda run -n ORCJAX python -B outputs/reviews/main-physics-20261211/vcmax25-gradients/audit/recompute.py --output (Join-Path $gradCheck.FullName 'vcmax25.json')
```

后续实验在运行前记录验证问题、站点和输入、物理初态、目标函数、扰动步长及判断依据。完成后在此补入源码版本、实际比较值、复算命令和适用范围。逐日数据、迭代和调试日志保留在各自封存包。
