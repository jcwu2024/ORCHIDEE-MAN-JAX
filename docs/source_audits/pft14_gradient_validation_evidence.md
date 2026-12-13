# PFT14 参数梯度验证的补充结果与复算记录

本文保存站点实测数值、已知差异、源码版本和复算入口。可供论文引用的实验设计与计算公式见[参数梯度验证方法](pft14_gradient_validation.md)。

可先用[仓库内复算脚本](pft14_gradient_cpu_readback.py)核对[交接数表](pft14_gradient_cpu_pairs.json)和[历史年度数表](pft14_gradient_annual_pairs.json)。
运行方式、预期输出及对应的生产版本见[交接说明](../RESEARCH_WORKFLOW.md)。
下文的 `outputs/` 链接指向本机实验档案。比较不同版本时，须区分同版模型实际重跑和用早期扰动轨迹复算的差分。

记录截至 2026-12-13。研究问题是红树林参数的小幅变化如何影响 GPP、NPP、地上生物量（AGB）和地下生物量（BGB），以及同一导数能否用于估计参数。原 Fortran 提供选定活动过程的独立参照。全年及跨年的参照来自普通 JAX 模型在正、负参数扰动下的实际积分。合成观测另用于检验参数能否找回。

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

**导数边界。** 次年首日第 4 土块第 7 节点液水的正侧斜率接近 JVP，负侧出现约 7.31×10⁻⁶ 的近固定状态偏移，中心差分随步长减小而偏离。触发这一行为的水文条件仍待观测。历史输出试验从两日叶碳、根碳平均值的读取处反传，并与真实两日状态的前向导数做内积核对。[单边水量实值](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/year-boundary/mc-screen/mc.json) · [碳库读口的转置核对](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/stock-adjoint/verified.json)

**参数找回。** 用同模型、无噪声合成 GPP，在 359 站封存真值 `vcmax25=63.292943`。固定 1963-12-30 末态，每个候选参数重算 12 月 31 日，用自产状态进入 1964。用 1 月 1–2 日拟合，1 月 3–4 日留出。目标为拟合日 GPP 残差均方的一半，采用带阻尼的单参数 Gauss–Newton，参数界 `[35, 90]`，初始步长系数 0.9，拟合 RMSE 停止值为 2×10⁻⁶ g C m⁻² d⁻¹。初值 54 与 72 分别经 6 次、5 次更新达到 63.29292886 与 63.29299046。普通前向独立评分的留出 RMSE 分别从 0.332518 降到 4.82×10⁻⁷、从 0.282991 降到 1.62×10⁻⁶。109 站的一次独立更新使第 2 日 GPP 绝差下降 87.56%。这些试验检验了短窗、固定前史的单参数估计，真实观测的误差和季节外预测需另行评估。[预设方案](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/design.json) · [实际迭代](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/iterations.json) · [留出评分](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/scores/scores.json) · [109 独立核对](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/109/independent-scalar-check.json)

## CPU 反向梯度验收与交接范围

交付计划以 CPU x64、PFT14 和上述四个参数为范围。359 站用 1963 年 12 月 31 日至 1964 年 1 月 2 日的真实前态、气象和时钟推进三日，以后两日的合成 GPP、NPP 为拟合目标。普通模型、独立前向导数及分日反传使用同一组目标和参数尺度。[试验设计及原判据](../../outputs/reviews/main-physics-20261212/pft14-reverse-loss/design.json)

1. **第一轮在正式入口验证跨年通量梯度。** 本地生产提交 `29a2b316` 在 359 站复现了三个普通日末各 369 个状态字段及日 GPP、NPP。用相同的 135 个后继状态权重反传，DOC 及泥炭计算修复后，1 月 1 日入场梯度的非有限坐标从 328 个降到 0 个。光合、呼吸和两者的混合方向均过预设判据，反向导数对独立前向导数的最大绝差为 3.89×10⁻¹⁶，对普通模型最细档中心差分为 2.09×10⁻⁸。沿负梯度更新一步，普通模型重跑的合成损失从 0.085498 降到 0.067205。[359 站结果与独审](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/independent-review/final-receipts.md)
2. **第二轮在同一生产源码上验证两日生物量损失。** 359 从真实 `k35040` 固定前态推进到 `k35136`。对 AGB、BGB 的均值及各自合成损失，分别核 `alloc_min`、`residence_time` 和混合方向。分日反传包含首日写出的 15 个有非零切向的状态叶。12 项 VJP/JVP 最大绝差为 4.44×10⁻¹⁶，36 项普通模型中心差分通过预设判据。一次更新使合成联合损失从 0.47402046 降至 0.16632079。109 的第二日 GPP 损失反传和首日羧化写入在最终源码上复验通过。185 的稳定湿侧 JVP、VJP 与中心差分一致，干侧为零，跨光合开关存在实测跳变。[第二轮结果、独审与复验命令](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/README.md)
3. **四参数在已验窗口内可交接。** 跨年反传覆盖光合和呼吸参数，分配和驻留时间的反传覆盖固定窗前历史的两日生物量。全年敏感度由已封存的 JVP 和普通模型差分提供。年度 `vcmax25` 的最细档差分仍有 0.27%–0.52% 的相对差，具名复验窗口为第 296–298 日。更长反向轨迹、跨阈值或现场观测损失各用实际条件核验。[四参数全年配对](pft14_gradient_annual_pairs.json) · [年度差分逐日贡献](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/vcmax-residual/daily-budget.json)

若开展全球参数同化，可从已有前向结果按水分胁迫、生产力和生物量选少量代表站。在同一批站、同一组观测掩码和权重下，沿预先选定的参数方向，比较自动微分给出的总损失斜率与普通模型正负扰动的中心差分。每个方向、每档步长只需两次该批站的前向计算。保留分组损失贡献，检查区域间的抵消。若参数按区域或站点分别估计，加入只扰动其中一组的方向。出现超出预设判据的差异时，优先扩查对应环境和过程。真实观测的空间泛化另用未参与拟合的站点评估。

US-Skr 单站试点用于评价梯度在真实观测上的校准效果。授权取得的 AmeriFlux BASE-BADM v2-5 原 ZIP 已归档在本地 `data/observations/AmeriFlux/US-Skr/`，SHA-256 为 `95e4cfdbdfb25346784c4e7b4b3aba6c74592707237d7aebede0330af0958fe5`。半小时表含 46 列，BADM 标明本站 UTC−5。2004–2010 本地历年共有 56,013 条有数值的净生态系统交换记录（NEE_PI），其中 2007 年有 7,345 条。这些计数只核对缺测。原表给出净交换、湍流通量和储存通量，已发布的分解 GPP 可直接配对天数为 0。优先核对本站已发表的分解 GPP 或用本站可验证的方法从净交换分离生态系统呼吸，再按原设计确定拟合和留出时段。CPU 梯度验收使用独立的数值对照，后续 GPU 研发可使用交付的 CPU 基准。[原包字段、时钟和逐年覆盖](../../outputs/reviews/main-physics-20261212/us-skr-base-intake/intake.json) · [原包复核脚本](../../outputs/reviews/main-physics-20261212/us-skr-base-intake/audit.py) · [AmeriFlux 数据 DOI](https://doi.org/10.17190/AMF/1246105)

## 最终生产版本的 CPU 交接复验

`29a2b316` 的 359/1963 年度 JVP 包含当前源码产生的真实首日方向，随后四个方向各接续 52 个生产七日块。365 日均有限，期末 `k52560`。同版普通基准通过四项原 Fortran 门，369 个年末物理状态叶对回既有正式前向。16 个新导数与历史对照的最大绝差为 $1.78\times10^{-15}$。同版另重跑 `vcmax25` ±0.01% 和 `alloc_min` ±0.05% 两对普通轨迹，四臂的年值和 18 个逐日字段与早期同档逐值一致。其余普通配对按 `6cd1b09f` 身份用于历史对照。最终版保留 0.267%–0.517% 的 `vcmax25` 最细档相对差。[全年 JVP 回执](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ad/verified.json) · [同版普通与 Fortran 原门](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ordinary/ordinary-verification.json) · [非作者复算](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/independent-review/current-annual-review.json)

三站按各自校准和实际前驱验证两日共享参数合成损失。12 个坐标方向的 JVP 都经过普通日值和状态核对。两混合方向的最细档中心差分与总损失 JVP 的绝差分别为 $5.58\times10^{-6}$ 和 $7.08\times10^{-6}$。第二方向有显著站间抵消，最粗档单侧斜率异号。按预定梯度更新一次后，独立普通模型评分从 13.31548 降至 5.51714，三站及四项跨站平均损失均改善。29a2b316 的交接证据覆盖普通模型、359 全年 JVP、这批两日共享合成目标，以及前两轮的通量和生物量短窗 VJP。[总说明和模型命令](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/README.md) · [独立复算](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/independent-review/multisite-jvp-update-review.json) · [可移植数表](pft14_gradient_cpu_pairs.json)

## 复算与论文留档

从仓库根使用 `conda run -n ORCJAX`。各包的 README 给出实际命令、版本、输入身份和独立复算入口。原始数组、扰动输出与运行日志保存在项目 `outputs/`，下表记录本地封存清单自身的 SHA-256，便于迁移后辨认同一套证据。

| 实验与复算命令 | 封存清单 | 清单 SHA-256 |
|---|---|---|
| [半小时光合](../../outputs/reviews/main-physics-20261211/vcmax25-gradients/README.md) | [manifest.sha256](../../outputs/reviews/main-physics-20261211/vcmax25-gradients/manifest.sha256) | `a77874c9b49420b4680a7400cff00c93b23c03d1ae5c2cd103ff6330ef5f4f0a` |
| [四参数短窗与普通年度扰动](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/README.md) | [sha256-manifest.txt](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/sha256-manifest.txt) | `0960d9d7031b5a2ad61e99ccfbb355c4a3b6aeb336eeb6694fac4258eb4ad9d5` |
| [全年 JVP 与跨年](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/README.md) | [sha256-manifest.txt](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/sha256-manifest.txt) | `d759510e7029f6a5ec2a9ef6ad3b9e3a09d7b808a5e1d4ea12778ae9decd82bc` |
| [合成观测参数找回](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/README.md) | [manifest.sha256](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/manifest.sha256) | `08a44f48ba311552a93cbe617e979c1cb75ea1ce9b2833a20150de9817c94f71` |
| [跨年生产入口分日反传](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/README.md) | [manifest.sha256](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/manifest.sha256) | `10124e2d4540708e6242058db8a815c3dd81afc1cb69c94fad52f3ad42e50a69` |
| [两日生物量损失分日反传及跨站复验](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/README.md) | [manifest.sha256](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/manifest.sha256) | `cda666a1cee46164ffde69683182ceddf10b09fb32cfef0ad31a9dac1c09092e` |
| [最终源码的全年 JVP 与三站共享损失](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/README.md) | [manifest.sha256](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/manifest.sha256) | `8107842581e7f8737efac984ed772bea30fbf8c1c6fca80ce9b03429e8971d53` |

例如，在 PowerShell 从已存样本重算第一组白天、夜间斜率，可把结果写入项目临时目录。

```powershell
$gradCheck = New-Item -ItemType Directory -Force -Path 'tmp/pft14-gradient-readback'
conda run -n ORCJAX python -B outputs/reviews/main-physics-20261211/vcmax25-gradients/audit/recompute.py --output (Join-Path $gradCheck.FullName 'vcmax25.json')
```

后续实验在运行前记录验证问题、站点和输入、物理初态、目标函数、扰动步长及判断依据。完成后在此补入源码版本、实际比较值、复算命令和适用范围。逐日数据、迭代和调试日志保留在各自封存包。
