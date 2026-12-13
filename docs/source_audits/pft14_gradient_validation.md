# ORCHIDEE-MAN-JAX 红树林参数的梯度验证方法

我们检验四个红树林参数对总初级生产力（GPP）、净初级生产力（NPP）、地上生物量（AGB）和地下生物量（BGB）的局部敏感度。对单个过程，用原 ORCHIDEE-MAN Fortran 例程计算独立参照。对连续模拟，用完整模型在参数扰动后的输出检验导数能否沿水、热和碳状态传播。另用已知真值的合成 GPP 检验这些导数能否用于找回参数。中心差分核对自动微分的做法参考 Lahlou 等（2026）第 4.2 节。[方法文献](https://arxiv.org/abs/2606.07681v1)

## 站点、输入和响应量

主试验选取已完成前向对照的 `359.0-071.0`（179°E、19°S）。从该站 1962 年末状态出发，采用论文校准参数、1963 年 CRUNCEP 气象和 318.57 ppm CO₂，以 30 分钟步长推进 365 日。参数为 25 °C 最大羧化能力 `vcmax25`（63.292943 µmol CO₂ m⁻² 叶面积 s⁻¹）、维持呼吸温度响应参数 `maint_resp_slope_c`（0.0296371 K⁻¹）、分配参数 `alloc_min`（0.2323072，无量纲）和控制树木背景死亡率的驻留时间 `residence_time`（12.6732218 年）。GPP、NPP 取各日 PFT14 通量的年平均，单位为 g C m⁻² d⁻¹。AGB、BGB 按论文口径分别将每日地上、地下组织碳库之和乘以 0.02 折算为干物质存量，再求 365 日均值，单位为 Mg 干物质 ha⁻¹。短窗累计通量按 g C m⁻² 报告。第二站 `109.0-103.0` 使用自己的校准和 1961 年末状态，复核 1962 年初的参数响应。[输入身份、基准参数及输出单位](pft14_gradient_annual_pairs.json) · [站点与原始输出定义](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/README.md)

## 在相同输入下估计同一个导数

设 $F$ 为指定时间窗的一个输出，$\theta_i$ 为一个参数。在基准轨迹上用 JAX 自动微分求 $g_i=\partial F/\partial\theta_i$。再固定气象、初态和其余参数，分别用 $\theta_i^+$ 和 $\theta_i^-$ 运行普通模型。每条轨迹从第二个时间步起承接自己算出的状态，直到同一个终点。差分使用模型实际读入的参数值计算。

$$
D_{i,h}=\frac{F(\theta_i^+)-F(\theta_i^-)}{\theta_i^+-\theta_i^-},\qquad h=(\theta_i^+-\theta_i^-)/2.
$$

| 比较尺度 | 对照与取样 | 参数步长 |
|---|---|---|
| 半小时过程 | 在第 2 日取羧化受限活动叶层最多的白天步（并列取 GPP 较大者）及零短波、供水最大的夜间步（并列取距白天最近者）。将相同的实测叶龄、水热、冠层和气象输入交给 JAX 与原 Fortran，用 JAX 求叶片同化和半小时 GPP 的正向及反向导数，再与两个模型的普通运行差分比较。 | `vcmax25` 的绝对步长为 1、0.25、0.0625、0.015625、0.00390625、0.0009765625。 |
| 两个连续七日块 | 固定第 1 日末状态，四参数逐个求导。将第一块输出的状态及其导数传给第二块，比较第 2–15 日累计 GPP、NPP 和平均生物量。 | 相对参数基准值分别取 10⁻³、10⁻⁴、10⁻⁵。 |
| 一个完整年 | 从同一真实年初计算首日参数响应并承接 52 个七日块，得到四参数对四输出的全年前向方向导数（JVP）。普通模型共跑一条基准和九对扰动轨迹。 | 四参数各取 ±0.1% 和 ±0.05%，`vcmax25` 加取 ±0.01%。 |

对照前先核输入、源时钟以及普通运行与求导运行在相同参数下的输出和末态。对每个已运行步长报告两种斜率、方向和绝对差。年度相对差在本文按 $|D_{i,h}-g_i|/|g_i|$ 计算，弱响应同时给出有物理单位的绝对差。夜间光合关闭时直接核对正负扰动输出及导数是否为零。步长细化后结果稳定的区间可用于估计数值精度。正负两侧响应不对称时分别计算单侧斜率，结合实际观测到的分支解释。未显示收敛的项目保留逐步长结果，给出该窗口能支持的方向和量级。[原 Fortran 输入、编译与复跑](../../outputs/reviews/main-physics-20261211/vcmax25-gradients/fortran/README.md) · [普通年度扰动](../../outputs/reviews/main-physics-20261211/pft14-parameter-gradients/annual/README.md) · [全年自动微分](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/annual-ad/README.md)

## 验证跨年状态传递与参数估计

对 `vcmax25`，将 1963 年末真实状态及其参数导数传入 1964 年，用当年气象和 319.17 ppm CO₂ 推进两日。分别计算上年状态变化、只改变当年参数及两者同时变化对累计 GPP、NPP 的贡献。用前两项之和检验总导数，再与两年都施加正负参数扰动、各自继承年末状态的普通模拟比较。局部差分另对三个方向各用 0.0625、0.015625、0.00390625 三档步长。内存入口验证导数传递，重启文件读回验证实际前向状态。两日叶碳、根碳平均值的反向检验覆盖历史输出读取，提供两日状态导数的是完整物理轨迹的前向微分。[跨年实验与命令](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/year-boundary/README.md) · [碳库输出的反向检验](../../outputs/reviews/main-physics-20261211/pft14-gradient-continuation/stock-adjoint/README.md)

参数找回试验以 `vcmax25 = 63.292943` 的普通模拟生成无噪声 GPP。所有试算从 1963-12-30 的同一末态开始，按候选参数重算 12 月 31 日并跨年。仅用 1964 年 1 月 1–2 日的 GPP 拟合，以 1 月 3–4 日作为留出期。最小化拟合期日残差均方的一半，从 54 和 72 两个初值分别进行有界阻尼 Gauss–Newton 更新，以普通前向重跑独立评分。预设的成功条件为两臂最终参数与真值的绝差均不超过 0.01，且各臂拟合期和留出期的 RMSE 均低于初值。参数界、回溯系数、更新次数上限与停止值列在运行前的试验设计中。[预设设计](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/design.json) · [完整运行与评分命令](../../outputs/reviews/main-physics-20261212/pft14-vcmax25-twin/README.md)

## 跨年日通量损失的分日反传

在同一站点，以 1963 年 12 月 30 日末真实状态 `k52512` 起算，自产日末状态依次进入 `k52560`、`k52608` 和 `k52656`。取 1964 年 1 月 1–2 日的 PFT14 日 GPP 和 NPP，单位均为 g C m⁻² PFT 地表面积 d⁻¹。合成目标来自本站原校准的普通运行。以 `vcmax25 = 54.0` µmol CO₂ m⁻² 叶面积 s⁻¹、`maint_resp_slope_c = 0.0296371` K⁻¹ 为求导点，使用两参数尺度 $(10, 0.01)$ 定义无量纲坐标 $q$。联合损失 $J$ 为两项日通量半均方误差之和，单位为日通量单位的平方。12 月 31 日只通过形成跨年状态影响损失。[固定输入、目标和预设判据](../../outputs/reviews/main-physics-20261212/pft14-reverse-loss/design.json)

先经生产日入口与内存年首入口做普通前向，核实每个日界的源时钟、日量与全部状态叶。随后从所存主值分日重算，以 `jax.vjp` 逆序连接三个真实日映射。观测日以各自残差的一半作为日通量余切。当日计算使用完整物理状态。跨日余切传递选取覆盖这两个参数方向所有非零 JVP 的状态叶，并保留已选叶的精确零余切。12 月 31 日返回的参数余切表示上年状态贡献，1 月 1–2 日返回的参数余切之和表示当年贡献。用独立的正序 JVP 以及普通配置文件正负扰动核对两参数轴和归一化混合方向。普通前向使用默认 XLA 设置，分日反传使用 CPU 编译选项 `--xla_backend_optimization_level=0`，核对相同主值后再比较导数。[脚本、逐日原件及复算命令](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/README.md)

普通前向差分取无量纲半步长 0.025、0.00625、0.0015625，各臂都继承本臂的自产年末状态。验收要求完全相同的源时钟和离散字段，日通量绝差及浮点状态的最大尺度化绝差上限为 $2\times10^{-9}$。VJP 对 JVP 使用绝差上限 $10^{-8}+10^{-5}|g_{\mathrm{JVP}}|$，普通模型中心差分使用 $5\times10^{-8}+0.005|g_{\mathrm{VJP}}|$。正负侧斜率留档用于判断分支或差分分辨率的影响。[预设条件](../../outputs/reviews/main-physics-20261212/pft14-reverse-loss/design.json)

| 无量纲方向 | 生产分日 VJP | 独立分日 JVP | 普通模型中心差分，半步长 0.0015625 |
| --- | ---: | ---: | ---: |
| `vcmax25` | −0.1932225490 | −0.1932225490 | −0.1932225699 |
| `maint_resp_slope_c` | +0.02504952785 | +0.02504952785 | +0.02504952785 |
| 两参数各取 $1/\sqrt{2}$ | −0.1189162837 | −0.1189162837 | −0.1189162902 |

初版修复复验了中心点与 18 个实际扰动，所有日通量和末态摘要与封存普通轨迹一致。末版修复重新计算了最细步长的三组扰动，并独立重跑三个日映射的 JVP。三方向的反传与正向导数最大绝差为 $3.89\times10^{-16}$，与普通模型细步长差分最大绝差为 $2.09\times10^{-8}$。[三档差分与普通轨迹](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/verified-ordinary.json) · [末版复算](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/final/verified.json)

在相同的 135 个出场状态余切中保留 115 项精确零。两处 DOC 分母保护将 1 月 1 日入场余切的非有限坐标从 328 个降到 34 个，增加泥炭重分配分母保护后为 0。上年状态对两参数梯度的贡献分别为 −0.0953575567 和 +0.0000651116。沿归一化负梯度在无量纲坐标走长为 0.1 的一步，再用普通驱动独立计算，将联合损失由 0.0854977431 降到 0.0672046548，下降 21.396%。末版普通驱动的三个日末各 369 个状态叶及两项日通量对回封存对照。[同余切失效回归](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/final/verified-jan1.json) · [参数更新与评分](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/final/archived-update-comparison.json)

验证范围是站点 359 固定活动 PFT 下三个相连的生产日及上述两个参数方向。一阶宿主入口依赖具体主值，预绑定布局的 STOMATE 外层编译可在固定布局下求导。动态改变 PFT 布局的抽象整图、任意全状态余切和更长反向窗口需另行核验。[非作者复算](../../outputs/reviews/main-physics-20261212/pft14-reverse-production/independent-review/final-receipts.md)

## 两日生物量损失的分日反传

在 359 站固定真实 1962 年末前态 `k35040`，用 1963 年 CRUNCEP 强迫、318.57 ppm CO₂ 和 noleap 历法模拟 1 月 1–2 日，日末源步为 `k35088`、`k35136`。参数坐标定义为 $\theta_i=\theta_{0,i}+s_i q_i$。`alloc_min` 的基准值和尺度为 $(0.2323072,\,0.05)$，两者均无量纲。`residence_time` 的基准值和尺度为 $(12.6732218,\,2.5)$ 年。本站 PFT14 走自然树分配与常数背景死亡分支，DGVM 关闭。前者使用年龄调整地上边材的分配比例，后者用日步长除以驻留时间换算的天数得到死亡比例。[原分配表达式](../../fortran_source/ORCHIDEE/src_stomate/stomate_alloc.f90#L626) · [原死亡率表达式](../../fortran_source/ORCHIDEE/src_stomate/lpj_gap.f90#L232) · [固定设计与输入身份](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/design.json)

地上组织包括叶、地上边材和心材及四项 AGR 木质库，地下组织包括根、地下边材和心材。普通生产 Modelout 将各组碳库之和乘以 0.02，从 g C m⁻² 换算为 Mg 干物质 ha⁻¹。合成目标 $y_{X,d}$ 由普通模型在 $q=(0.5,\,0.5)$ 积分得到。对 $X\in\{\mathrm{AGB},\mathrm{BGB}\}$ 分别计算两日平均存量及损失 $L_X=\sum_{d=1}^2[(X_d-y_{X,d})/(0.001\,\mathrm{Mg\,ha^{-1}})]^2/4$。拟合检查使用无量纲的 $L_{\mathrm{AGB}}+L_{\mathrm{BGB}}$，沿其归一化负梯度在 $q$ 坐标走长为 0.25 的一步，由普通模型重算评分。[生产组织读口](../../jax_orchidee/stomate/modelout.py#L351) · [普通模型的合成日目标](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/359/ordinary/targets.json)

普通轨迹从 `run.def` 读入试验参数，并将各臂实际生成的首日末状态传给第二日。逐日 VJP 从普通主值重算生产日映射，第二日的状态余切回传至首日。首日 JVP 检查全部浮点状态叶，将两参数轴与混合方向中实际非零的状态切向传至第二日，并用于选择 VJP 的跨日状态叶。对应叶上的精确零余切也参与反传。检查全部 369 个日末状态叶和离散时钟后，用两轴及 $(1,1)/\sqrt{2}$ 比较 VJP、独立正序 JVP 和普通模型中心差分，差分半步长为 0.0625、0.015625、0.00390625。普通前向使用默认 XLA 设置，AD 使用 `--xla_backend_optimization_level=0`。最细档各轴的半响应须达到 $10^{-7}$ Mg 干物质 ha⁻¹。VJP 对 JVP 的绝差上限为 $10^{-8}+10^{-5}|g_{\mathrm{JVP}}|$，普通前向差分为 $5\times10^{-8}+0.005|g_{\mathrm{VJP}}|$。[普通轨迹、求导及复算入口](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/README.md)

| 目标 | 分配方向 VJP | 驻留时间方向 VJP | 混合方向 VJP | 最细档中心差分最大绝差 |
| --- | ---: | ---: | ---: | ---: |
| 平均 AGB（Mg 干物质 ha⁻¹） | +0.00121266608 | +0.00058521818 | +0.00127129615 | 3.47×10⁻¹⁰ |
| 平均 BGB（Mg 干物质 ha⁻¹） | −0.00121266665 | +0.00066243654 | −0.00038907145 | 3.93×10⁻¹⁰ |
| AGB 损失（无量纲） | −1.174046698 | −0.567128335 | −1.231196673 | 1.48×10⁻⁶ |
| BGB 损失（无量纲） | −0.409647555 | +0.223980194 | −0.131286650 | 1.33×10⁻⁶ |

生产版本 `29a2b316` 的 VJP 与独立 JVP 在 12 个比较中的最大绝差为 $4.44\times10^{-16}$。18 条普通扰动轨迹的 36 项差分均过预设判据。每次将步长缩小为四分之一，平均存量及损失的最大差均约缩小为十六分之一。最细档四个轴向存量半响应为 $2.29\times10^{-6}$ 至 $4.74\times10^{-6}$ Mg 干物质 ha⁻¹。所有求导运行的源时钟和离散叶核对一致，浮点状态最大尺度化绝差为 $1.51\times10^{-12}$，报告的日存量主值相同。两日的物理状态接续包含 15 个有非零切向的浮点叶，每个目标在这些叶上的 11 项精确零余切也实际送回首日。例如分配轴方向的 AGB 损失梯度 $-1.174046698$ 中，经首日末状态传递的贡献为 $-0.471680954$。[12 项 AD、36 项差分与状态贡献](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/359/verified.json)

沿联合负梯度提出的新参数为 `alloc_min = 0.2445237163`、`residence_time = 12.80557294` 年。普通模型独立重跑将 AGB 损失从 0.42257403 降至 0.16529348，BGB 损失从 0.05144643 降至 0.00102731，联合损失下降 64.91%。该结果覆盖固定窗前历史下的两日生物量损失和一次合成数据更新。年尺度的存量敏感度由全年 JVP 及普通差分另行提供。更长窗口的反传仍需直接验证。[更新的普通模型回执](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/359/ordinary/update/ordinary.json) · [全年配对数表](pft14_gradient_annual_pairs.json)

在同一生产源码上，109 站 `k17520→k17568→k17616` 的次日 GPP 损失反传复现 $-8.564048576\times10^{-4}$，并核实首日羧化能力写入次日所用状态。185 站用 `k142244` 的 HYDROL 写入和 `k142245` 的 C3 实读，验证稳定湿侧的 GPP 对第 9 层液水导数为 0.07382203109 g C m⁻² 每半小时每 mm，稳定干侧为零。在 `humrel=1e-8` 及紧邻且更低的双精度值处，GPP 均为零。紧邻且更高的值产生 $9.53\times10^{-10}$ g C m⁻² 每半小时的正 GPP。跨该开关用两侧响应描述。[109 运行回执和对照](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/109/README.md) · [185 实际写读与扰动](../../outputs/reviews/main-physics-20261213/pft14-biomass-reverse/185/README.md)

## 最终生产版本的全年方向导数

在生产提交 `29a2b31647623cdfbad0cc15b16e6e4370aed0d5` 上，从 359 站固定的真实前驱 `k35040` 重算 1963 年。四个参数分别按一个物理单位做正向自动微分。首日通过常规年初重启入口产生状态及其导数。随后用同一生产七日程序接续 52 个块，每块同时传递真实状态和该参数的完整切向量。按源钟检查各段，以 365 个日值及日导数分别计算年均主值和年均导数，期末为 `k52560`。同版普通运行独立取数，核逐日主值、源钟、离散字段和全部年末状态叶。[首日及七日块实跑设计](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ad/design.json)

全年普通中心差分以实际解析的参数差为分母，每个差分标出运行版本。`vcmax25` 的同版相对半步长为 0.01%，`alloc_min` 的同版半步长为 0.05%。以 $|\mathrm{JVP}|$ 为分母报告相对差。短窗反传覆盖前两节的通量和生物量试验。[普通年度设计](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ordinary/design.md) · [历史普通轨迹和各档半步长](pft14_gradient_annual_pairs.json)

| 参数 | 年均 GPP | 年均 NPP | 年均 AGB | 年均 BGB |
| --- | ---: | ---: | ---: | ---: |
| `vcmax25` | +0.03095981909 | +0.02089740182 | +0.03470697290 | +0.03605983298 |
| `maint_resp_slope_c` | −1.545639354 | −10.33848753 | −17.62803122 | −18.20640070 |
| `alloc_min` | +6.198010010×10⁻⁶ | +2.661347196×10⁻⁵ | +2.323318274 | −2.323211083 |
| `residence_time` | −5.623294481×10⁻⁴ | −0.001661938486 | +0.02898297758 | +0.03162787754 |

每列以对应年均量除以该行参数单位计。最终版的 16 项中，14 项与早期全年 JVP 逐值相同，另外两项的绝差分别为 $1.78\times10^{-15}$ 和 $6.94\times10^{-18}$。四个同版扰动臂的日值和年值均与历史同档对齐。两条独立普通基准对应日值及年末 369 个状态叶逐值一致，均到 `k52560`。普通基准的四项论文年值均通过原 Fortran 年度门。年度 JVP 的日量原值最大绝差为 $1.56\times10^{-12}$，块末状态的最大尺度化绝差为 $3.11\times10^{-12}$。[同版实测与全年状态](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ad/verified.json) · [普通基准与原 Fortran 年度门](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ordinary/ordinary-verification.json)

最终版 `vcmax25` ±0.01% 的中心差分与 JVP 同号。按 GPP、NPP、AGB、BGB 顺序，相对差分别为 0.483%、0.517%、0.372%、0.267%。以同版实际日值复算，第 296–298 日占全年 GPP 有符号斜率差的 57.53%，第 297 日贡献最大。两臂的日 GPP 零值掩码相同。`alloc_min` ±0.05% 的四个年均斜率最大绝差为 $6.43\times10^{-11}$。其余参数的普通差分沿用早期回执。[同版逐日残差与历史核对](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ad/verified.json)

## 三站共享参数的合成损失

359 和 109 分别从真实年末 `k35040`、`k17520` 进入 1963、1962 年的头两日。185 从已封存的 1969 年第 44 日末 `k142272` 进入第 45–46 日。185 的前态来自原诊断轨迹，使用当年 324.03 ppm CO₂ 和本点实际气象。选站依据是具名完整前态及已有旱期实读，旧轨迹这两日 GPP 均低于 $2\times10^{-7}$ g C m⁻² d⁻¹。各试算固定窗前历史，当日产生的物理状态进入次日。[三站锁定设计](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/multisite/design.json) · [185 窗前供水写读](../../outputs/reviews/main-physics-20261201/first-eight-185-gpp/half-hour/README.md)

令 $b_{s,p}$ 为站 $s$ 的论文校准参数。四个共享坐标按 `vcmax25`、`maint_resp_slope_c`、`alloc_min`、`residence_time` 顺序进入 $\theta_{s,p}=b_{s,p}(1+r_pq_p)$，其中 $r=(0.15,0.30,0.20,0.20)$。合成目标从 $q=(0.5,0.5,0.5,0.5)$ 的普通运行取得。在 $q=0$ 求导，所有站和四种观测量等权。站内各有效日等权，GPP、NPP 均用 $0.01$ g C m⁻² d⁻¹ 归一，AGB、BGB 均用 $0.001$ Mg 干物质 ha⁻¹ 归一。每个站和观测量的损失为归一残差的半均方，总损失取这 12 项的平均。[参数映射、尺度与日掩码](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/multisite/design.json)

普通正负轨迹从各自的配置文件读入参数。以四条坐标轴的两日 JVP 计算各站各指标的损失梯度，再投影至 $(1,1,1,1)/2$ 和 $(1,-1,-1,1)/2$。普通轨迹在这两方向各用 0.0625、0.015625、0.00390625 三档中心差分，并保留各边单侧斜率。更新沿联合损失的归一化负梯度在 $q$ 坐标走 0.25，一次普通积分重算各站各指标及总损失。损失单位为无量纲，逐站斜率和近零项按绝对量报告。[方向、扰动和停止条件](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/multisite/design.json)

普通轨迹使用默认 XLA 设置。三站 JVP 检查实际计算的全部浮点状态切向，在次日传递非零方向。次日入场的名义状态取同站已对回的普通首日末态。359 和 185 的 JVP 使用默认设置，109 使用 `--xla_backend_optimization_level=0`。和独立普通中心比较，日量最大绝差为 $2.11\times10^{-14}$，日末浮点状态的最大尺度化绝差为 $4.63\times10^{-11}$，离散状态一致。72 项逐站逐指标、逐步长差分及 6 项总损失差分均在此前使用的绝对加相对比较范围内。[分站原值与复算](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/multisite/assembled.json)

| 共享参数方向 | 总损失 JVP | 最细档中心差分 | 最细档左侧斜率 | 最细档右侧斜率 |
| --- | ---: | ---: | ---: | ---: |
| $(1,1,1,1)/2$ | −27.04224226 | −27.04224783 | −27.09724053 | −26.98725513 |
| $(1,-1,-1,1)/2$ | +0.48038086 | +0.48037377 | +0.40881764 | +0.55192991 |

第二个方向的 359、109、185 站各自的损失斜率分别约为 −35.1014、−5.5872、+42.1298。平均后约为 +0.4804。最粗档的总体左、右斜率分别为 −0.66749 和 +1.62347，最细档两侧均为正。185 的 GPP 接近零，该站两个方向的 GPP 损失斜率绝对量均约为 $7\times10^{-13}$，其主要损失响应来自 NPP。当前目标下驻留时间轴的站间斜率 −0.072634、−0.006074、+0.082302 也大幅抵消，保留各站的响应量比单看总体更能说明共享更新所用的信号。[逐站逐项和单侧复算](pft14_gradient_cpu_pairs.json)

共享梯度为 $(-26.56306,-27.40733,-0.11530,+0.001198)$，按预定步长提出的 $q$ 约为 $(0.173989,0.179519,0.0007552,-0.000007846)$。普通模型重算后，总损失从 **13.31548** 降至 **5.51714**，下降 **58.57%**。359、109、185 的站内损失分别下降 58.12%、58.02%、58.98%。四种输出各自跨站平均的损失均下降。当前目标和权重下，更新主要由光合和维持呼吸参数驱动。结论适用于这三站固定前史的两日合成数据及一次共享更新。[独立复核](../../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/independent-review/multisite-jvp-update-review.json)

## 复算主要数值

交接数表保存最终版逐日求和、两对同版普通年值、三站普通输出及按日 JVP。用 Python 标准库即可重算全年斜率、逐站各分项损失、两个混合方向的差分和参数更新。下列命令读取同目录的两份数表。[最终版本年值与三站数据](pft14_gradient_cpu_pairs.json) · [历史普通年度配对](pft14_gradient_annual_pairs.json)

```powershell
python -B docs/source_audits/pft14_gradient_cpu_readback.py
```

早期数表另保存 19 条普通轨迹的年值、正负扰动读入值、16 个全年 JVP 及原始文件散列。以下代码重算四个参数、四个输出的 36 个历史比较。以 `vcmax25` 最细档的年 GPP 为例，JVP 为 0.03095982，中心差分为 0.03081032，相差 0.483%。[原数表与单位](pft14_gradient_annual_pairs.json)

```python
import json
from pathlib import Path

table = json.loads(Path("docs/source_audits/pft14_gradient_annual_pairs.json").read_text(encoding="utf-8"))
for name, experiment in table["parameters"].items():
    for pair in experiment["pairs"]:
        low, high = pair["minus"], pair["plus"]
        width = high["parameter"] - low["parameter"]
        for output, ad in experiment["jvp"].items():
            fd = (high["outputs"][output] - low["outputs"][output]) / width
            absolute_error = abs(fd - ad)
            relative_error = absolute_error / abs(ad) if ad != 0 else None
            print(name, pair["relative_half_step"], output, ad, fd, absolute_error, relative_error)
```

完整重跑使用 JAX/jaxlib 0.10.1、CPU x64，组件参照使用 GNU Fortran 16.1.0。历史年度数表中的正向导数和九对扰动轨迹使用 `6cd1b09f`，跨年正向导数与单参数找回使用 `c18bf138`。最终版 `29a2b316` 覆盖全年四参数正向导数、两对同版年度扰动、跨年通量和两日生物量的反向导数，以及三站共享参数试验。逐半小时气象、站点配置、年末状态、原例程输入和运行命令保存在本地实验归档中。[补充结果与复算记录](pft14_gradient_validation_evidence.md)列出各包位置、校验值、实测精度和适用范围。
