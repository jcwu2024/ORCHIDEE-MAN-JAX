# ORCHIDEE-MAN 高效可微混合模型研发

## 当前进度　D16 显式物理状态与独立五年窗

[首批结果与复核](d16/RESULTS.md) · [状态和过程](d16/STATE.md) · [协议](d16/PROTOCOL.md)

同一套日内注意力模型去掉跨日隐状态。两个真实训练窗从 1961 和 1966 起点连续运行五年，已用自身状态验证重启，并通过五年反传和一次真实更新。当前限免费小样。D15 按已登记的两阶段方案后台运行，作为长期训练对照。

后续默认优先训练出可用的模型。根据已有证据把有希望的调整合在一套方案中，尽快完成正式训练。用长期存量、增长和失站解释结果，再选最值得直接调整的一处。保留真实入口、数值、恢复和费用检查。只有结论确实需要单独归因时才安排消融。避免把逐参排查、重复小样或等待新版教师列为常规前置条件。

[D15 训练与选模规则](D15_PROTOCOL.md) · [单模型 V100 实测](D15_DEVICE_RESULTS.md) · [D14 五年约束](SAPLING_RESULTS.md) · [D13 三次初始化](REPLICATE_RESULTS.md)

## D12 训练时长与阶段对照

**[D12 结果](SUCCESSION_RESULTS.md)**　363 站，M96 和日内注意力各完成第二、三轮 50 年续训、同机会两年对照和跳过短训对照。两种网络第三轮比第一轮的存量及后期增长误差均下降。保留两年联合训练再转 50 年长训。架构选择还需复验，150 个最终测试站继续封存。

[逐站对照](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/succession_67abc5fd/compare.html) · [方案](SUCCESSION_PROTOCOL.md) · [训练曲线](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/succession_67abc5fd/figure-02/strict-compact.pdf) · [结果索引](SUCCESSION_MANIFEST.json) · [复核与恢复](SUCCESSION_REPLAY.md) · [存储交接](SUCCESSION_STORAGE.md)

[归档核对](SUCCESSION_RECOVERY.json)　N 盘 34 个文件共 2,198,812,376 字节。已从归档恢复训练状态，并用原评分和收据重建 6 张表及结果索引，7 个摘要全部一致。恢复前先用此记录核对说明包与分组清单。

## D11 固定 363 站长期训练

**[D11 结果](CANOPY_RESULTS.md)**　M96 和日内注意力分别从 [D10 两年端点](FORGE_RESULTS.md)接一轮连续 50 年训练，68 个空间开发站保持固定。两套网络的存量和增长误差都下降。注意力的后期净增长更接近物理参照，成功率没有提高。保留 [D9 历史基准](ATLAS_RESULTS.md)，最终 150 站继续封存。

[登记方案](CANOPY_PROTOCOL.md) · [结果索引](CANOPY_MANIFEST.json) · [复核与恢复](CANOPY_REPLAY.md) · [存储交接](CANOPY_STORAGE.md)

## D4　续训和跨站 50 年检验

**[D4 结果](GROWTH_RESULTS.md)已核完，等讨论后再推进。** M96 从联合训练 9 轮延到 18 轮，在六个可配对的跨站开发站上，后 15 年地上、地下库存误差分别降低约 27% 和 20%。在长记录训练站上没有同步改善，且新增一次严格失败。仍用 M96 第 9 轮作为研发基准，保留 M48 对照。313 的原参数误调尚未解决。本轮没有启用独立留出或真实观测同化。

[逐站交互图](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/viewer-02/biomass.html) · [对照图](GROWTH_FIGURES.md) · [详细诊断](GROWTH_ANALYSIS.md) · [冻结方案](GROWTH_PROTOCOL.md) · [复算方法](GROWTH_METHOD.md) · [独立运行与耗时](GROWTH_RUNTIME.md) · [探索1000](GROWTH_CLUSTER_RESULTS.md)

## D3　78 站、四种水热网络的 50 年对照

**[本轮结果](LARGE_RESULTS.md)已核完。** 训练从 35 站扩大到 78 站，同时增加更新次数后，原有 32 个共同跑通站的后 15 年地上、地下生物量平均绝差分别下降 36% 和 32%。原有站另有 3 个新增严格失败。固定全批数据和更新次数后，M96 在四种网络共同通过的 66 个长记录站上平均误差最低，为 5.97 和 2.25 吨干物质/公顷。更大的门控网络和 LSTM 暂未追上。仅比较一个种子，建议用 M96 继续研发，保留 M48 对照。

**[独立运行包](LARGE_RUNTIME.md)已导出。** M96 在 021 站单核预热后，50 年正推约 4.5 秒，含四参数反向求导约 18 秒。严格检查通过 76/78 站，另两站遇到微负日 GPP。313 站仍会调错本来正确的参数。本轮仅评估训练区时间外推，保留独立空间和时空联合检验。尚未启动续训或真实观测同化。

[配对误差与用时图](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/large_f660541f/figure-02/comparison.png) · [训练与逐年误差图](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/large_f660541f/learning-01/learning.png) · [470 条物理轨迹](TEACHER_BULK_RESULTS.md) · [结构与复算](LARGE_METHOD.md) · [评价细则](LARGE_EVAL_METHOD.md)

## 早期试点　从 1961 年建群

**[从 1961 年建群开始训练的三站对照](BRIDGE_ORIGIN_RESULTS.md)已完成。** 两组都能从空碳库独立推演到 2010 年。相对从 1963 年重启训练的三站组，新组在后 25 年的地上、地下生物量平均绝差分别下降 38% 和 30%。021 和 189 改善，313 变差且仍有误调。两组的误差均高于旧多站权重。暂保留现用基准，未启动扩大训练。

[逐年偏差图](figures/bridge_origin.svg) · [训练与计时复算](BRIDGE_ORIGIN_METHOD.md) · [1961 年物理初态与 50 年对照](BRIDGE_COLD1961.md) · [三站试验清单](BRIDGE_ORIGIN_MANIFEST.json)

## 此前的 48 年多站基准

**[长期记录与网络容量的四组对照](BRIDGE_SCALE_RESULTS.md)已在本机完成。** 对训练过的站，增加长期记录的收益最清楚。六个未入训的开发站上，宽网络配 35 个长期站相对小网络配 20 站，后 24 年地上、地下生物量平均绝差下降约 11% 和 8%。计入早期年份后，48 年平均地上基本持平，地下略差。原参数正确时仍误调 2/7 站。单种子开发结果，保留原独立运行包。

[四组对照图](figures/bridge_scale.svg) · [复算与成本](BRIDGE_SCALE_REPRODUCE.md) · [探索1000完整训练对照](BRIDGE_SCALE_RESULTS.md#探索1000完整训练对照) · [教师核验](BRIDGE_SCALE_TEACHER.md) · [重启记录](BRIDGE_SCALE_RESTART.md) · [上一批收尾](BRIDGE_TRIAL_CLOSEOUT.md)

## 前一阶段的交付与适用范围

2026-12-21 北京时间 · 研究分支 `research/efficient-differentiable-hybrid` · 红树林 PFT14 · CPU 优先

**目前交付的是能独立运行、求导和估计四个参数的研究原型。** 一套共享权重可以在新站运行。参数能交回物理模型，但直接采纳全部估计值仍有误调风险。本次使用 2° 气象、固定初态和合成观测，限于暖区、已建群红树林、USDA 2 矿质土等已经检查的配置，还不足以支持全球真实同化。

[原模型与混合模型对照、网络结构和训练图解](HYBRID_ARCHITECTURE.md) · [四轮计划、候选站和计算预算](SCALING_PLAN.md)

**[追加五轮与八站延长训练的复验](BATCH_RESULTS.md)已完成。** 新增 32 份训练，合并核对 60 份末步。六年记录再训五轮，23/24 份训练损失下降，长期预报改善不稳定。把 58 个训练站中八站的记录延长到 24 年，再看这八站第 48 年末的预测。严格入口下，8 个新增对照中有 4 个在三种方案下都完整。在这 4 个对照中，地上和地下生物量平均绝对误差分别从 25.83、8.98 降至 11.79、4.08 t/ha。允许微负日 GPP 的诊断入口中，8/8 组均完整，平均降幅仍约一半。长期站均来自训练区，结果只支持未来年份的比较。

**调参仍有困难。** 7 个开发站上的原参数正确时，新增长组仍有 14/56 次误调，集中在 163、321 两站。在两个模型都算出正光合的日子，混合模型在 163 站高估光合和呼吸，在 321 站低估。目前保留全部四种架构和独立运行包。下一笔投入建议先用四个只见过六年标签的训练站，检验长记录的收益能否推广，并在训练区查清正常光合日的通量偏差。没有开始补采、下一轮训练或新独立检验。

[48 年生物量轨迹](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/batch_581e58bf/figures/strict_biomass/biomass_history.png) · [逐次训练与参数响应](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/batch_581e58bf/figures/strict_changes/training_changes.png) · [本轮协议](BATCH_PROTOCOL.md) · [复算](BATCH_REPRODUCE.md) · [集群与本机](BATCH_RESOURCES.md) · [长期教师预算](BATCH_TEACHER_BUDGET.md)

## 此前的比较

**[四种网络的三次重复](SEED_RESULTS.md)已完成。** 24 份普通六年权重都完成训练。在同一批空间块内将 29 站增加至 58 站，严格入口有完整开发站的 9 组都改善了原参数下的预报，其中 4 组满足全部开发判据。完整的有符号入口相应为 11/12 和 5/12。在有符号入口的原参数正确对照中，163、321 站在两档规模下各有 11/12 次被改错，其余五站全部保持。改变初始权重和样本顺序未能稳定消除这两站的误调。本项只重复了六年组，延长组另见[追加五轮与八站延长训练的复验](BATCH_RESULTS.md)。

[严格入口对照图](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/seed_d83a828f/figures/strict/repeat_comparison.png) · [有符号入口对照图](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/seed_d83a828f/figures/signed/repeat_comparison.png) · [训练和同化费用](NETWORK_BUDGET.md) · [中断恢复与核对](SEED_RECOVERY.md)

**[四种网络的首次完整比较](NETWORK_RESULTS.md)已完成。** 58 站训练时，将其中 8 站的训练记录从 6 年延至 24 年，四种结构在这 8 站后 24 年的平均误差下降 45.9%–59.3%（有符号入口）。严格入口有一组在长期主站中止。在另外 7 个开发站上，四种结构的两个时长都把 163 和 321 站原本正确的参数调错。这是一个种子、三种备选配置的开发诊断。原独立运行包不变。

[四种结构对照图](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/network_comparison_2add5858/figures/network/network_comparison.png) · [58 站原网络详表](SCALE_BASE_RESULTS.md) · [重复训练方案](SEED_PROTOCOL.md) · [求导和调参误差](FORECAST_RESULTS.md) · [误调与各类观测](SEED_CHANNELS.md) · [复算](NETWORK_REPRODUCE.md)

**[三年求导与调参核验](FORECAST_RESULTS.md)已完成。** 58 站普通六年组中，单站三年正推并计算四个参数的观测导数约需 0.53–0.56 个 CPU 秒，气象、初态和首次编译另计。求导算法相互吻合，但用原配置的斜率一次估算较大变化时，14 个开发问题中有 11–12 个的响应误差高于直接重跑混合模型。七个训练站的单参数诊断还显示，分配下限和驻留时间本来正确时，混合模型仍经常建议改动。

**第二轮已完成[原 29 站的时长对照](WINDOW_RESULTS.md)。** 将其中八站的联合训练期从六年延长到二十四年后，八站中只有两站在后 24 年的综合预测误差下降。七个开发站的调参响应误差平均增加 3.3%。让模型从三个备选配置中选择时，两组都误调了两个原参数正确的站。尚未更换独立运行包。[站点规模](SCALE_BASE_PROTOCOL.md)、[网络容量](CAPACITY_PROTOCOL.md)、[日内 Transformer 与快慢记忆](ARCHITECTURE_PROTOCOL.md)的对照使用同一批训练资料和原开发站。

**第二轮的训练性能测量和长期教师准备已完成。** [实测结果](SCALE2_TRAINING_RESULTS.md)显示，单站 48 年整段反传和一次临时更新约 17 秒，峰值 4.29 GiB。按年传输并重算约 26 秒，峰值 1.01 GiB。四个独立任务同时跑的短时吞吐约为逐个跑的 3 倍。当前批量下本机 RTX 3050 较慢，先用现有 CPU。[教师核验](SCALE2_LONG_RESULTS.md)得到 58 站的六年记录，其中 8 站有完整的 24 年五组参数标签。

[下一阶段建议](SCALE2_NEXT_DESIGN.md) · [测量方法](SCALE2_PROTOCOL.md) · [原始结果表](SCALE2_TRAINING_RUNS.tsv) · [计算预算](SCALE2_BUDGET.json) · [复算](SCALE2_REPRODUCE.md)

**网络与数据规模研究已完成第一轮。** [同预算对照](SCALING_R1_RESULTS.md)中，额外学习调参前后的变化，7 个开发验证站有 3 站的响应误差下降，站均误差增加 6.59%。结论对 163 站敏感。长站部分通量和库存有改善，单参数结果随参数而变。继续用原训练目标作共同基准，保留五类网络的扩大数据比较。原独立运行包不变。

[时间诊断与图](RESPONSE_TIMING_RESULTS.md) · [单参数和联动响应](WEAK_DIRECTIONS_RESULTS.md) · [58 站、290 条六年教师轨迹](EXPAND_TEACHER_RESULTS.md) · [复算与费用](SCALING_R1_REPRODUCE.md) · [技术参考](SCALING_LITERATURE.md)

[运行示例与命令](INDEPENDENT_GUIDE.md) · [数值包和求导验证](INDEPENDENT_RESULTS.md) · [第二轮独立确认](CONFIRM_RESULTS.md) · [48 年预报](FORWARD_RESULTS.md) · [可选物理复核](TRANSFER_CHECK_RESULTS.md) · [CPU 费用](CPU_ACCOUNT.md) · [工作计划](WORK_PLAN.md)

第一版于提交 `0194ab23` 完成阶段交接。请合看[独立运行边界](V1_MILESTONE.md)与[训练检查勘误](V2_CHECKS.md)。旧训练中 1,450 条样例有 6 条日活体碳残差超限。保留原末步权重的实测结果，不能据此确认每一步训练都有效。

**第二版完成了一轮开发对照，暂不更换第一版。** 保留弱光日负同化，按原储备碳规则处理，并把检查提前到每次训练更新前。两组重训的 2,900 条六年样例都通过原活体碳门限。只做这项修复时，原预测误差几乎不变。再增加同冠层约束，部分长期通量改善，7 个可评开发验证站中有 6 个对改参数的响应变差。后续采用修正后的 `checked_control` 做研发对照，尚无新的独立反演结论。

[完整重训结果](V2_CHECKED_RESULTS.md) · [七组逐站比较图](V2_FIGURE.md) · [直接约束观测误差](V2_OBSERVATION_RESULTS.md) · [同冠层续训](V2_SIGNED_RESULTS.md) · [复算和成本](V2_REPRODUCE.md)

## 模型每天做什么

1. 从一次数值初态和物理参数开始，读取按原时钟准备的六小时气象与 CO₂。日内仍使用对应半小时时刻，网络每天更新一次记忆并解码水热条件。固定权重下，外部气象的编码可以跨多次参数试探复用。
2. [冻结的根系版本](SPATIAL_FREEZE.md)使用网络预测的逐层湿润条件，按原规则计算[根系取水支持](ROOT_REPLAY.md)。保留原 20 层 C3 光合和逐日活体碳过程，更新后的植被和碳库进入第二天。中间无需教师轨迹纠正。已核对活体碳与 NPP 收支，缺少完整水量、能量和土壤碳闭合。
3. [月观测接口](HYBRID_OBSERVE.md)提供 GPP、NPP、AGB、BGB、维持呼吸、生长呼吸和自养呼吸的预测与导数。独立确认仅用前三年每月 GPP、自养呼吸和年末 AGB、BGB 估参。日推进、月汇总、整段求导是三个不同操作。

## 怎样理解结果

- **跨站能力。** [首轮面板](SPATIAL_RESULTS.md)的训练、验证、测试分别有 29/32、7/8、14/16 站取得完整物理基准。验证组选择 `roots_joint` 第 730 步，测试组的 `joint` 对照在轨迹与参数响应上反而更好。未据此更换权重。新站输入不含站号。
- **反演和误调。** [第二轮](CONFIRM_RESULTS.md)另抽 16 个空间块，15 站可比较。回代物理列后，普通版与加权加先验版分别改善 86/120 和 88/120 个改变目标。两法都会把本来正确的参数调偏。额外调用物理列复核保住了两法各 30 个不变对照，仍有长期退化未拦下。
- **长期效果。** 16 站中 11 站有共同物理参考。只用最初三年估计四个参数，普通版和加权版分别在 9 站和 8 站改善了后 42 年的物理预报。相同参数下，独立混合模型的累计 GPP 在部分站仍有超过 60% 的偏差，并漏判物理列的零光合日。见[逐站三栏图及原始表](TRANSFER_FIGURE.md)。
- **速度。** [同核两站八个三年目标](INVERSE_RESULTS.md)普通混合优化比直接物理优化快约 66.5 倍，后者八个目标的物理回代损失都更低。已有输入时，48 年四组参数的 44 对同站同参正推合计约快 31.9 倍。若只跑一次原参数，按两方各加一次相同的输入准备费用，11 站合计约快 1.28 倍。输入准备和训练须[分开计费](CPU_ACCOUNT.md)，尚无等精度的全球加速倍数。
- **训练长度。** [保留原训练站的三版续训](ROOTED_SPAN_RESULTS.md)说明技术上能把 24 年自由推演和跨段反传纳入训练。这组固定对照里，延长窗口没有消除后 24 年的漂移。三个长站的表现无法代表全球。

[参数清单](PARAMETER_MAP.md)覆盖 669 个原始站和实际配置。[单独和联动参数](INDEPENDENT_RESPONSE.md)、[长期导数](LONG_GRADIENT.md)、[原光学阈值](LONG_TRANSITION.md)与[参数回代的科学问题](PARAMETER_TRANSFER_DISCUSSION.md)应分开阅读。试验支持域见[物理域诊断](PANEL_DOMAIN.md)与[独立示例](INDEPENDENT_GUIDE.md)。

**物理对照范围。** 主要回代使用[紧凑物理列](COMPACT_RUN.md)。[完整交付驱动基准逐日核对](COMPACT_AUDIT.md)覆盖开发站 109 九年和 359 前二十年。较早的[两条开发站回代](NATIVE_RETURN.md)与首轮共享模型的[两条正式回代](INVERSE_RESULTS.md)另以完整交付驱动核对，每条六年。新 16 站没有逐一使用完整驱动。

## 早期接口和训练对照

[每日计算图](DAILY_INTERFACE.md) · [变量表](DAILY_FIELDS.csv) · [记录清查](DECODE_DATA.md) · [网络设计](NETWORK_DESIGN.md) · [网络单核计时](NETWORK_COST.md) · [反馈成本](FEEDBACK_COST.md) · [原式水流响应](FEEDBACK_LINEAR.md) · [训练方案](TRAINING_DESIGN.md)

分支原名为 `research/monthly-coarse-graining`。保留已有工作树目录、Python 包 `research.monthly_coarse_graining` 和 `outputs/research/monthly_coarse_graining/` 下的历史结果以便复算。该输出目录的旧 WORK_PLAN.md 及下列早期报告记录当时的假设。当前研究安排以本页和本目录的工作计划为准。

## 我们要交付什么

交付基于团队 ORCHIDEE-MAN 的**独立、可微、适合大规模数据同化的物理–神经网络混合模型**。核心用途是全球红树林跨年、多参数、多源观测反演，包括未来的全球 0.5° AGB–林龄 Chapman–Richards 生长曲线。最终看同等推断质量下的计算成本，以及反演参数放回原物理模型后的效果。

| 核心需求 | 应当拿出什么证据 |
|---|---|
| 独立运行 | 仅凭有顺序、带时钟的原始六小时气象、环境与站点条件、CO₂、初态、物理参数和固定权重可推演。原模型可用于离线监督、校验和回代。运行中不读教师逐日 GPP、水热状态或未来植被库存，全程不使用真值重置状态。 |
| 几十年稳定性 | 从一次初态连续推演，分别检验 GPP、NPP、自养呼吸、AGB、BGB、年增长量、年龄曲线及极端干旱后的恢复。将多年自由推演误差实际纳入训练，单独报告训练窗长、梯度跨越的时间和验证窗长。 |
| 保留可解释的物理过程 | 优先原样保留逐日器官碳库、分配、呼吸、死亡、周转和叶龄演变。记录原式、适用分支和近似。分别核对活体碳余额和通量闭合。水热简化需说明守恒边界。 |
| 参数可反演和可回代 | 保留光合、呼吸、分配、死亡、周转等关键参数的物理意义和配置。既要检验同一站点同一初态下改变参数后的响应，也要检验局部导数、有限扰动、参数联合可辨识性、含噪恢复、原模型实际回代和独立观测表现。 |
| CPU 上实际降本 | 同核数、匹配输入和输出、精度、时间跨度、损失与梯度任务，比较多站吞吐、峰值内存及整次反演耗时。分别列出气象读入、训练和数据成本、编译、前向、梯度、优化和回代。不能用单点内多加核心代替全球吞吐评估。 |
| 独立科学价值 | 面向博士论文，解释何种时间压缩、状态记忆和物理约束能同时保持长期碳动态与参数响应。与完整物理、原日尺度工作和简易基准公平比较，报告消融、失败区域和不确定性。 |

目前以 VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME 作为起始测试集。后续参数范围由科学问题、可辨识性和可获得的敏感性证据决定。区分单独改变 VCMAX25 与论文脚本联动 ARJV 的实验定义。赵哲论文观测表与宋珊珊的生长曲线分开记录。0.5° 是目标观测尺度，现有两度气象先导结果不能直接当作 0.5° 验证。

## 方向与尚未决定的事项

- **当前优先路径**是保留计算很快的逐日碳循环，集中处理高频水热、地表交换和光合计算。植被改变蒸腾、耗水和供水，水热状态又影响后续光合、分配和呼吸。要保留这种双向作用以及跨月、跨年记忆。
- **区分时间尺度。** 六小时是气象记录间隔。优先让网络每天调用一次，先按原半小时顺序解码，日内可做便宜的物理结算。日碳更新、月年观测汇总、连续训练窗和反向求导跨度分别定义。六小时重算只有在日内反馈不足且代价合算时才比较。
- **正式架构仍待论证。** [现有原型](DAILY_MODEL.md)已固定一套可复算的编码、记忆、物理接口和损失。日内供水反馈是否需要显式结算，要依据长期碳动态、干预响应和反演成本决定。
- **研发节奏。** 研究伙伴主动推进源代码核查、文献研究、低成本本地对照和可复现分析。重要简化先列依据、影响、可证伪试验和替代选择，与用户讨论后再进入正式设计。加快研究不降低要求。发现问题要量化其实际影响并找解决办法，区分工程限制、继承机制和科学问题，不凭现象归因给个人。

## 现有证据及用途

**早期过程实验**　[日内供水](DAILY_DECODING.md) · [水流与梯度重放](FLUX_REPLAY.md) · [原冠层与气孔开销](RETAINED_COST.md) · [土壤热条件计时](THERMAL_COST.md) · [保留半小时反馈的优化物理版](COMPACT_FAST.md)。结合[过程图](PROCESS_MAP.md)、[架构比较](ARCHITECTURE.md)和[工作计划](WORK_PLAN.md)阅读。

**共享训练前的对照**　[三年与六年匹配训练](DAILY_MATCHED.md)后，109 开发站九年累计 GPP 偏差从 +150.68% 降到 −3.68%。两种训练仍把降低光合参数的响应方向算反。对较早模型做的[完整物理参数回代](NATIVE_RETURN.md)复现了 359 站的改善和 109 站的退化。后续[空间留出约定](SHARED_PROTOCOL.md)和[多站训练](SHARED_TRAINING.md)沿用统一权重。

**早期试验**见[月内响应与跨年梯度对照](DESIGN_EVIDENCE.md)。两项均为设计前的诊断，未更新模型权重。该文第三节列举的按月方案保留作历史候选。

1. [计算成本](COST_AND_CANOPY.md)、[碳核](CARBON_PILOT.md)、[呼吸与光合](FEEDBACK.md)支持保留日碳过程。核对过的物理路径限于特定 PFT14 配置。
2. [水分反馈](DELIVERY_FEEDBACK.md)、[状态交换](MEMORY.md)、[根层阈值](THRESHOLD.md)记录了跨月水分记忆、真零光合、离散响应与长期误差的风险。站点开发案例不能充当独立盲测。
3. [条件反演](FAST_ASSIM.md)和[物理复核](FAST_RETURN.md)用于研究优化成本和回代策略。它们依赖基准轨迹，不能替代独立交付。
4. [简易独立基准](AUTONOMOUS.md)可从气象起跑，但使用手工摘要、小型全连接网络和经验光合公式。训练是随机日样本，43 年指推演。干旱站出现严重偏差和参数响应反号。这些处理均未获正式架构采纳。
5. [历史设计草案](MONTHLY_ARCHITECTURE.md)与[旧教师审计](V6_AUDIT.md)用于追溯。原模型交付为 055207b5，旧 v6 仅作经核对的开发依据。最新研发证据与冻结结果分开保存。
