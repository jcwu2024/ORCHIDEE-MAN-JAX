# PFT14 Completion Execution Plan

> Historical plan. For the completed 669-site forward run and the subsequent
> CPU gradient checks, see the [research handoff](../RESEARCH_WORKFLOW.md).
> The batch counts and proposed actions below refer to their original dates.

Scope: ORCHIDEE-MAN JAX rebuild for the PFT14 mangrove target, with source-driven
coverage beyond the active paper-case path only where the branch is PFT14
relevant.

## 2026-12-02 主线单核性能、前向数值与梯度验收

新批次出现超限时，先从已存年表识别首个异常年份和受影响指标，再按已查站点复用相应的短窗、原组件对照和断点。[多点超限复查与工具](pft14_exceedance_review.md)

1. **359 点的单核连续年性能已验收。** 主线 `6a006d79` 在整组土柱无需更新时跳过水文递推。优化前后均从 1961 年冷启，逐年承接自产状态到 1964 年。1963 和 1964 年在 Windows 同核的四组换序比较中每年节省 44.05–49.22 秒，每年 153,300 个日输出值和 369 个年末数组逐值一致。与七月版的两次 359/1961 热重算对照分别节省 50.70 和 24.94 秒。探索上的跨站耗时由首批八点测量。[连续年与七月对照](../../outputs/reviews/main-physics-20261201/hydrol-continuous-and-july/README.md)
2. **论文 669 点的前向验收已完成 72 站的 50 年运行。** 57 站无干预直接达标，计入 185、305 浮点分支归因后，科学复核通过 59/72。085、225 正在查因，另外 11 个超限站先登记。滚动 008 按既定名单继续八站前向运行。每点用论文校准参数、配置和逐年气象，从 1961 年冷启动并承接本点 JAX 状态至 2010 年。按相同点、年份和定义，与赵哲留存的 33,450 份 Fortran 年史核对 AGB、BGB、GPP、NPP，共 133,800 个年度值。每个年度值的容差为 `1e-5 + 1e-3 × |参考值|`，每站每项指标的 50 年序列还须满足归一化偏差绝对值及归一化 RMSE 均不超过 `1e-3`。逐点核对名单、版本、源步和年末状态，并登记内部严格诊断。PFT14 可达分支和状态交接按原合同验收。[科学判据](paper_scientific_acceptance_policy.md) · [72 站逐站台账](../../outputs/reviews/main-physics-20261204/085-225-annual-roll007/explore-007/cumulative-ledger.json) · [669 点年史清点](../../outputs/reviews/main-physics-20261127/integrated-acceptance-readiness/README.md) · [前向等价交付合同](pft14_equivalence_delivery_contract.md)
3. **验证研究要用的参数梯度。** 首批对象取论文的 `vcmax25`、`maint_resp_slope_c`、`alloc_min`、`residence_time`，目标是它们对 GPP、NPP、地上和地下生物量的影响。多点前向运行期间，可在已验代表点检查真实参数能否以可求导的数值进入生产计算。正式验收由有响应的过程和短窗扩到跨日、跨年及代表点年度目标。固定气象和物理初态的定义，对每个参数使用若干组正负扰动，检查同分支内稳定的有限差分与 JAX 导数的符号及量级，并在代表性窗口以原 Fortran 参数扰动作独立参照。慢参数选择确有响应的较长窗口。跨年比较应让两侧继承各自扰动后的前一年状态。记录参数单位、输出定义、误差判据、零响应与阈值切换，说明哪些区间有可验证的导数。[论文参数清单](../../manifests/landpoints_669.json) · [已有局部微分回归](../../tests/unit/test_ad_primitives.py) · [梯度验证方法、实测结果与后续验收](pft14_gradient_validation.md)

**前 16 站的门限敏感性。** 用两批无干预编译结果及 331 的完整单站补跑核对 3,200 个论文年值、64 条序列。保留绝对项 `1e-5`，把逐年相对容差分别取 0.1%、0.5%、1%，超限年值依次为 219、162、131 项，各站 200 项年值全部符合的站数为 12、12、13。三种情景沿用原 50 年序列门限时，直接达标均为 12 站。原 219 项分布为 085 的 11 项、185 的 163 项、225 的 11 项和 305 的 34 项。085 在 2008 年的年均 NPP 为 JAX 2.22947、Fortran 2.46643 gC/m²/日，偏低 9.61%。225 在 1999 年低 0.497%，50 年 NPP 归一化偏差为 −0.0163%，归一化 RMSE 为 0.2196%。这些情景用于讨论门限对这 16 站结果的影响，正式回执使用预设判据。[第一批年度表](../../outputs/reviews/main-physics-20261201/first-eight-forward-execution/annual-comparison.csv) · [331 完整年度表](../../outputs/reviews/main-physics-20261201/first-eight-recovery/331/formal-annual-comparison.csv) · [第二批年度表](../../outputs/reviews/main-physics-20261201/second-eight-forward-execution/annual-comparison.csv) · [第二批序列统计](../../outputs/reviews/main-physics-20261201/second-eight-forward-execution/verified.json)

首批作业 `17080612` 使用 `6a006d79`。协议 2 接受 109、229、281、299、313 的完整 50 年，229 的两项 AGB 内部诊断超限已登记。085、185 全程编译运行有论文年度值超限，331 在 1988 年末到时限。八站共完成 378/400 个编译点年，实用 19.5917 核时，估算 0.98 元。[正式汇总](../../outputs/reviews/main-physics-20261201/first-eight-forward-execution/aggregate.json) · [执行及资源回执](../../outputs/reviews/main-physics-20261201/first-eight-forward-execution/verified.json)

331 已在本机用同版从 1961 年冷启，连续跑到 2010 年末。协议 2 单站回执为 1/1，逐年通过 200 项论文指标、1,400 项内部诊断和四条 50 年序列。由原数组 1988 年末显式续跑后 22 年也通过。本批按站合计为原数组五站加本机一站。[正式单站汇总](../../outputs/reviews/main-physics-20261201/first-eight-recovery/331/aggregate.json) · [原年史复算](../../outputs/reviews/main-physics-20261201/first-eight-recovery/331/formal-reference-recalculation.json)

**首批的 185 和 085。** 两站分别从原 Fortran 2009 年末状态重算 2010 年，8 项论文指标及 56 项内部诊断全部通过。自然续跑的状态在 2010 年首步前已出现差异。[原生重启实测](../../outputs/reviews/main-physics-20261201/first-eight-diagnosis/2010-file-restart/README.md)

- **185 已完成首批 174 个超限年值中属于该站的全部 163 项归因。** 1968 年首日恢复一次原生根权重后，1969 年的 4 个原超限值、1970–1991 年的 85 个、1992–2010 年的 74 个均回到原门内。四项论文序列通过。原自然轨迹照实登记，185 按浮点阈值传播结案，生产修正数为零。[逐年原账](../../outputs/reviews/main-physics-20261201/first-eight-forward-execution/annual-comparison.csv) · [两年受控验证](../../outputs/reviews/main-physics-20261202/185-root-and-water-controls/README.md) · [50 年诊断对照](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/diagnostic-50-year-comparison.csv)
- **085 从同一组 2002 年末状态核对 2003，再定位 2007 年首次论文 NPP 超限。** 曙光 2003 的重建参考从 k735840 到 k753360，逐日碳量齐全。既有 JAX 路线和 Fortran 重建在第 65 日的四项碳通量逐值相同，全年 51 个零 GPP 日也一致。原生前驱 JAX 通过 4/4 项论文年值，实际写出的严格诊断为 19/19。与常规 28 项清单相比，此次未采集 VCMAX、四项分器官维持呼吸及四项生物量分配。原自产前驱在第 132、133 日贡献了全年累计 NPP 净差的 70.6%，同原生前驱的两日 NPP 差分别降至 +2.90×10⁻¹⁰、+6.03×10⁻¹⁰ gC/m²。2007 年的同原生前驱全年也通过 4/4 论文年值，内部诊断为 11/28。原连续轨迹中光合零与非零不同的 7 天占该年 NPP 净差的 80.14%。同一正式文件入口读入自产年初状态时重现七天差异，论文指标为 3/4，内部诊断为 3/28。本机两步联合换水已使七天光合判定与原日表一致，年均 NPP 绝差降为 0.00060750，受控轨迹通过 4/4 个论文指标与 4/28 项严格比较。作业 129832046 已核第 113、118 日的实际根层供水。2008 和 2009 年从完整原生前驱及其后继启动后，8 个论文年值均达标，现追查更早形成水差的实际状态。第 181 日对应采用原生前驱后留下的严格差。[原生读回](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/085-native-2003-independent.md) · [逐日差额](../../outputs/reviews/main-physics-20261202/four-site-resumed-085/after-native/paired-2003-existing/comparison.json) · [2003 正常文件入口](../../outputs/reviews/main-physics-20261202/four-site-resumed-085/after-native/2003.md) · [实际诊断字段与独立复算](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/085-native-start-2003-independent.md) · [2007 年初及逐日实测](../../outputs/reviews/main-physics-20261202/four-site-resumed-085/after-native/2007.md) · [同入口更换前驱](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/085-self-file-2007-independent.md) · [两步写读与独立复核](../../outputs/reviews/main-physics-20261202/three-site-root-independent/085-water-2007-independent.md) · [同入口重启对照](../../outputs/reviews/main-physics-20261202/085-2008-self-file-control/README.md)

若站点出现同输入的源码反例，先用出错时步、原站及一个经过相关代码且已通过的站验证修复，再冻结统一的验收版本。已在最终生产版、相同输入与验收口径下通过的 50 年结果直接计入；仅有旧生产版回执的点需在最终版从 1961 年冷启并接续至 2010 年，仍与赵哲存档的原年史比较。若只改取证或结果统计工具，按受影响范围重新核读保存的原始输出。

**第二批八点和两个原超限点并行。** 备份线程已核实主线 669 点共享输入仍在线。新点按正式名册排序为 085.0-107.0、091.0-107.0、135.0-087.0、185.0-095.0、225.0-069.0、285.0-091.0、305.0-073.0、329.0-081.0，零基索引依次为 42、56、167、208、279、391、502、613。085.0-107.0 和 185.0-095.0 分别与首批两个超限点相邻，可检验相近地区是否也出现长期偏差。其余六个从余下 659 点按名册分六段取中点，以扩大覆盖面。[正式名册](../../manifests/landpoints_669.json)

Explore1000 作业 `17089798` 的八点均已完成编译路线的 50 年。沿用首批 `6a006d79` 和协议 2，每点逐年承接自产状态，与赵哲保留的原 Fortran 年史比较。六站正式通过，两站进入严格复跑后到达 4 小时时限。本批实用 20.4356 核时，按每核时 0.05 元估算约 1.02 元。[正式结果及资源](../../outputs/reviews/main-physics-20261201/second-eight-forward-execution/review/results-and-resources.md) · [各站时钟和状态](../../outputs/reviews/main-physics-20261201/second-eight-forward-execution/verified.json)

**2026-12-02 用户决定暂缓余下 653 点，优先查清前两批的四个超限站。** 已准备 81 组八点和末组五点。第 001、002、082 批的 21 站与 1,176 份输入、实际 Bash 参数、末批五片聚合及断点规则均经本机预演。以后恢复时可先试两组同时运行，按实测读盘速度、条目余量与调度结果确定后续并发。按第二批实测连续补位外推，16 路至编译写出约 3.6 天，计入本批比例的严格复跑约 4.3 天，估算分别为 68.24 元、83.40 元。653 点首次各申请 1 核、最多 4 小时，总上限为 2,612 核时、130.60 元。排队、归档和额外重试另计。[余点及批次清单](../../outputs/reviews/main-physics-20261201/second-eight-forward-execution/remaining-plan/remaining-653.json) · [实测与估算](../../outputs/reviews/main-physics-20261201/second-eight-forward-execution/concurrency-evidence.md) · [实际命令](../../outputs/reviews/main-physics-20261201/second-wave-causal-checks/rolling-batches/README.md)

**按跨站可复现的差异安排诊断。** 第二批 1,600 个编译论文年值中有 45 个超限，集中在 225.0-069.0 和 305.0-073.0，首个超限年分别为 1999、2000 年，两站当年都先看到 GPP 和 NPP 超差。225、305 的正式严格运行分别存至 k52560、k70080，在各自的首差年之前。两个原超限站的邻格各过 200/200 个论文年值。[逐站原值和严格复跑进度](../../outputs/reviews/main-physics-20261201/second-eight-forward-execution/review/results-and-resources.md)

**225/1999 已完成年度对账。** 以原 Fortran 年史为参照，本机编译的 GPP/NPP 年均差为 −0.000670/+0.001025，本机严格为 −0.004719/−0.005037，探索正式编译为 −0.005715/−0.006030 gC/m²/日。原门分别为 0.002268 和 0.001223。两条本机路线的第 273 日，在 k678841 写出的根层水分分别位于萎蔫线两侧，k678842 实际读取的胁迫因子为严格 0.007036、编译 0。k678864 日末只换 GPP 即重现维持呼吸选臂对 NPP 的影响，四个同输入原组件对照都复现对应的碳通量。该日占本机严格减编译的有符号年均 NPP 差 26.96%。原年史只有一个年度样本，后续作业 129853104 已补到第 273 日重建 Fortran 的同钟分支。[正式与本机的年度对账](../../outputs/reviews/main-physics-20261201/fourth-wave-annual-attribution/225-annual-reconciliation.json) · [实际写回与交叉换值](../../outputs/reviews/main-physics-20261201/fourth-wave-annual-attribution/225-day273/README.md)

225 已完成年初到年末的一次系数交换。两臂沿同一严格调度运行 365 日，正控逐值复现既有日值与年末状态。仅在 k665762 把活动土柱的七个实测系数换为编译侧数值，初始液水最多变化 1.8041×10⁻¹⁶ m³/m³。到第 273 日，水分胁迫使唯一的正 GPP 变为零，日末呼吸选臂随之改变。GPP 年均绝差降至 0.002074，通过 0.002268 的论文限。NPP 年均绝差降至 0.001678，仍超 0.001223。第 273 日占本次两臂年均 NPP 改变量的 48.66%。上段的 26.96% 使用原本机严格与编译两条自然路线作分母。重建 Fortran 的 365 日碳与第 330 日根层水分、下步光合已有同钟读回。从共同原生前驱跑满 365 日后，四项论文年值过 2 项、内部诊断过 4/28。共同前驱 JAX 第 273、330 日对原生年均 NPP 差分别贡献 −0.001630、−0.001554 gC/m²/日。在年度表内仅替换这两日，年均绝差仍为 0.002123，超过原限 0.001223。共同前驱的编译轨迹已实测第 273 日 k678843 只有 JAX 出现正 GPP，对年均 NPP 差贡献 −0.00163008 gC/m²/日。首批原记录在这一时刻只给出第 6 层。第 317 日贡献 +0.00150664 gC/m²/日，抵消了部分年均 NPP 负差。补采已对齐第 273、317 日及晚季具名日的根层写读。单次恢复第 273 日原生土柱后，年 GPP/NPP 仍超限。后续查 336–340 日的冠层实参及其早期状态来源。[全年与原限](../../outputs/reviews/main-physics-20261201/fifth-wave-forward-attribution/225-intervention/verification.json) · [实测系数的舍入](../../outputs/reviews/main-physics-20261201/third-wave-causal-replay/225-solver/coefficient-replay.json) · [新原生实际接收](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/225-native-1999-independent.md) · [共同前驱全年及余差独审](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/225-native-start-annual-independent.md) · [本机三段及原生逐步交接](../../outputs/reviews/main-physics-20261202/four-site-resumed-225/file-midyear-window/README.md) · [全年贡献排序与草案](../../outputs/reviews/main-physics-20261202/225-1999-residual-windows/README.md) · [补采实测与剩余差额](../../outputs/reviews/main-physics-20261202/225-1999-residual-v2-science/README.md)

**305 的 2010 年超限随年初前驱变化，2000 年超限已定位到第 32 日的根系分支。** 2010 年用原 2009 年末三文件，论文年值由 1/4 恢复到 4/4，内部可比诊断由 0/20 恢复到 20/20。2000 年则从同一组重建的 k683280 文件、同站气象和 368.23 ppm CO₂ 起跑，至 k700800 仍为论文 2/4、严格可比 0/20。GPP、NPP 对旧年史的年均差分别为 −0.0266522、−0.0204288 gC/m²/日。第 196 日跨步的水分限制与光合分支已核实。该日日 NPP 差为 −0.42650 gC/m²，从全年相对原生日表的累计净差 −7.45649 中扣除此日后仍余 −7.02999 gC/m²。从同前驱捕获的 JAX 两个窗口内有 290 处根区供水写回与下一步光合读取，日值及末态与未观测运行逐值一致。首个前驱 k684720 的水分因子在 x64 和 NumPy 读回中均为 1.0000000000000002，早期摘要以 float32 读取后显示为 1.0。两段原生观测已对齐同钟的写者与读者。第 32 日查到第 3 根层在萎蔫线附近分离，第 340–341 日占全年 NPP 有符号净差的 30.50%。八组同输入根系复算的根权掩码一致。只在 k684772 的生产读口恢复一次原生第 3 层微正根权重并保持权重归一，晚季根层和两日碳差随之恢复，2000 年 GPP、NPP 及全部 20 项可比内部诊断均过原门。该年归因已验收。记录的末位差在根系读取前已存在，首次产生该差的土柱运算待观测。[2010 年初状态对照](../../outputs/reviews/main-physics-20261201/fifth-wave-forward-attribution/305-predecessor/comparison.json) · [2000 共同前驱、日量及同输入光合门](../../outputs/reviews/main-physics-20261202/four-site-resumed-305/after-native/README.md) · [独立读回](../../outputs/reviews/main-physics-20261202/four-site-resumed-integration/305-independent-readback.json) · [两窗与补采范围](../../outputs/reviews/main-physics-20261202/305-2000-first-and-late-windows/README.md) · [回读精度勘误](../../outputs/reviews/main-physics-20261202/305-2000-first-and-late-windows/humrel-precision-erratum.md) · [新原生根层与光合记录](../../outputs/reviews/main-physics-20261202/305-2000-first-and-late-windows/native-closeout.md) · [305 根权恢复的全年结果](../../outputs/reviews/main-physics-20261202/305-2000-root-attribution/comparison.json) · [305/2000 独立复核](../../outputs/reviews/main-physics-20261202/three-site-root-independent/305-root-2000-independent.md)

**2026-12-03，滚动 001 和 002 各有 8 站完成五十年并直接通过。** 两批各有 1,600/1,600 个论文年值及 32/32 条长期序列通过，原严格诊断分别为 11,190/11,200、11,192/11,200。滚动 001 三次分配合计约 2.45 元，滚动 002 两个分区四站各跑不同点，合计约 0.82 元。 [滚动 001 正式聚合](../../outputs/reviews/main-physics-20261203/085-225-native-frontiers-and-roll001-a03/explore-001-a03/aggregate.json) · [滚动 002 正式聚合](../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/explore-002/aggregate.json) · [分区实测及费用](../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/explore-002/README.md) · [分批名单](../../outputs/reviews/main-physics-20261201/second-wave-causal-checks/rolling-batches/dispatch-plan.json)

**2026-12-04，滚动 003 完成 400 个点年。** 所有站的求解均到 2010 年末 k876000。八站中有六站的 200 个论文年值及四条 50 年序列直接达标。067.0-115.0 自 1986 年起共 38 个年值超出论文限，071.0-117.0 自 1975 年起共 100 个。两站均已保留逐项数值、首次超限年前后和末年的检查点。八站共 49,344 分配核秒，约 0.69 元。 [八站正式汇总](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003/explore-003/aggregate.json) · [两站首差年和断点](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003/explore-003/scientific-exceedances.json) · [主控逐项复核](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003-acceptance/controller-acceptance.json)

**滚动 004 已完成八站、400 个点年。** 三站全部论文年值及四条长期序列直接通过。五站共有 468 个论文年值超限，首差年前后和终点的 15 件断点均已校验。八站实用 57,467 分配核秒、约 0.80 元。滚动 005 采用预定的八站名单，每点一核最多四小时，预算上限共 32 核时、1.60 元。 [004 正式回执](../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004/explore-004/aggregate.json) · [累计分站及用量](../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004/explore-004/cumulative-ledger.json) · [主控复算](../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004-acceptance/controller-acceptance.json)

**滚动 005 完成 400 个点年。** 六站通过全部论文年值和长期序列。另两站均在 1975 年首次超限，已归档原值、门限和六个断点。滚动 006 用预定名单继续八站，每站一核最多四小时，全批最多 32 核时、1.60 元。 [005 累计台账](../../outputs/reviews/main-physics-20261204/085-225-predecessors-roll005/explore-005/cumulative-ledger.json) · [主控复算](../../outputs/reviews/main-physics-20261204/085-225-predecessors-roll005-acceptance/roll005-recalculation.json)

**滚动 006 已完成 400 个点年，7/8 站直接达标。** 083.0-117.0 的七项论文年值超限已按原门登记。滚动 007 继续使用原名单，每站一核最多四小时，全批最多 32 核时、1.60 元。 [006 逐站台账](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006/explore-006/cumulative-ledger.json) · [复算及下一批范围](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006-acceptance/controller-acceptance.json)

185 的 163 项、305 的 34 项原论文年值超限已完成浮点分支归因。085 与 225 的曙光观测已取回。085 的 2008 年自然前史与单柱恢复臂已有原 365 日日表配对，优先查跨年水差的形成及换水后的年度余差。225 先核 1999 第一个半小时第 9 节点的实际查表和根系乘子，再检验对年值的影响。换站工具可复算已保存的同输入实验和干预后自由续跑，各站自然回执与控制试验分别列出。 [085 和 225 当前证据](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006-acceptance/native-interim.json) · [工具与样例](pft14_case_tools/README.md)

若有同状态、同参数和同一时刻的源码或传递反例，保留修前证据，修后复验该窗及经过相关逻辑的独立对照，再办理最终版长轨验收。对浮点差，可利用原始观测或已核对输入和时钟的原 Fortran 重放，验证两版在同输入下遵循同一逻辑，并实测舍入差如何传播、如何改变相关输出或分支及其对超限的影响。能解释该项超限时，记录差额、证据和适用范围，以“浮点已归因、无需改码”结案。原数值回执按实际门限保留。对仍足以影响判定的未解释余差继续追查。

曙光 185 的首次作业因校验器误读 NetCDF 时间维长度，在完整的 k17520 停止。修复校验后，`129720593` 复用原有程序及这三件年末文件，到达 k140160 并完成取回。两次分配合计实用 3.2556 核时。[续采与核验](../../outputs/reviews/main-physics-20261201/first-eight-185-native-execution/v2-execution/README.md)

**185/1968 首日的根系阈值传播已归因。** 曙光作业 `129741714` 从同一原生 k122640 三文件跑至 k122700，实用 1.1067 分配核时，A/B 同终点的 21,581 个值逐值一致。k122658 第 3 根层在原侧留有微正根权重，JAX 的根权重为零。下一步两侧该层萎蔫余量相同，仅交换上一步根权重就重现了水分胁迫的分离。单换原半小时水分因子后日 GPP 余差为 +4.45×10⁻¹¹ gC/m²/日，日 GPP 和两项呼吸闭合了日 NPP 差。365 日同前驱对账的年均 GPP、NPP 有符号差分别为 +8.77939×10⁻⁶、−1.71745×10⁻⁶ gC/m²/日。最早水文运算的原生节点实参仍缺。[原生运行](../../outputs/reviews/main-physics-20261202/185-first-day-and-strict-followup/185-native/run-verification.json) · [首日读写及交叉对照](../../outputs/reviews/main-physics-20261202/185-first-day-and-strict-followup/185-attribution/README.md) · [全年对账](../../outputs/reviews/main-physics-20261202/185-first-day-and-strict-followup/185-annual-readback.json)

**185/1969 四项论文超限按根系浮点阈值传播结案。** 原 A/1967 启动的 JAX 在次年首日进入萎蔫阈值。一次受控实验在 k122659 把原 Fortran 实测的微正根权重恢复到第 3 层，第 6 层扣等量保持归一。1968 年日 GPP、NPP 与原 B 的最大绝差降到 2.39×10⁻⁹ 和 1.77×10⁻⁹ gC/m²/日，年末活动土块液水与原 A 的最大差降到 2.35×10⁻¹² m³/m³。经正式三文件进入 1969 年并自然算完，原先四项论文超限均回到原门内，20 项可比严格年度值也通过。1969 秋季的日量对照来自两条 JAX 路线，原历史年史提供全年参照。[实际改值和两年对照](../../outputs/reviews/main-physics-20261202/185-root-and-water-controls/root-verification.json) · [独立读回](../../outputs/reviews/main-physics-20261202/185-root-and-water-controls/independent-review.md)

**185 的诊断续跑已到 2010 年末 k876000。** 以 1961–1968 年探索 Linux 原自然年表的 32 项、1969 年诊断后正式文件启动的 4 项和 1970–2010 年从该前驱接续的 164 项组成 50 年对照。四项指标合计 200/200 在原论文门内，原已通过的 37 项继续通过。末段 1992–2010 在 Windows 自 k543121 实跑 19 年，新增 76/76 个论文值过门。内部严格诊断通过 531/532，1994 年 AGB 的七个碳组分按原文件单精度舍入后逐值等于原档，按原聚合式精确复现原值，严格超限照录。正式协议 2 按无干预轨迹统计为 12/16。[逐年来源及判定](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/diagnostic-50-year-comparison.csv) · [1994 年 AGB 复算](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/1994-agb-diagnostic.json) · [末年回执](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/run/receipt-through-2010.json)

185/1969 的曙光备选方案可补 365 日日碳及首日、第 44–46 日和第 253 日的 242 个半小时原生操作数，供需要判断具体自然选臂时使用。该单份作业上限 4 分配核时，现有年度归因已验收。探索正式严格作业 `17093395` 的 1969 自产轨迹仍按 0/4 项论文指标、3/28 项内部诊断登记。完整 50 年请求已读回九年断点 k157680，下一步 k157681。四站严格复跑共完成 23 个点年，余 177 个。本作业实耗 2,099 核秒，约 0.02915 元。[可选的原生观测](../../outputs/reviews/main-physics-20261202/four-site-1969-followup/185-native-plan/README.md) · [探索原严格断点](../../outputs/reviews/main-physics-20261202/four-site-1969-followup/explore-strict/verified-return.json)

**2026-12-02 用户已批准 085、225、305 三份曙光重建作业，主控已转交 Sol 执行。** 首个目标分别为 085 的 2003 年、225 的 1999 年和 305 的 2000 年。各自从 1961 年重建前史，逐年核对已有论文年值，再从同一组三文件运行有无额外观测的目标年，取得逐日碳量、根区水分及光合实参。每站在 `jcwu` 下使用已有额度，独立申请 1 节点、1 MPI 进程、8 CPU、16 GiB，最多 3 小时，三份合计上限 72 分配核时。085 的批准范围涵盖 2003 年与 2007 年，分别追查首个内部诊断差异和首个论文 NPP 超限。[三站参数和命令](../../outputs/reviews/main-physics-20261202/185-first-day-and-strict-followup/other-native-frontiers/README.md) · [085 同一次分配覆盖 2007 的方案](../../outputs/reviews/main-physics-20261202/185-restart-lineage/085-continuation/README.md)

曙光首轮作业 085（129795842）、225（129796247）、305（129795838）均完成 1961 年。九份重启文件都在第 17520 步，三站的 12 个论文年值逐值吻合原年史。年末校验脚本把 NetCDF 的时间维长度 1 也读成了时间值，导致三个作业随后退出。修订后的脚本只读取数据段，已用三站原件及错误时间用例复核。首轮合计实用 11,528 核秒（3.2022 核时）。主控已在原批准额度内核定三站各自从 1961 年末续跑，复用各站的已编译程序，每站最多 8 CPU × 2 小时 50 分钟。合计最多再用 68 核时，两轮总上限约 71.2022 核时。[首年独立读回与记账](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/native-1961-independent.md) · [时钟校验结果](../../outputs/reviews/main-physics-20261202/four-site-resumed-native-execution/recovery/clock-regression.json) · [恢复包及执行目录](../../outputs/reviews/main-physics-20261202/four-site-resumed-native-execution/recovery/recovery-identities.json)

三站均从各自 k17520 断点接续。225 作业 `129800690`、305 作业 `129800668` 正常完成。085 作业 `129800759` 完成 2003 年有无观测的两条路线，随后脚本在 2004 年开始前按启动时的静态 EndTime 判断余时而退出。首两轮合计使用 70,376 分配核秒（19.5489 核时）。[三站调度终态](../../outputs/reviews/main-physics-20261202/four-site-resumed-native-execution/recovery/_batch/receipts/watch-recovery-043.stdout) · [085 停机原因](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/085-native-2003-independent.md)

085/2007 的首次尾段作业 `129808113` 在观测代码编译时退出，用时 123 秒、984 分配核秒。ifort 检出 HYDROL 两处重复的条件语句残行。修订版作业 `129810516` 成功完成，实用 696 秒、5,568 分配核秒。A 从 k753360 算完 2004–2007，16 项论文年值逐值吻合赵哲年史。B 从 A/2006 的 k805920 三文件重放 2007，与 A 的同终点三份重启和年史共 22,437 项值逐值相同，已取回 365 日日碳及 k808368–808464 的原生水分和光合记录。至该作业，三站合计实用 76,928 分配核秒（21.3689 核时）。[首次失败及修订](../../outputs/reviews/main-physics-20261202/085-2007-tail-execution/revision-v2/README.md) · [调度终态与原生逐值结果](../../outputs/reviews/main-physics-20261202/085-2007-tail-v2-execution/README.md)

305 补采作业 `129813635` 完成 2000 年积分。后处理脚本把实际的 12 个 DIFFUCO 输入列按 15 列解析，调度终态为 `FAILED 1:0`。完整原日志已按服务器散列取回。365 日日量、两个各 146 步的窗口均完整，三份年末重启和年史的 22,437 个值分别与旧 A、B 逐值相同。此作业实用 3,808 分配核秒。085、225、305 本批九份曙光作业合计 80,736 分配核秒（22.4267 核时）。恢复接力后，225/1999 和 085/2007 的定点观测已由曙光受理，作业号分别为 `129831833`、`129832046`。两项均申请 8 CPU、16 GiB，最长分别为 60 分钟、30 分钟，计入原三站总额度。[305 独立原档读回](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/305-first-late-native-independent.md) · [九份作业账务](../../outputs/reviews/main-physics-20261202/four-site-resumed-integration/cancon-accounting.json) · [225 草案进度](../../outputs/reviews/main-physics-20261202/225-1999-residual-windows/README.md) · [225 新作业提交回执](../../outputs/reviews/main-physics-20261202/225-1999-residual-native-execution/225/submit.json) · [085 新作业提交回执](../../outputs/reviews/main-physics-20261202/085-2007-root-windows-native-execution/085/submit.json)

225 预检中有一笔气象首记录摘自北纬 21°。原校准、年史与上传方案均使用东经 45°、南纬 21°，零基格点 (112,55)。对旧预检标注做纠错或删除后，三种模式共 41 份实际生成的配置均逐字节相同。取回读者已实测拒绝两路同时错格的原年史和三文件。085 的 2007 年均 NPP 正差为 +0.006650 gC/m²/日，其中 JAX 的维持呼吸少 0.005443 gC/m²/日。该年的逐日原因仍需对应的原始轨迹。[225 格点正反对照](../../outputs/reviews/main-physics-20261202/185-restart-lineage/225-grid/README.md) · [085 和 305 年史对账](../../outputs/reviews/main-physics-20261202/four-site-1969-followup/085-305/README.md)

## Earlier Controller Decision (2026-11-13)

Current execution update (2026-11-18): parameter/state closeout is accepted at
main `000d5307ede59df6b8f51d015d0ad5cf17f79845`. The user now explicitly
authorizes an event-driven relay between the existing Sol chat and controller
until [physics/branch closeout](physics_branch_closeout_plan.md) is accepted.
That plan governs current packets and completion callbacks. It supersedes the
old immediate assignment and manual-only follow-up below, while retaining
the engineering policy and release gates. No scheduled automation or whole-model
integration is started by this update.

This section and the execution order below govern current main hardening.
The July implementation notes retained below are historical evidence, not a
current-source acceptance claim or an instruction to restart completed work.
The release authority remains the
[PFT14 equivalence contract](pft14_equivalence_delivery_contract.md).

The user requests source-semantic equivalence and maintainable repairs. Keep
the existing process/driver/runner architecture and the explicit JAX state
design. Functional state, pytrees, JIT and other necessary JAX restructuring
are acceptable when they preserve the source contract. No general rewrite of
JAX or cleanup of original Fortran is planned.

The main engineering risk to reduce is drift between parameter/state owners
at cold start, first day, ordinary steps, compiled steps, day/year boundaries
and restart I/O. A repair should close the relevant real paths, not only a
helper. Consolidate genuinely shared field/default/adapter rules locally;
keep intentional phase-specific behavior explicit. Do not introduce one
unconditional state copier across different Fortran phases.

For each accepted repair retain source necessity, a reproducible old failure
and new pass, caller/writeback coverage, exact commit, and evidence limits in
the existing correction records. Keep structural cleanup separable from
semantic changes. Avoid point-specific exceptions, silent fallback defaults,
parameter tuning and tolerance changes that conceal lost or incorrect state.
Maintain relevant provenance and update stale nearby documentation.

Natural floating-point sensitivity is a separate finding from a translation
defect. Once the native observations, source conditions and bounded same-input
checks support that conclusion, record its scope and stop reopening the same
causal question without new contradictory evidence. Do not require bit identity
or a unique machine-instruction explanation. A small unexplained difference is
not automatically roundoff; a bounded numeric attribution does not make a
failed strict-state or scientific gate pass. Keep these acceptance results
separate and retain the original thresholds.

### Starting Point And Immediate Work

- Published baseline for this decision: main
  `73c942b9f086e6ac8255c5fc03ac21155e896376`. C1-C40 and their existing
  evidence are reused, not re-audited from scratch. Their scopes and historical
  producer identities remain in [the current review](main_physics_review.md),
  [the correction index](shared_core_branch_review.md) and
  [the origins audit](correction_origins.md).
- The existing Sol owner continues the assigned offline DOC/carbon accounting
  of saved 319/1962 memory/file-restart outputs. That assignment has zero new
  model integrations or remote runs. Determine physical units, geometry,
  weighting, stock differences and missing flux observations; do not turn a
  raw coordinate sum into physical mass or infer unrecorded fluxes.
- Retain the open DOC/full-restart-state limits, independent thermal
  initialization/first-consumer numerical truth, explicit-snow maxmass domain,
  and historical 001 input/IOIPSL identity limits. These are not all confirmed
  bugs. Source/schema gaps retained in the current review must also be included
  in the remaining-work reconciliation; this short list is not exhaustive.
- The next execution package reconciles the existing source/state ledgers with
  accepted evidence into one finite remaining-work table. Reuse accepted gas
  lifecycle and original-bug provenance work. Independent source checks need
  not wait for another DOC trajectory or for unavailable historical identity.
- Continue manual coordination through the existing Sol owner. The controller
  owns scope, scientific judgments and acceptance. Finish coherent packages
  rather than stopping after each small finding. Daily/global synchronization
  remains paused until main reaches the agreed handoff checkpoint.

## Non-Negotiables

- Fortran source is the process truth.
- Reference outputs and traces validate source-backed implementations; they do
  not replace source provenance.
- Do not bridge gaps with approximations, tuning, or "make it run first" logic.
- Every supported process or branch must have a Fortran file, subroutine, and
  line-span reference or an audited trace contract.
- Single-point paper-case closure proves only that active path. It is not
  coverage of PFT14-relevant conditional branches.
- The paper-scale spatial product is a mosaic of independent single-landpoint
  cases, not one `nbp_glo>1` multi-landpoint routing run. Current paper
  reproduction should therefore prioritize one-cell driver parity, restart
  handoff, and 669-case orchestration before true multi-landpoint routing.
- Passing all 669 paper mosaic cases is still only the paper-workflow target.
  It must not be used to defer source-driven audit and equivalence of PFT14
  branches that could activate after changing forcing data, landpoint state,
  hydrological/salinity/tide conditions, or continuous model parameters.
- The current execution focus is PFT14 semantic closure. The 669 cases validate
  and assemble the paper product after source and state closure; they do not
  multiply the amount of model process logic to port.
- Do not spend near-term implementation effort on branches that require
  non-mangrove PFT roles or unrelated management switches and cannot activate
  merely by changing PFT14 forcing, grid, or continuous parameters.

## Execution Order

1. **Reconcile the remaining coverage.** Reuse `pft14_reachable_ledger.yaml`,
   source-owner/arm-disposition ledgers, branch micro-case matrices,
   `restart_state_lifecycle.yaml`, compiled-state records and accepted reviews.
   For each relevant source branch/state edge record its existing evidence
   level, actual production owner/caller, producer identity, supported domain,
   missing evidence and next smallest action. Distinguish confirmed defects,
   untested paths, numeric sensitivities and unavailable reference identity.
   Do not inflate coverage from a test count or an old generic `verified` label.
2. **Close state and parameter seams first.** Check effective configuration,
   source defaults, units, shapes/axes, update phase, masks, integer/index rules,
   and writeback from cold/restart initialization through the real first-day,
   ordinary, compiled, day-end/year-end and file writer/reader paths. Use
   nondefault distinguishable inputs so defaults cannot hide omissions. Make
   shared contracts executable where feasible, retaining phase-specific rules.
   This complements, rather than repeats, the accepted gas lifecycle cases.
3. **Complete module semantic coverage.** Work through driver/forcing/parameters,
   HYDROL/DIFFUCO/ENERBIL/THERMOSOIL, STOMATE including carbon/DOC, and
   restart/modelout. Select only unresolved entries from step 1. Pair source
   conditions, sequential mutations, callers and returned state with original
   Fortran micro-drivers or audited immutable boundaries. Use legal cases on
   both sides of thresholds, zero/nonzero and mask/configuration combinations;
   do not wait for long runs to happen to trigger them. Validate complete
   same-input tuples before attributing cross-trajectory differences to code.
4. **Protect each closure automatically.** As steps 2-3 land, add lightweight
   core regressions and ledger/ownership checks to CI, alongside the existing
   CLI/configuration smoke checks. Exercise the production compiled route at
   the appropriate bounded gate; Python helper or JAX-vs-JAX passes alone do
   not supply Fortran truth. Keep external-data/Fortran/long-running gates
   separate from fast CI. Every repair carries its targeted regression and
   source rationale; do not defer all protection until the final sweep.
5. **Validate integration on a declared release candidate.** Choose a small
   representative set from the branch/state coverage map, including cold start,
   nondefault file restart, day/year handoff and relevant hydrology/snow/carbon
   regimes. Compare declared outputs, carried state and unit-consistent balance
   checks at matching boundaries. Reuse unchanged evidence with an explicit
   source/input bridge; historical runs keep their original producer. Only
   after source/state closure and representative gates, run the contract's
   complete 669-case independent-single-landpoint acceptance when assets and
   execution resources are available. This plan does not launch that workload.

### Progress And Completion

The next coverage reconciliation must publish counts against a stated source
and state denominator: classified entries, each evidence level, missing
production edges, confirmed unfixed defects, and numerical/reference limits.
Report both the counts closed and the remaining work after each coherent
package; do not estimate a completion percentage from the number of bugs fixed.

The stopping condition is the release gates in the equivalence contract:
reachable branches classified and production-verified, no missing/ambiguous
required state edges, and the declared integration/scientific checks passed.
Accepted floating-point effects retain their bounded status; unresolved or
failed gates remain visible. Completion is a claim about the declared PFT14
domain, not a guarantee covering every original ORCHIDEE configuration or all
possible real-valued inputs. A missing historical producer may bound a
historical comparison without blocking unrelated source work; a new identified
Fortran reference cannot retroactively supply that historical identity.

## Historical Implementation Track (Through 2026-07-09)

1. LCC local dispatcher and state writeback are source-backed through
   `gross_glcc_firstday_fh` allocation, receiver application, product-pool
   aging, and restart/season state update.
2. Paper mosaic orchestration is now represented explicitly:
   `configs/orchidee_man_250919.yaml` records the 669 independent
   single-landpoint execution unit, `jax_orchidee.driver.paper_mosaic`
   discovers `arg2_*/*/I*/S*/run.def` case directories, builds manifest rows
   with run-definition zoom metadata and reference-history availability, and
   emits deterministic case-year tasks for validation runners. The
   `scripts/dev/inspect_paper_mosaic_cases.py` CLI audits case counts, missing
   history years, one-cell history dimensions, and optional case-year task
   readiness. The manifest summary explicitly keeps changed forcing,
   landpoint-state, and continuous-parameter PFT14 branch audit outside the
   paper mosaic closure claim.
   Driver bundle preparation now threads the selected case `run.def` through
   both domain zoom metadata and run-scalar/PFT parameter reads, so 669-case
   runs and future parameter experiments do not silently mix case-specific
   limits with default run-scalar values.
   Archived case `run.def` files are not assumed to contain materialized
   Fortran defaults: `jax_orchidee.driver.run_def_materialization` merges the
   audited base `used_run.def` defaults with static case overrides while
   excluding year-dynamic forcing, CO2, and restart keys. The
   `scripts/dev/materialize_paper_mosaic_run_defs.py` CLI now writes
   per-case complete `used_run.def` files under `outputs/`, and the local
   reference case prepares a driver context from that generated file.
   Runtime task readiness now also requires case-local `driver_start.nc`,
   `sechiba_start.nc`, and `stomate_start.nc`. The driver restart aggregator,
   first-step STOMATE boundary, and prepared driver context accept an explicit
   case run directory, so mosaic execution can use the selected landpoint's
   restart files rather than silently falling back to the default local
   reference case.
3. Minimal daily `do_now_stomate_lcchange` scheduling for the supported
   multi-age gross-LCC branch is covered by a micro-case: inactive scheduling
   returns state unchanged; active scheduling requires explicit GLCC matrices,
   mapping arrays, process outputs, clears the switch, sets the done flag, and
   normalizes post-LCC `veget_max`.
4. Remaining LCC branch work is source-driven: ordinary non-age-class
   `lcchange_main` is covered for the MICT leak-pool path with explicit daily
   state writeback; non-age-class `lcchange_deffire` is covered for the
   `OK_PC=.FALSE.` legacy litter/carbon path with explicit fire-proxy inputs.
   Non-degenerate `SingleAgeClass` gross-LCC first-day allocation and daily
   dispatch are now covered against `stomate_glcchange_SinAgeC_fh.f90` for the
   simplified harvest aggregation, `glcc_compensation_full`, and downstream
   receiver/product-pool boundary. Peat dynamic-cover/agripeat daily entry
   variants are now covered for their source hard-coded paths, including
   `ok_pc=True` deepC redistribution and restart-state writeback through the
   daily dispatcher. Age-class gross LCC ignores `dyn_peat`/`agri_peat` after
   the separate peat-cover boundary, matching the source section order. A
   multi-age gross-LCC multi-transition stress case is covered against explicit
   allocation-plus-apply composition. The multi-age gross-LCC deforestation-fire
   proxy boundary is covered for tree-to-non-tree transitions from
   `glcc_pftmtc`. OK_PC/deep_carbcycle now has local restart-gas firstcall,
   source-order explicit deep-carbon kernels, and two-day sidecar handoff
   micro-cases. A 2026-07-09 narrow server run confirmed that the unmodified
   full Fortran driver aborts at `stomate.f90::stomate_main` lines 3093-3127
   when `OK_LEAK=n`; combined with `control.f90` lines 271-278 forcing
   `OK_PC=.FALSE.` whenever `OK_LEAK=y`, this makes daily OK_PC/deep_carbcycle
   full-driver tracing unreachable without changing Fortran truth. Keep OK_PC
   as source-local branch coverage unless the project explicitly changes that
   Fortran guard.
5. Restart/SAVE annual-memory audit now has three source-ledger assets:
   `stomate_io` restart-field scan, `src_stomate` SAVE-state scan, and a
   focused 56-field active annual-memory audit. The broad SAVE coverage audit
   now classifies all 1094 SAVE records with 0 unclassified records.
6. The broad PFT14-relevant SAVE backlog is cleared in the audit. Former
   leak/permafrost/DGVM-light records were either moved to source-covered local
   process state (`rootlev`, `z_root`, cryoturbation coefficients, `Cmax`,
   Moyano moisture scratch, and `fpc_max`), static configuration
   (`use_new_cryoturbation`, cryoturbation method/depth/diffusion constants),
   paper-inactive OK_PC/permafrost-Cforcing daily buffers, or source-local
   snow-geometry caches with no downstream active OK_LEAK state effect.
   `stomate_permafrost_soilcarbon.f90` SAVE records remain routed to the
   inactive OK_PC/deep-cycling branch ledger because the paper run has
   `OK_PC = n` and `STOMATE_CFORCING_PF_NM = NONE`.
   Annual/multiyear runs remain validation gates, not branch discovery.
7. The SECHIBA branch ledger is tracked in
   `docs/source_audits/sechiba_pft14_branch_microcase_matrix.md`. Near-term
   PFT14-relevant SECHIBA branch work should come from that matrix, especially
   explicit-snow nonzero cases if any of the 669 landpoint cases can activate
   snow. The switch-driven bucket-snow path now has HYDROL, CONDVEG, ENERBIL,
   and THERMOSOIL no-explicit-snow local handoff coverage. `READ_LAI=y` is
   covered for explicit already-interpolated `laimap` payloads through
   `slowproc_lai` and cold-start `slowproc_veget`; LAI-map file interpolation
   remains a separate source boundary. True
   multi-landpoint routing is not a paper blocker because the paper product is
   assembled from independent `nbp_glo=1` cases; routing/LD_DOC should only
   re-enter the near-term track if a target workflow enables `nbp_glo>1`
   routing or long-distance DOC.
8. DGVM local kernels include pftinout/light/establish/cover/kill and now the
   `stomate_season` annual `ok_dgvm=true` maxfpc/leaf-mass relaxation branch.
   Remaining DGVM work is run-level validation/configuration if that switch is
   promoted to a target workflow, not a known unimplemented local annual-memory
   formula.
9. Continue branch micro-case matrix updates after each supported branch.
10. Explicitly defer grassland/crop/STICS/fire and other non-PFT14 natural
   triggers unless the project scope changes. These branches may remain guarded
   or locally tested, but they should not displace peat, DOC, hydrology,
   restart, or OK_LEAK/OK_PC work.
11. Near-term work must return to source-driven PFT14 branch closure whenever
    paper mosaic orchestration is sufficient for validation. Adding more
    669-case plumbing is lower priority than clearing PFT14-relevant source
    guards and micro-cases.

## 2026-07-09 Closure Checkpoint

Current executable evidence supports the intended closure target without
expanding the claim beyond available assets:

- Local paper mosaic discovery currently sees only the checked-in
  `case_001_071` asset. That case is runtime-ready with its local
  `driver_start.nc`, `sechiba_start.nc`, `stomate_start.nc`, reference
  `stomate_history_1961.nc`, and materialized `used_run.def`. This confirms
  the independent single-landpoint execution protocol locally; it is not a
  claim that all 669 paper cases are present in the local workspace.
- Focused modelout, paper-mosaic, branch-ledger, and switch-guard tests pass:
  `tests/unit/test_stomate_modelout.py`,
  `tests/unit/test_paper_mosaic.py`,
  `tests/unit/test_pft14_branch_ledgers.py`,
  `tests/unit/test_driver_orchestration_switches.py`, and
  `tests/parity/test_stomate_pft14_parameters_modelout.py`.
- Driver-level three-day gates pass for scaffold, lite modelout, compact
  later-day modelout, and year-handoff contract tests in
  `tests/parity/test_driver_1961_orchestration.py`. These gates confirm the
  local chain can carry forcing-driven state through day-end modelout and a
  rebased year-handoff packet without missing dynamic components.
- STOMATE entry-boundary tests now distinguish legacy bridge-trace gaps from
  the current source-backed production assembly. The bridge trace alone still
  reports missing thermosoil/static/restart/hydrol/erosion fields, but
  `tests/unit/test_stomate_entry.py::test_fully_sourced_entry_payload_has_no_blocking_process_gaps`
  assembles the corresponding driver, slowproc, restart, thermosoil, hydrol,
  erosion, and no-routing sources and leaves no blocking process input gaps;
  only IO handle arguments remain outside the ecological process state.
- Focused PFT14-conditional STOMATE branch regressions pass for LCC/agripeat,
  DGVM/PFT in-out, OK_PC/deep-carbon source-local kernels, dynamic peat,
  fixed cryoturbation, LD_DOC, Cforcing, season, and restart classifications.
- Focused PFT14-conditional SECHIBA/soil/energy regressions pass for bucket
  snow, peat and water-table hydrology, irrigation/flood boundaries,
  explicit-snow switch handling, LD_DOC/OK_LEAK coupling, and no-routing
  single-landpoint behavior.
- The retained five-year annual validation
  `outputs/reference_mode/multiyear_1961_1965_current_paper_csv_gate.json`
  completes 1961-1965 with zero year-handoff gaps and annual modelout
  absolute errors below `1e-6` scale for the recorded AGB/BGB/GPP/NPP fields.
- The follow-up closure sweep is recorded in
  `docs/source_audits/pft14_closure_sweep_20260709.md`. It classifies stale
  bridge-trace wording separately from current source-backed production
  closure, keeps routing as a production asset gate for `nbp_glo>1`, and
  leaves non-PFT14 natural-trigger branches guarded rather than counted as
  near-term PFT14 semantic work.

Remaining work must continue to respect the same boundary: source-driven
PFT14 branch closure first, performance before routine long mosaics, and full
669-case paper validation only when those case assets are available.

## Current PFT14-Relevant Priority

1. `PFT14 active`: current paper-case forcing-to-modelout, restart/year
   handoff, 669 independent single-landpoint case orchestration,
   HYDROL/DIFFUCO/ENERBIL/THERMOSOIL, OK_LEAK, TF-DOC, peat/perma-peat active
   path, and modelout diagnostics.
2. `PFT14 conditional`: branches that still concern mangrove peat/DOC/water or
   redox/soil state but require switches not active in the paper run, including
   OK_PC/deep_carbcycle, dynamic peat, LD_DOC, fixed cryoturbation, DGVM, and
   PFT14 LCC/agripeat scenarios.
3. `Non-PFT14 natural trigger`: grassland grazing/cutting, crop/STICS, ordinary
   grassland management, and fire. These do not naturally activate by changing
   PFT14 forcing/grid/continuous parameters and are not current closure targets.

## Execution Boundaries And Escalation

- A roadmap entry is not a new model-run or resource grant. Apply the current
  package's existing authorization; prepare any genuinely out-of-scope capture
  or compute request concretely before asking the user to decide.
- Routine in-scope fixes, validation and related documentation should finish
  within their assigned coherent package. Source ambiguity that changes the
  intended model semantics goes to the controller before choosing a behavior.
- Report a confirmed defect in an accepted path with its affected evidence and
  a minimal regression; do not discard unrelated completed validation.
- Delivery includes actual artifacts, checks performed, remaining uncertainty
  and one prioritized next package. Follow the current human-authorized relay
  in `physics_branch_closeout_plan.md`: one completion callback after sealing,
  followed by controller acceptance. No scheduled messages or repetitive polls.

## Performance Rule

Optimize only with profile evidence, A/B timing, and semantic verification.
Do not keep a faster path if it changes numerical semantics without an explicit
tolerance decision in the numeric ledger.
