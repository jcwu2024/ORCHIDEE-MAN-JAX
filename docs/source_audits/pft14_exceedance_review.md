# PFT14 站点超限复查

同一处根层分支，在 185 站影响了 163 个论文年值，在 305 站影响了 34 个。复查的单位是站点从第一次分离起的状态演变。其后的年份可以沿同一个断点连续核对。本文中的四站实例使用生产版 `6a006d79`（C108）。正式协议 2 记录无干预轨迹，浮点归因另记适用站、指标和年份。[预设门限](paper_scientific_acceptance_policy.md) · [逐站验收账](main_review_progress.md)

## 新批次从哪里开始

准备给超限归因时，先用已有年表和断点核对诊断轨迹是否复现正式年值和年末状态。225 的同一份 1998 年末断点在 Linux 编译、Windows 编译和 Windows 严格运行中，次年的四项论文值分别通过 2、4、2 项。这时有判别力的下一步是从该断点在原平台复现年度失败，沿同一轨迹核对首次有后继影响的写出和读取。若现有实验证据只解释另一条轨迹上的局部差异，就记下未决范围与最小缺证，结束该轮短窗比较。 [225 的三条年度轨迹和复算入口](../../outputs/reviews/main-physics-20261204/085-225-annual-decision/225/README.md)

从仓库根目录可以用 225 的 1999 年案例练习筛查。第二批保存的是 1961–2010 全段结果，从中可定位首差年。将下面两个输入换成新批次对应的汇总和站点结果即可。

```powershell
$batch = 'outputs/reviews/main-physics-20261201/second-eight-forward-execution'
$result = "$batch/runs/compiled-snapshot/results/225.0-069.0/compiled_1961_2010.json"
$screen = 'outputs/reviews/pft14-triage/225-' + [guid]::NewGuid().ToString('N') + '.json'
conda run -n ORCJAX python -B scripts/dev/triage_pft14_annual.py --policy "$batch/aggregate.json" --output $screen $result
(Get-Content -LiteralPath $screen -Raw | ConvertFrom-Json).runs[0].first_recorded_scientific_exceedance
```

该例应得到 1999 年的 GPP、NPP，前一年末为 `k665760`。同一政策回执、批次和模式下可传入多个站点结果。报告将时间不完整、仅内部诊断超限、论文年值超限及完整序列的偏差分别列出，正式站点分类仍来自协议 2 回执。

用前 16 站的完整年表测试，工具从 3,200 个论文年值中复现了 219 个超限，四站的首次论文超限年分别为 085 的 2007 年、185 的 1969 年、225 的 1999 年和 305 的 2000 年。缺年时报告只列已完成的年份，有完整配对状态但缺批次身份的旧严格断点会标出身份待核。[筛查程序](../../scripts/dev/triage_pft14_annual.py) · [16 站复算与异常输入检验](../../outputs/reviews/main-physics-20261202/pft14-diagnostic-reuse/controller/qa-8fab5e93/verification.json)

滚动 003 的八站均连续跑完 1961–2010 年。067.0-115.0 在 1986 年的 AGB、BGB、NPP 和 071.0-117.0 在 1975 年的 GPP、NPP 首次超过论文门限。对新站先存完整年表、长期序列、首差年前后和末年断点，待现有两站查因完成再处理。论文生物量按 Mg 干物质/ha 逐年对照，原始碳组分按 gC/m² 对照。 [新站逐项超限和断点](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003/explore-003/scientific-exceedances.json) · [主控逐项复核](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003-acceptance/controller-acceptance.json)

滚动 004 的八个求解进程均正常完成，其中五个站的验收程序因论文超限返回 1。已在编译路线的原值上重算 468 项超限，验过五站首差年前后及末年的 15 个断点。新增点仅登记。核查作业时要同时读取底层求解退出码、实际年末时钟和正式验收退出码。 [五站首年、各年超限和断点](../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004/explore-004/scientific-exceedances.json) · [逐站复核](../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004-acceptance/controller-acceptance.json)

滚动 005 的八站全部完成了 50 年。081.0-113.0 和 083.0-105.0 的首次论文超限都在 1975 年，分别涉及 GPP/NPP 和 BGB/GPP/NPP。各保留了 1974、1975、2010 年末断点，新增两站先登记。 [逐项复算及六份断点散列](../../outputs/reviews/main-physics-20261204/085-225-predecessors-roll005-acceptance/roll005-recalculation.json)

滚动 006 的 083.0-117.0 在 2008 年首次同时出现 GPP、NPP 论文超限，七项年值及三个检查点均已登记。 [数值与时钟](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006/explore-006/scientific-exceedances.json)

滚动 007 的 089.0-111.0 在 1969 年首次出现 NPP 论文超限。已保存其 140 项超限原值、原限和三个同钟断点，供后续按同一流程复查。 [首差年与断点](../../outputs/reviews/main-physics-20261204/085-225-annual-roll007/explore-007/scientific-exceedances.json)

滚动 008 有两个新站首次超出论文 NPP 门限，093.0-101.0 在 1987 年，095.0-099.0 在 1997 年。各站首差年前后及 2010 年末的状态散列已与回传归档核对。 [两站年值与断点](../../outputs/reviews/main-physics-20261204/085-225-root-rhs-roll008/explore-008/scientific-exceedances.json)

1. **先读已有年度结果。** 在同一生产版、站点、参考年史和执行模式下，分别找出第一个内部诊断超限年、第一个论文指标超限年、最大差和受影响的后续年份。四项指标全部逐年过门时仍要看各自的 50 年归一化偏差和均方根误差。缺年、停机、错站或时钟错配先处理运行回执。只有严格诊断超限时保留记录，可先用原年史的存储精度和聚合顺序核对。[正式验收程序](../../scripts/dev/run_paper_landpoint_acceptance.py) · [185/1994 生物量单精度复算](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/1994-agb-diagnostic.json)
2. **用现存前驱确定从哪一年查。** 取首差年以前最近的可核实断点，检查文件内的实际源步、站点、气象时轴及 CO₂。若有同钟原三件，通过同一个 JAX 文件入口分别续接自产和原生状态。两条路线均超限时可集中看该年内，两者给出不同判定时优先查年初状态及其来源。年史通常每年只有一个样本，逐日贡献需要逐日记录。先用日 GPP 和两类呼吸的**有符号差**找贡献最大的窗口，同时检查相消。[同前驱的 305/2000](../../outputs/reviews/main-physics-20261202/four-site-resumed-305/after-native/README.md) · [085/2007 两种前驱](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/085-self-file-2007-independent.md)
3. **按假设选最短有判别力的窗口。** 若疑似根层供水，核对活动土块、实际根层的液水与萎蔫阈值、根权写回及下一半小时光合过程实读的水分因子。若分歧先出现在日末碳收支，直接检查汇日 GPP、两项呼吸及实际扣库分支。先用已有两侧的同相位实参重放相应 Fortran 和 JAX 组件。缺关键原生写入或读取时，再补该年、该窗口。已验证的组件、观察字段和解析器都可复用。[全年首差索引与气象核对](../../outputs/reviews/main-physics-20261201/cross-site-first-divergence/README.md) · [原工具快照与恢复方法](pft14_case_tools/README.md)
4. **按误差是否改变后续状态选择复验。** 输出舍入能从原档组分直接复算时，用该记录解释相应指标。若分支改变了状态，先验带观测且不换值的对照能复现正常结果，再只在实际读口恢复有原生证据的分支输入。从现有断点自由续跑，比较原先超限的指标、受影响的后续年份和序列，并检查有无新超限。只对已解释的指标和年份结案，剩余差异从首个有意义的窗口继续。同输入仍出现可复现的源逻辑或状态传递错误，按原过程修复并在受影响的正常入口复验。正式协议回执始终指向无干预运行。[原版与受控的 185 逐年对照](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/diagnostic-50-year-comparison.csv) · [305 十年接续及完整序列](../../outputs/reviews/main-physics-20261202/three-site-root-independent/305-continuation-independent.md)

## 四站中可直接借用的证据

已有同钟的土柱和根权记录时，可使用 `water-audit/audit_water.py`。它从本站原年史复算每项论文门限，读回已存的局部分支、同输入试验和受控续跑，分别列出恢复、仍超限和新增超限的年值。185、305 的归档可重现已结案结果，225 的 1999–2001 年示例同时保留 1999 年 GPP 和 2001 年 NPP 的余差。新站只有年史时仍先用本页的年度筛查。 [配置和运行命令](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006/water-audit/README.md) · [版本化快照及恢复](pft14_case_tools/README.md)

遇到查表系数差，先用实际含水量、上下界和土层参数重放两侧的双精度位模式。225 的三种对照分别只在首步换三个系数、全年换三个表项、连续三年按同一舍入规则重建整张表。第一种在首日日末已合流，第二种使 1999 年 GPP 达标，第三种使全部表项匹配 GNU Fortran，1999 年 GPP、NPP 仍超限。保存每个对照实际改动的表项、持续时间和后续使用的前态，才能判断特定舍入差影响了哪些年值。 [单步复算](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006/225-followup/single-pulse.md) · [三个表项的年度结果](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006-acceptance/controlled-annual-readback.json) · [整张表的三年结果](../../outputs/reviews/main-physics-20261204/085-225-annual-roll007-acceptance/225-full-table-readback.json)

查根层选择时，先在同一前态上比较干预前、干预后的逐日有符号碳差，再核对四项全年指标。085 的自然轨迹和年初换水轨迹在第 315–336 日的累计 NPP 差分别为 −68.21 和 +0.00829 gC/m²。在自然轨迹第 318 日只换一次原生根权，全年累计 NPP 缺口缩小 92.4%，另外两项生物量却新超限。原生写入、下一步读取和年末四项都可从同一份回执复核。 [两种前态的日账](../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006/085-followup/README.md) · [单次恢复根权的复算脚本](../../outputs/reviews/main-physics-20261204/085-225-annual-roll007-acceptance/verify_085_root_2008.py) · [逐日与年度结果](../../outputs/reviews/main-physics-20261204/085-225-annual-roll007-acceptance/085-root-2008-readback.json)

若根层在两侧落到萎蔫线两边，先把**节点液水到分层水量**这一段单独复算。用同一组节点输入检验分层公式的误差量级，再对照前一步的整柱和各层余水，可以判断下一次取证该记录哪些水通量、求解和写回。若日 NPP 差集中于少数几天，保持当天日末碳库与呼吸实参，只换原生实测日 GPP，可量出上游光合对当天扣库的影响。自由续年的实际通过项和新增超限项另从真实年末断点计数。 [085 分层积分](../../outputs/reviews/main-physics-20261204/085-225-root-rhs-roll008/085-water-origin/README.md) · [225 三日日末对照](../../outputs/reviews/main-physics-20261204/085-225-annual-roll007/225-rhs-d317/README.md) · [换站工具和数据要求](pft14_case_tools/README.md)

| 站点 | 最省力的切入点 | 已验证的范围 |
| --- | --- | --- |
| 185.0-097.0 | 1968 年第 1 天，上一半小时原生第 3 层根权为约 `4.13e-16`，JAX 为零。同输入根系和水分算法吻合。 | 只恢复一次根权并保持权重归一，1969 年四项恢复。自产状态接续到 2010 年，原 163 个超限年值全部回到门内。[同输入与单步恢复](../../outputs/reviews/main-physics-20261202/185-root-and-water-controls/README.md) |
| 305.0-073.0 | 2000 年两边共用原 1999 年末三件仍超限。第 32 日第 3 层在萎蔫线附近触发与 185 相同的根权分支。 | 一次恢复原生根权约 `3.44e-16`，当年 GPP、NPP 回到门内，此后十年原 32 个超限也全恢复。严格诊断的剩余差另列。[首年独审](../../outputs/reviews/main-physics-20261202/three-site-root-independent/305-root-2000-independent.md) · [后续十年](../../outputs/reviews/main-physics-20261202/305-2000-root-attribution/continuation/comparison.json) |
| 085.0-105.0 | 用同站同钟的水量写入和下步实读分解抽水反馈。光合供水充足时回到叶碳、叶面积和实际活动叶层。 | 2003 年第 86 日单次换水可恢复 2007 年 NPP。2008 年第 172–175 日，仅换原生叶面积的同输入光合组件复算补回 2.18044 gC/m²。处理后的 2008 年 GPP 达标，NPP 仍超原限，2009 年续跑四项中两项达标。把实际读口、组件效果与自由续跑各自的余差一并保存。 [单节点及多年响应](../../outputs/reviews/main-physics-20261203/085-225-native-causal-v2-execution/085/README.md) · [根权实测与 GNU 重放勘误](../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/085-history/README.md) · [冠层原值及两年结果](../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/085-canopy/README.md) 同一 2007 年末状态只换活动土柱水，2008 年 GPP、NPP 的年均差收窄到 −0.007553、−0.010641 gC/m²/日，两项仍需查因。 [同前驱换水两年对照](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003/085/README.md) 第 59 日离线同时置换实际湿量与残余水掩码才复现下一步供水，需在原相位查这两个输入的生产过程。 [根区复算与原生边界](../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004/085/README.md) |
| 225.0-069.0 | 取同一站的原生年末三文件，再逐年承接各自的状态。对照不同前史时逐条标明供体、分母和年度原门。 | 1999 年第 330 日换水、第 336 日换叶面积可使当年四项回门。2001 年六个关键日占双干预轨迹相对原生年均 NPP 差的 80.57%。原自然轨迹同期年差 +0.00656977 gC/m²/日。原 1999 年末文件起步的 JAX 连续到 2010 年，后九年论文 36/36，严格 251/252，2006 AGB 的严格差用单精度原档复算。整站继续追 1999 年最早影响后续输出的状态分离。 [1999 干预及后续结果](../../outputs/reviews/main-physics-20261203/085-225-frontiers-and-roll001-resume/225/continuation-verified.json) · [2001 六日分母及自然年值](../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/225/annual-anchors-and-budget.json) · [末态来源与长期续跑](../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/225/README.md) 年初三步可用实存浮点位型重放构带，7 个系数中的 6 个由单次舍入精确复现。要从这些局部差异归因年度，仍需验证同钟输入、最早的传播和后续年度余差。 [三步构带及观测影响](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003/225-coefficients/README.md) · [1999–2001 年实际续跑](../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003/225/README.md) 第 261 日单步恢复液水使 1999 年 NPP 回门，自由续跑后的 2001 年 NPP 又超限。用同一前驱的零改值臂和跨年结果界定受控归因范围。 [1999 年及 2000–2001 年对照](../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004/225/README.md) |

复用短窗时，先把对照和处理两条路线各自的前驱与读口配对。085 已逐步复核 144 个半小时的土柱和供水承接。225 的旧短窗与当前两臂有 126–129 个年末状态叶不同，即使同一根层权重和公开供水都等于 1，也应从本臂的年末状态提取新窗口。 [085 水量写读](../../outputs/reviews/main-physics-20261204/085-225-predecessors-roll005/085/README.md) · [225 前驱核对](../../outputs/reviews/main-physics-20261204/085-225-predecessors-roll005/225/README.md)

后续按有证据的机制合并安排工作。同类站直接使用已验证的写读位置、组件对照及受控试验，保留本站自然写读、受影响指标和年度余差。只在出现新的首差过程、已知机制解释不了年度差额、或相同输入得出不同逻辑结果时，展开新的源码调查。每项复核把输入与源钟、正常和受控回执、原门限、贡献及余差放在同一份站点索引中，指向已有年表、断点和短窗档案。

整理下批产物时，优先保留已有的年末断点、年度比较和可取得的 PFT14 逐日 GPP、NPP、维持呼吸、生长呼吸。按站合并日表能直接选出值得补采的半小时窗口。50 年四列双精度日值的数组约为 0.58 MB/站，另计日期和元数据。参考侧只有年史时，日表用于选窗，待取得原生日值后再计算逐日偏差。
