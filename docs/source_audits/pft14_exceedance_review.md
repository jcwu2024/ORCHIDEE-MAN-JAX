# PFT14 站点超限复查

同一处根层分支，在 185 站影响了 163 个论文年值，在 305 站影响了 34 个。复查的单位是站点从第一次分离起的状态演变。其后的年份可以沿同一个断点连续核对。本文中的四站实例使用生产版 `6a006d79`（C108）。正式协议 2 记录无干预轨迹，浮点归因另记适用站、指标和年份。[预设门限](paper_scientific_acceptance_policy.md) · [逐站验收账](main_review_progress.md)

## 新批次从哪里开始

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

1. **先读已有年度结果。** 在同一生产版、站点、参考年史和执行模式下，分别找出第一个内部诊断超限年、第一个论文指标超限年、最大差和受影响的后续年份。四项指标全部逐年过门时仍要看各自的 50 年归一化偏差和均方根误差。缺年、停机、错站或时钟错配先处理运行回执。只有严格诊断超限时保留记录，可先用原年史的存储精度和聚合顺序核对。[正式验收程序](../../scripts/dev/run_paper_landpoint_acceptance.py) · [185/1994 生物量单精度复算](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/1994-agb-diagnostic.json)
2. **用现存前驱确定从哪一年查。** 取首差年以前最近的可核实断点，检查文件内的实际源步、站点、气象时轴及 CO₂。若有同钟原三件，通过同一个 JAX 文件入口分别续接自产和原生状态。两条路线均超限时可集中看该年内，两者给出不同判定时优先查年初状态及其来源。年史通常每年只有一个样本，逐日贡献需要逐日记录。先用日 GPP 和两类呼吸的**有符号差**找贡献最大的窗口，同时检查相消。[同前驱的 305/2000](../../outputs/reviews/main-physics-20261202/four-site-resumed-305/after-native/README.md) · [085/2007 两种前驱](../../outputs/reviews/main-physics-20261202/four-site-resumed-review/085-self-file-2007-independent.md)
3. **按假设选最短有判别力的窗口。** 若疑似根层供水，核对活动土块、实际根层的液水与萎蔫阈值、根权写回及下一半小时光合过程实读的水分因子。若分歧先出现在日末碳收支，直接检查汇日 GPP、两项呼吸及实际扣库分支。先用已有两侧的同相位实参重放相应 Fortran 和 JAX 组件。缺关键原生写入或读取时，再补该年、该窗口。已验证的组件、观察字段和解析器都可复用。[全年首差索引与气象核对](../../outputs/reviews/main-physics-20261201/cross-site-first-divergence/README.md) · [原工具快照与恢复方法](pft14_case_tools/README.md)
4. **按误差是否改变后续状态选择复验。** 输出舍入能从原档组分直接复算时，用该记录解释相应指标。若分支改变了状态，先验带观测且不换值的对照能复现正常结果，再只在实际读口恢复有原生证据的分支输入。从现有断点自由续跑，比较原先超限的指标、受影响的后续年份和序列，并检查有无新超限。只对已解释的指标和年份结案，剩余差异从首个有意义的窗口继续。同输入仍出现可复现的源逻辑或状态传递错误，按原过程修复并在受影响的正常入口复验。正式协议回执始终指向无干预运行。[原版与受控的 185 逐年对照](../../outputs/reviews/main-physics-20261202/185-restored-1992-2010/diagnostic-50-year-comparison.csv) · [305 十年接续及完整序列](../../outputs/reviews/main-physics-20261202/three-site-root-independent/305-continuation-independent.md)

## 四站中可直接借用的证据

| 站点 | 最省力的切入点 | 已验证的范围 |
| --- | --- | --- |
| 185.0-097.0 | 1968 年第 1 天，上一半小时原生第 3 层根权为约 `4.13e-16`，JAX 为零。同输入根系和水分算法吻合。 | 只恢复一次根权并保持权重归一，1969 年四项恢复。自产状态接续到 2010 年，原 163 个超限年值全部回到门内。[同输入与单步恢复](../../outputs/reviews/main-physics-20261202/185-root-and-water-controls/README.md) |
| 305.0-073.0 | 2000 年两边共用原 1999 年末三件仍超限。第 32 日第 3 层在萎蔫线附近触发与 185 相同的根权分支。 | 一次恢复原生根权约 `3.44e-16`，当年 GPP、NPP 回到门内，此后十年原 32 个超限也全恢复。严格诊断的剩余差另列。[首年独审](../../outputs/reviews/main-physics-20261202/three-site-root-independent/305-root-2000-independent.md) · [后续十年](../../outputs/reviews/main-physics-20261202/305-2000-root-attribution/continuation/comparison.json) |
| 085.0-105.0 | 2003 年先见内部诊断差，2007 年 NPP 首超论文门。2007 年初双向交换活动土柱约 `2.23e-5` mm 的水，能改变当年判定。 | 以各自的完整 2007 年末状态走同一文件入口，JAX 自产状态复现 2008 年 NPP 低 9.61%，原生状态使 2008 和接续的 2009 年 8/8 个论文年值、56/56 个诊断通过。另从自产和原生的 2002 年末状态分别算 2003 年，土柱水差在第 86、125 日明显放大。第 86、125 日已有实际根抽水时序和原生光合脉冲。完整原生 2002 年末状态启动后，2004–2009 的 7 个旧超限全部恢复。仅换同年活动土柱总水和液水时这 7 项仍超限。[同入口前驱对照](../../outputs/reviews/main-physics-20261202/085-2008-self-file-control/README.md) · [两年续跑与时钟](../../outputs/reviews/main-physics-20261202/085-2008-native-predecessor/README.md) · [原生 GPP 恢复和同钟水量](../../outputs/reviews/main-physics-20261202/085-225-source-and-runner/085/README.md) · [两类前驱的长程对照](../../outputs/reviews/main-physics-20261203/085-225-native-causal-windows/README.md) |
| 225.0-069.0 | 1999 年第 273 日只改光合实读的水分因子，会使光合推迟一个半小时步并增强。改在水文写出处换入原生土柱状态，当天零光合和近零 NPP 均得到复现。 | 在写出处换值后自由运行，全年 GPP、NPP 仍超门。按两边实际读值拆分，其余日期的大额差也出现在供水充足的时步，在第 337 日，两边水分因子均为 1，只换实测叶面积即解释当步 GPP 差 99.84%。第 330 日只换一次土柱水与干标志后，第 337 日的 LAI 跨层，全年 GPP 回门，NPP 仍超过限额 0.000156 gC/m²/日。这类试验需同时核查其它关键日的反向贡献。[次步反馈](../../outputs/reviews/main-physics-20261202/three-site-root-independent/085-225-small-followup-independent.md) · [原生写出试验和自由续跑](../../outputs/reviews/main-physics-20261202/225-1999-residual-v2-science/README.md) · [供水因子分组](../../outputs/reviews/main-physics-20261202/085-225-native-followup/225-gpp-by-water-factor.json) · [叶面积和年度余差](../../outputs/reviews/main-physics-20261202/085-225-source-and-runner/225-annual-budget.json) · [第 330 日单次换水至年末](../../outputs/reviews/main-physics-20261203/085-225-native-causal-windows/225-d330-continuation/verified.json) |

后续按有证据的机制合并安排工作。同类站直接使用已验证的写读位置、组件对照及受控试验，保留本站自然写读、受影响指标和年度余差。只在出现新的首差过程、已知机制解释不了年度差额、或相同输入得出不同逻辑结果时，展开新的源码调查。每项复核把输入与源钟、正常和受控回执、原门限、贡献及余差放在同一份站点索引中，指向已有年表、断点和短窗档案。

整理下批产物时，优先保留已有的年末断点、年度比较和可取得的 PFT14 逐日 GPP、NPP、维持呼吸、生长呼吸。按站合并日表能直接选出值得补采的半小时窗口。50 年四列双精度日值的数组约为 0.58 MB/站，另计日期和元数据。参考侧只有年史时，日表用于选窗，待取得原生日值后再计算逐日偏差。
