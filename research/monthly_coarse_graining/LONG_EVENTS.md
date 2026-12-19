# 48 年参数导数差异的日事件定位

固定 `021.0-111.0` 训练站、完成的 `cohort/joint` 最终 checkpoint、原四参数、1962 年末重启及 1963–2010 年源天气。只读已完成 `long_gradients/joint-021` 梯度归档和该训练站的物理/预测基准，冻结验证、测试及其留出臂不打开。原模型、物理脚本和上述归档不修改，新增 `long_events.py` 独立记录。Teacher 树 `6219279e75803ed1d36847771e56e18689a55001`，研究起点 `99c0f611e82c1e360d8161308c9745589d283bc9`。

## 已有归档的第一分歧位置

用 `long_gradient` 原 sigma 和 `shared_gradient.fd_agreement` 的尺度容差重新读取 `derivatives.npz`（SHA-256 `cb6c201a3e4d419b3e16e6963acc4d09984dee7b0338142f157ca714a5aae306`）。原四向 JVP 与非零固定余向量的 VJP 收缩最大绝对差 `5.3291e-15`。每个方向、每个步长的中心差分与 AD 不符数如下，观测布局为每年 12 月 GPP、12 月 Ra、年末 AGB、年末 BGB。

| h（乘数坐标） | 方向 | 不符项/1248 | 第一分歧观测 |
| --- | --- | --- | --- |
| 1e-4 | VCMAX | 1201 | 1964-11 GPP |
| 1e-4 | 呼吸斜率 | 294 | 1999-10 GPP |
| 1e-4 | ALLOC_MIN | 0 | — |
| 1e-4 | residence | 598 | 1988-01 GPP |
| 1e-6 | VCMAX | 294 | 1999-10 GPP |
| 1e-6 | 呼吸斜率 | 0 | — |
| 1e-6 | ALLOC_MIN | 0 | — |
| 1e-6 | residence | 294 | 1999-10 GPP |

三个从 1999 年 10 月开始的方向不符数相同，均包含当年最后三个月的 GPP/Ra、两项年末库存与 2000–2010 各 26 项。小步长 VCMAX 当月标准化 AD 为 8.24135、FD 12.07788，residence 分别为 −0.32861、−4.16502，增量近等量反号。原 `long_gradient` 探针在这些三个方向的正负两侧均报告已观测门固定。这一结构提示潜在共同离散跃迁，需要额外原位门证据。

## 源过程与新增只读探针

`carbon_pilot.py::day` 69–100 在日 GPP、12 器官维护呼吸和资源限制决定分配后，计算叶龄、叶龄组份额及死亡后库存，再在 `ages > 365.0` 时给予有年龄依赖的叶、细根和果实周转风险。该门在 `ages=365` 是严格不等号，通过时的右极限风险系数为 `(365/730)^4/730 = 1/11680`。其 Fortran 来源是 `fortran_source/ORCHIDEE/src_stomate/stomate_turnover.f90::turn` 577–627，树的 `leaf_age_crit=leafagecrit`，606 行 `leaf_age > leaf_age_crit/2` 才启动周转，608–610 行给出四次方风险，614–627 行分别扣叶、根和果实。真实 deck 中 `LEAFAGECRIT__00014=730` 日。这个真实非连续源门并未在 `long_gradient` 原观测掩码中记录。

新增探针一律调用原 `daily_reduced.advance(..., trace=True)` 更新完整状态。另沿原 `compact_carbon.fold/maintenance_parts` 及 `carbon_pilot.day` 的同一运算次序读取周转前各龄组年龄、份额、风险、库存、分配阈值和迁移门。检查重建日 GPP、周转和下一日年龄组/份额与实际返回相符。探针主输出本身与原 `base.npz` 的完整日字段对齐，逐干预观察向量与原 FD 归档对齐。求导另调用原 `long_gradient.trajectory`，仅输出每日六量 JVP，合并成月/年观测后与原 JVP 对齐。没有改变物理阈值、输入数据、容差、网络权重或源更新。

每个有分歧的方向以原步长正负扰动重跑并记录门变化的首日和相应龄组。用同一名义 sigma 及原 `1e-6 + 1e-4 max(|AD|,|FD|)` 计算每天 GPP、Ra、AGB、BGB 的导数差。对首个叶龄周转门变化日，从各实际轨迹取当日入口碳状态和原物理量，调用未修改的 `carbon_pilot.day` 单日复算。再把原基准的该龄组年龄调至门位置，在实际扰动的年龄变化包络内仅改变这一年龄，观察两侧周转跳跃，并减半及四分之一步长。这个诊断干预只作用于新脚本中的单日重算，原模型状态不被回灌。

## 已定位的共同跃迁

**1999-10-22（源日历第 13435 日）第二叶龄组的周转严格门被越过。** 当日基准预周转叶龄为 364.9999848935298 日，距阈值仅 1.51065e-5 日，叶龄组份额约 0.20397435。三个原步长方向分别在下列一侧启动周转门，另外一侧与基准关闭。新增影子探针所列其余分配、库存和迁移门均未变化，原已观测门亦固定。

| 干预（乘数） | 周转门开启侧 | 开启侧实际叶龄/日 | 开启侧风险（含份额） | 当日总周转开启侧 / 关闭侧 (gC m⁻²) |
| --- | --- | --- | --- | --- |
| VCMAX 1e-6 | − | 365.00000150192 | 1.746355654e-5 | 0.54560478 / 0.54001788 |
| residence 1e-6 | + | 365.00000070614 | 1.746355723e-5 | 0.54560510 / 0.54001756 |
| 呼吸斜率 1e-4 | − | 365.00003422666 | 1.746356238e-5 | 0.54560544 / 0.54001723 |

当日基准总周转为 0.5400176216 gC m⁻²。使用实际三臂入口碳向量、各自日 GPP/器官呼吸需求/分配资源和参数调用原 `carbon_pilot.day`，三对的状态最大绝对复算差不超过 2.28e-13，器官周转最大差不超过 1.12e-16。对 VCMAX 这对，固定基准的其他 20 个碳状态分量及所有驱动，只改变第二龄组入口叶龄，以 365 日为中心，得到：

| 对称年龄半步长/日 | 两侧总周转跳跃 (gC m⁻²) |
| --- | --- |
| 3.1714833e-5 | 0.005587420363 |
| 1.5857416e-5 | 0.005587419392 |
| 7.9287082e-6 | 0.005587418906 |

减小年龄步长并没有缩小跳跃。原公式在这一个真实门附近具有有限阶跃，中心差分跨门时含该幅度除以两倍参数半步长，因此不能收敛到基准仅沿当前门分支的局部 AD。原三方向月/年差分从 1999 年 10 月起的 294 项不符，具有相同物理触发及其后续状态传播。逐日 AGB/BGB 的第一次超过原差分容差均在 1999-10-22，和门改变日精确一致。VCMAX 的逐日 GPP/Ra 另有更早的单日小斜率误差（1963-02-24，标准化 GPP 9.29590346/9.29485812），该月及随后直到 1999-09 的原月度聚合仍满足容差。这里只归因上述经过单日复算的周转阶跃，不将该早期小日误差归因于叶龄门。

更大步长的 VCMAX、residence 均还有其他较早的分歧。VCMAX 1e-4 的首月/库存日 1964-11/1964-11-22 早于本追踪首个周转门变化日 1988-01-17；residence 1e-4 的首月/库存日 1988-01/1988-01-01 早于周转门变化 1994-05-26。后续可见实际龄组风险变化，且大步长 VCMAX 还跨过若干分配和库存阈值。两个较早误差没有由此次新增影子门定位，保留其原不符数与原门记录。

## 第一轮复现与成本

第一轮 11 条新带读出轨迹（基准 + 五对），原 27 个日基准字段完全相同（max abs=0），11 条观察向量对原 FD 归档最大绝对差 `2.274e-13`，三方向新逐日 JVP 聚合对原 1248 维 JVP 最大绝对差 0。总 79.47 核秒、109.75 墙钟秒，峰值 1213.69 MiB（CPU0 单逻辑核，float64，BLAS/MKL/OMP/PJRT 各 1）。正式运行前可用虚拟内存 12928392 KiB，每次重新计算前核对大于 8 GiB。2 个轻量单测通过（7.05 秒、峰 512.51 MiB），Ruff check/format 通过。

首轮结果 `outputs/research/monthly_coarse_graining/shared_20261219/long_events/joint-021/run.json` SHA-256 `d8924cada941e45584b3549504b8db7c7758c387f5bfea1e2c15765bea80d040`，完成回执与实际字节相符。读出脚本 SHA-256 `2f54ac73c01515514075d43ab1b9d4ffbc9ed05d72659b86ccce1956d54b2911`。逐臂入口、出口、纯物理驱动、年龄组、门状态、周转及原日观测数组均归档并逐臂提供摘要。实际复现命令：

```powershell
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$x="$base/shared_20261219"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_events --root E:/ORCHIDEE-MAN-JAX --panel "$base/compact_20261219/panel" --physical "$x/long_panel" --fit "$x/cohort/joint" --training "$x/train/joint" --gradient "$x/long_gradients/joint-021" --output "$x/long_events/joint-021" --cache "$x/long_events/.cache" --cpu 0
```

## 对全部四轴统一缩小步长

在新的独立 `long_events_steps.py` 中对原四轴统一使用 1e-7 与 1e-8，每轴每步两侧重跑，同样固定原状态、天气、ARJV 和权重。新的基准 27 个日字段及全部影子字段与首轮逐元素相同。全部 16 条影子轨迹完成并保存真实日输出与所有分支。随后附加原 `long_gradient` 门探针时可用虚拟内存低于 8 GiB，按已有预算停止命令；保留 `joint-021-finer` 的逐臂产物和阶段记录。`long_events_readback.py` 只读复核 16 条 SHA-256，并调用原 `daily_inverse.observe` 和原 `shared_gradient.fd_agreement` 对日输出计算月/年观察及 FD。新结果在 `joint-021-finer-readback`。

| 统一乘数 h | 方向 | 不符项/1248 | 最大原尺度误差 | σ 归一化相对 L2 |
| --- | --- | --- | --- | --- |
| 1e-7 | VCMAX | 0 | 0.08779 | 1.7755e-8 |
| | 呼吸斜率 | 0 | 0.34503 | 1.1471e-6 |
| | ALLOC_MIN | 0 | 0.44465 | 1.2446e-7 |
| | residence | 0 | 0.33642 | 6.4059e-8 |
| 1e-8 | VCMAX | 0 | 0.44118 | 1.4992e-7 |
| | 呼吸斜率 | 81 | 2.77154 | 1.1434e-5 |
| | ALLOC_MIN | 109 | 4.59168 | 1.0375e-6 |
| | residence | 3 | 1.22913 | 4.7764e-7 |

两种新步长的全部 16 臂的已记录影子门均零变化，原 1999-10-22 第二龄组门在每侧都严格关闭。例如 VCMAX−1e-7 为 364.999986554367，residence+1e-7 为 364.999986474793；1e-8 时分别为 364.999985059613、364.999985051657。该统一 1e-7 步长下旧 1248×4 JVP 所有项均通过原门限，无缺失；原 1e-4 和 1e-6 的不符数继续留在首轮表中。1e-8 方向扰动信号范数进一步约缩小十倍，四轴相对 L2 却分别增加约 8.4、10.0、8.3、7.5 倍，和差商的双精度数值消减表现一致。尤其呼吸和分配的低幅值方向在极小 h 时受数值误差影响较大。该结果没有为各轴分别选择不同 h，亦没有修改 AD/FD 容差或替换原 1e-4/1e-6 的科学记录。

更细步影子追踪资源停止前报告为 61.73 核秒、峰值 968.83 MiB。离线读回为 0.70 核秒、峰值 276.68 MiB。离线报告 SHA-256 `3a02c7f7448e96342b794adfcc50c15627a5fb2f6c1e59e616daa3857bdea409`；16 条影子读出和旧结果均保持原文件。以下命令复现读出及读回（输出须使用新的目录）：

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_events_steps --root E:/ORCHIDEE-MAN-JAX --panel "$base/compact_20261219/panel" --physical "$x/long_panel" --fit "$x/cohort/joint" --training "$x/train/joint" --gradient "$x/long_gradients/joint-021" --events "$x/long_events/joint-021" --output "$x/long_events/joint-021-finer" --cache "$x/long_events/.cache" --cpu 0
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_events_readback --gradient "$x/long_gradients/joint-021" --events "$x/long_events/joint-021" --finer "$x/long_events/joint-021-finer" --output "$x/long_events/joint-021-finer-readback"
```

## 附加原门探针及舍入诊断

虚拟内存重新满足门控后，用新的 `long_events_probe.py` 独立补齐原门探针。基准的原供水/光合/根支持/分配/零 GPP 等掩码和读出与旧 `branch-base.npz` 逐元素完全相同。16/16 新臂的原 `long_gradient.gate_events` 全部报告 `observed_fixed=True`，补充影子门也全部固定。由原探针独立重跑所得 1248 维观测与更细步影子轨迹读回最大绝对差 `2.7001e-13`。

月聚合是线性算子，比较先逐日做 `(y+−y−)/(2h)` 再聚合，与既有评估先聚合正负轨迹再差分。这是对相同 16 个已经存档的数值轨迹的一种算术顺序诊断，既有指标保留原先聚合后差分顺序与完全相同容差。

| 步长 | 顺序 | 四轴不符项数（VC, 呼吸, 分配, residence） | 各轴最大尺度误差 |
| --- | --- | --- | --- |
| 1e-7 | 先聚合 | 0, 0, 0, 0 | .0878, .3450, .4447, .3364 |
| 1e-7 | 先差分 | 0, 0, 0, 0 | .0890, .3528, .4597, .2928 |
| 1e-8 | 先聚合 | 0, 81, 109, 3 | .4412, 2.7715, 4.5917, 1.2291 |
| 1e-8 | 先差分 | 0, 83, 109, 2 | .4179, 2.7376, 4.5376, 1.0105 |

两种运算顺序之间的最大 σ 归一化绝对差，1e-7 为 8.17e-8–1.01e-7，1e-8 为 7.80e-7–1.17e-6，约放大十倍。先差分得到的 1e-8 结果仍有大致相同数量的容差失配，故差商中的双精度数值消减并非只来自月聚合的舍入，长轨迹数值误差亦可能参与。这组实际诊断支持：对本被冻结点，统一 1e-7 在所观测门固定时完整验证四参数模型局部 AD；统一 1e-8 虽然同样固定门，但更易受舍入影响。在更大的方向扰动下，真实 Fortran 叶龄严格门已实证改变有限响应。此结论限于该模型权重、训练站、初态和 48 年天气，未将模型自身导数等同于 Teacher 长期导数。

补充原门运行 43.13 核秒、71.74 墙钟秒，峰 952.07 MiB；四段工作合计 185.03 核秒，峰 1213.69 MiB，低于预算。`joint-021-finer-original-probe/run.json` SHA-256 `ff8ce24613815ba57495e4210abf45dc88c9fd8d7c3a8ae40a35f499632c7130`，完成标记验证通过。第一轮、影子小步、只读校验及补原门分别存于四个目录，初次小步影子目录保留资源停止时的阶段记录；未覆盖任何原始梯度结果。补原门复现命令：

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_events_probe --root E:/ORCHIDEE-MAN-JAX --panel "$base/compact_20261219/panel" --physical "$x/long_panel" --fit "$x/cohort/joint" --training "$x/train/joint" --gradient "$x/long_gradients/joint-021" --events "$x/long_events/joint-021" --finer "$x/long_events/joint-021-finer" --readback "$x/long_events/joint-021-finer-readback" --output "$x/long_events/joint-021-finer-original-probe" --cache "$x/long_events/.cache" --cpu 0
```
