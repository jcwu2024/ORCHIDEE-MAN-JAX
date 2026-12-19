# 裸土蒸发误差怎样传到日碳收支

[工作计划](WORK_PLAN.md) · [上轮训练](DECODER_TRIALS.md) · [数值与运行摘要](COUPLED_EVIDENCE.json)

## 研发决定

**保留原入渗、主扩散和裸土蒸发虚拟求解，暂不扩大这个局部网络的训练。** 两个站都让原物理驱动从年末重启连续运行。只替换上一轮学到的裸土蒸发能力，109 站第 1–2 天即出现根系可取水层分歧，随后错过或新增整天的光合，最终影响维持呼吸和净生产。359 站首周光合及参数响应接近原式，不能代替干旱检验。

下一步先把原过程接成可批量运行的连续日窗口，剥离研究记录、逐日 Python 调度和无活动土块的冗余开销。用相同站点、初态与驱动逐步核对原轨迹，单独测前向及参数求导。用这个成本基准决定接下来压缩哪些过程。保留神经网络研发方向与两版日内解码对照，不因一个局部替代失败就改变整体研究目标。

## 只动一处的耦合试验

[接口](coupled_bare.py)直接接在交付版水文计算中。净降水、裸土蒸发、蒸腾需求、气孔、地表温湿度、土壤温度、光合、叶量和日碳都由自己的状态和原过程重新计算。没有逐步注入来自参考轨迹的水热量或日初状态。仅在离线核验时读取原记录。仍依赖完整 ORCHIDEE-MAN 驱动、原始年末重启和论文配置，尚无独立快速运行器。

- 沿用两站联合拟合、主求解后读取土壤水分与修正潜在蒸发的三套权重 `paired_post_pen_{17,41,83}`。不再训练或挑选。这里测试的是上轮局部全连接网络，和此前的日内时序网络分别评价。两个站均已参与训练，只有开发窗口的反馈试验。
- 每半小时由主求解后的 11 个节点含水率、潜在蒸发、修正潜在蒸发和裸土比例求虚拟蒸发量。沿用原式的裸地比例加权、凋落层阈值、限幅和低水分保护。对单活动土块，适配器将虚拟总储水设为真实柱水量减预测量，虚拟底部通量置零，两项仅供原诊断相减，不作物理观测，也不写入预报储水。实际排水仍由原方程计算。
- 本步算出的限速在下一步才参与地表交换，还可能受剩余蒸发面积和凝露条件影响。因此以步初读到的限速为准，逐步核对跨日传递。限速开关按正值与零区分，光合供水与有光均按原阈值 10⁻⁸，根系判据为日末任一节点能否参与取水有别于原模型。
- 两站原式重跑与冻结记录逐日状态摘要、碳输出、时钟及 116 个逐步字段逐值相同。改动组核对相同重启、配置、气象和初始输入，重算每步的网络输出，核验真实预算。359 站另在无逐步观察器条件下运行，基准参数时原式和种子 17 各自的日表与带记录版本完全相同。

## 干旱站的误差怎样累积

109 站 2002 年前 101 天，共 4,848 个半小时。水通量用 mm，累计碳通量用 g C m⁻²，生物量为末日 Mg 干物质 ha⁻¹。每行的各项指标取自该行对应的一次运行。

| 计算 | 裸土蒸发 | 蒸腾 | GPP | 维持呼吸 | NPP | AGB | BGB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原式 | 22.799 | 11.276 | 7.655 | 9.779 | -3.521 | 12.667 | 6.538 |
| 17 | 22.154 | 13.465 | 9.831 | 16.341 | -8.517 | 12.626 | 6.488 |
| 41 | 24.168 | 13.268 | 9.854 | 15.578 | -7.807 | 12.631 | 6.496 |
| 83 | 17.290 | 17.309 | 11.417 | 20.528 | -11.145 | 12.601 | 6.463 |

| 种子 | 实际读到的限速错步 | 错步占参考潜在蒸发 | 有光时供水错步 / 2,395 | 取水层错位天数 | 低水保护步数 | 潜热 / 感热 RMSE，W m⁻² |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 1805 | 22.0% | 240 | 101 | 2551 | 7.98 / 5.89 |
| 41 | 1429 | 22.2% | 225 | 101 | 1345 | 10.37 / 7.67 |
| 83 | 1886 | 31.4% | 585 | 100 | 1996 | 10.36 / 8.14 |

在原式和网络都给出正限速的时段，仍发生了全部逐步裸土蒸发绝对误差的 74.2%、74.1%、49.7%。只让网络判断开关无法处理这部分偏差。错步对应的是同一时刻的参考潜在蒸发，不能直接换算成实际损失水量。

**首先出现的是取水层分歧。** 三次首次分歧都发生在第 2 个土壤节点。原模型仍有正根权，替代后变为零。种子 17 在第 1 天第 31 步已多蒸发 0.1234 mm、少蒸腾 0.0233 mm，整柱储水少 0.1002 mm。种子 41 与 83 的首次分歧发生在第 1 天第 35 步和第 2 天第 44 步，储水分别只少 0.0499 和 0.0205 mm。种子 17 前七天裸土蒸发多 0.881 mm、蒸腾少 0.862 mm，消长后总量看似接近。同期 GPP 从 3.408 降到 2.898，101 天总差却反向。总储水和最终总量都会掩盖过程问题。

**后面才出现整柱低水分保护。** 三组首次供水开关差异分别在第 5、5、6 天，整柱低水分保护首见于第 7、8、7 天。原式从未触发。对应网络训练时也没有这些样本。原门槛在积分结束后拒绝三组结果。保留首次日表，用同一权重、同一计算复跑，新增诊断模式只在验证后保存出界记录。每个保护步的分层吸水、步末供水和输出裸土限速均为零，三份日表都与首次拒绝的记录逐字节相同。这是失效归因样本，不计为通过。只在触发保护后回退已经晚于首次分歧。

**GPP 很小的日子也需要单列。** 原式有 64 天 GPP 严格为零。种子 17 有 30 天从零变正，仅增加 0.00226 的 GPP，这些天记账的维持呼吸合计增加 7.820，NPP 减少 7.818。另有 4 天从正变零，NPP 增加 1.053，其余 67 天增加 1.769，合起来少 4.996。这是逐日差额分组，保留了累计状态差异。原日碳方程在可分配量为正和非正时采用不同的扣款方式，负库回补又会抵减记账呼吸。该差额不能解释为植被真实呼吸需求突增。此前的[零光合受控干预](MEMORY.md)可作为机制参照。

## 湿润站与参数变化

359 站 1963 年首周的 182 个有光步都可以取水。三组网络没有发生取水层和供水开关错位。累计裸土蒸发偏差在 −0.0764 至 +0.0601 mm，总蒸散偏差在 −0.0403 至 +0.0287 mm，潜热 RMSE 为 0.65–0.73 W m⁻²。七天 GPP 累计误差绝对值小于 4×10⁻⁸ g C m⁻²。供水充足时，GPP 对裸土蒸发偏差不敏感。

[参数试验](coupled_response.py)不挂逐步观察器，固定同一 1962 年末状态、ARJV 和其余配置。单独把 VCMAX25 从 63.292943 改为基准的 90% 和 110%。种子 17 按上轮计时约定固定，三次均用相同权重。原模型三份日表和状态摘要均逐日对回已有记录。表中减去各自基准，GPP 与 NPP 为七天累计，AGB 与 BGB 为第七天末存量，单位同上。

| 输出 | 原式 −10% | 网络 −10% | 原式 +10% | 网络 +10% |
|---|---:|---:|---:|---:|
| GPP | −1.27013647 | −1.27013646 | 1.16382167 | 1.16382166 |
| NPP | −0.91365392 | −0.91364275 | 0.83715584 | 0.83714486 |
| AGB | −0.00833336 | −0.00833334 | 0.00763665 | 0.00763665 |
| BGB | −0.00947018 | −0.00946999 | 0.00867625 | 0.00867603 |

这只是湿润站短期的有限扰动。没有验证旱期、其他参数、自动微分梯度或参数回代。

## 运行效率和核算

**完整驱动热运行前向约 1.14 倍。** 初次分开计时的两组墙钟中位数为 8.180 和 2.502 秒，机器负载和编译缓存条件不同，弃作加速证据。随后[同核交替复测](coupled_timing.py)。两个独立进程都绑定逻辑核 2，各自先计算第一天，预热第 2–7 天。每次从相应第一天末状态连续运行六天，12 对试验轮换先后次序，包含正常逐日调用和最终同步，状态摘要校验在计时外。原式和网络每次均核对各自的首末状态。未在半小时循环内记录数据。单位为每六天的秒数，方括号内为 10% 和 90% 分位。倍率取逐对耗时之比的中位数。

| 计量 | 原式 | 网络 | 配对倍率 |
|---|---:|---:|---:|
| 墙钟 | 1.993 [1.963, 2.087] | 1.772 [1.738, 1.807] | 1.139 [1.098, 1.182] |
| CPU | 1.828 [1.784, 1.875] | 1.609 [1.594, 1.625] | 1.126 [1.098, 1.184] |

限于本机单站逐日入口。这里使用的网络、工作范围和上轮单土柱计时不同。没有测跨站批量吞吐、反向传播或整次反演成本。运行时 XLA 对部分首次编译报告代数化简达到 50 轮，运行完成且零改动对照匹配。

[核算程序](coupled_trial.py)与[对照指标](coupled_metrics.py)使用实际带符号的裸土、湿冠层蒸发与蒸腾，含凝露。八次带记录轨迹上，半小时冠层与土壤储量变化加蒸散、排水、径流减雨量的最大绝差小于 1.40×10⁻¹¹ mm。潜热乘 1,800 秒除以 2.5008×10⁶ J kg⁻¹ 与蒸散的最大绝差小于 1.12×10⁻¹⁶ mm。逐日 GPP、记账呼吸与 NPP 的差额，以及活体库存变化扣除 NPP、外源补入并加回周转与死亡的绝差均小于 4.62×10⁻¹³ g C m⁻²。**收支可以闭合，水分分配和碳通量却有明显偏差。** 没有据此推断整层土壤热收支或生态系统全部碳库闭合。

## 来源和复算

- 主工作树 `fortran_source/ORCHIDEE/src_sechiba/` 中，`sechiba.f90` sechiba_main 997–1075、1184–1216 定义时序。`hydrol.f90` hydrol_soil 6571–6727、6858–7177、7347–7356，hydrol_soil_smooth_under_mcr 7623–7770 及 hydrol_split_soil 8690–8773 定义根权、低水分保护、虚拟积分与耗水分摊。`diffuco.f90` diffuco_bare 1672–1684、diffuco_comb 3121–3182、3235–3266 和 diffuco_trans_co2 2357–2367、2834–2843、2896–2897 定义限幅、凝露和光合。`enerbil.f90` enerbil_surftemp 1055–1067、1124–1240，enerbil_flux 1505–1545、enerbil_evapveg 1766–1832 定义实际能量和水通量。日碳见 `src_stomate/stomate_npp.f90` npp_calc 294–387、447–531 和[逐过程证据](PROCESS_MAP.md)。
- JAX 见 `sechiba/hydrol.py` 7615–7627、8534–8566、11351–11394、12516–12852、13248–13337，`sechiba/diffuco.py` 4791–4822，`sechiba/enerbil.py` 1232–1425、3215–3415，`stomate/integration.py` 1706–1717，`stomate/carbon_kernels.py` 3966–4069，`driver/orchestration.py` 6894–6969、12386–12832、13228–13440。仅验证 PFT14、土块 4 面积为 1、矿质土、无实际冻结或积雪的两段历史。
- Windows ORCJAX，Python 3.11.15、JAX 0.10.1、NumPy 2.4.6，CPU 双精度。物理树 `6219279e75803ed1d36847771e56e18689a55001` 同 `055207b5`。初始研究树 `4c0a6f3f`，初试与湿润站代码保存在 `ed1706b3`，后续只扩展失败记录与核对，运行清单记录对应文件摘要。109 从 C108 的 2001 年末 k718320、359 从 1962 年末 k35040 重启。[阶段记录](STAGE_REPLAY.md)和[训练清单](DECODER_EVIDENCE.json)提供气象、重启、源时钟、参数与权重来源。
- 原始结果位于主工作树的 `outputs/research/monthly_coarse_graining/coupled_bare_20261218/`。11 组完成记录共 43 个文件、28,809,634 字节、2,980.11 CPU 秒，含编译、逐步记录和计时，单进程峰值约 8,784 MiB。三次首次拒绝的试验另计，运行至第 101 天合计耗费至少 1,468.22 CPU 秒，日表和配置共 6 个文件。加上 `scores.json` 合计 50 个文件、29,441,658 字节。复算可直接用诊断模式保存出界试验。
- 每组单独开 Python 进程，防止 JAX 复用另一组的编译闭包。下面在研究树执行，需要主树的归档数据和训练权重，使用新目录。下列命令重做科学比较，机器负载和缓存会改变时间。16 个测试文件共 68 项通过，含真实气象逐值核验、局部网络导数、低水分拒绝与诊断、跨午夜时序和收支恒等式。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$base = "$root/outputs/research/monthly_coarse_graining"
$out = "$base/coupled-$(Get-Date -Format yyyyMMdd-HHmmss)"
$cache = Join-Path $env:TEMP "orchidee-coupled-$([guid]::NewGuid())"
$m = 'research.monthly_coarse_graining'
foreach ($site in '109','359') {
    $cpu = if ($site -eq '109') {4} else {6}
    conda run -n ORCJAX --no-capture-output python -B -m "$m.stage_capture" --thermal --root $root --cache "$cache/c$cpu" --site $site --output "$out/$site-control" --cpu $cpu
    $cores = if ($site -eq '109') {8,12,14} else {10,4,6}
    $i = 0
    foreach ($seed in 17,41,83) {
        $cpu = $cores[$i++]
        $key = "paired_post_pen_$seed"
        $suffix = if ($site -eq '109') {'-diagnostic'} else {''}
        $extra = @()
        if ($site -eq '109') { $extra += '--diagnose-low-water' }
        conda run -n ORCJAX --no-capture-output python -B -m "$m.coupled_bare" --root $root --cache "$cache/c$cpu" --site $site --variant $key --output "$out/$site-$key$suffix" --cpu $cpu @extra
    }
}
conda run -n ORCJAX --no-capture-output python -B -m "$m.coupled_response" --root $root --cache "$cache/c4" --output "$out/response-control" --cpu 2
conda run -n ORCJAX --no-capture-output python -B -m "$m.coupled_response" --root $root --cache "$cache/c4" --output "$out/response-learned" --cpu 2 --learned
conda run -n ORCJAX --no-capture-output python -B -m "$m.coupled_timing" --root $root --cache "$cache/c4" --trials $out --output "$out/alternating" --cpu 2
conda run -n ORCJAX --no-capture-output python -B -m "$m.coupled_trial" --trials $out --output "$out/scores.json" --summary "$out/summary.json"
$env:ORCHIDEE_DECODER_WEATHER_DATA_ROOT = $root
conda run -n ORCJAX python -B -m pytest -q tests/test_monthly_coupled_bare.py tests/test_monthly_coupled_metrics.py tests/test_monthly_decoder_metrics.py tests/test_monthly_decoder_weather.py tests/test_monthly_water_decoder.py tests/test_monthly_stage_replay.py tests/test_monthly_ledger_events.py tests/test_monthly_water_ledger.py tests/test_monthly_delivery_feedback.py tests/test_monthly_flux_replay.py tests/test_monthly_feedback_linear.py tests/test_monthly_feedback_cost.py tests/test_monthly_interface_resolution.py tests/test_monthly_daily_decode.py tests/test_monthly_root_transfer.py tests/test_monthly_driver_prefix.py
```
