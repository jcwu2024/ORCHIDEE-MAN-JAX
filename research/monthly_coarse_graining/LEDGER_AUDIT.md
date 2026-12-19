# 训练面板水账与蒸腾标签核验

现有训练数据足以构造**日尺度、带符号的近守恒监督**，并可从现有半小时标签构造该单土块暖域的实际根吸蒸腾目标；当前日模型还没有自主输出这些水账所需全部状态与通量。不能把本次数值残差称为严格为零，也不能把零供水简化为全柱水量达到残余值。结论限定在冻结的 29 个 admitted 训练站、五个训练臂及其 1963–1968 各 365 日；没有读取验证或测试站科学数值，也没有生成新教师或选择权重。

## 水账和来源

逐日从保存的 `moisture`、`store`、降水强迫、`wet`、`bare`、`transpir`、`ledger.runoff` 和 `ledger.drainage` 重建：

`Δ(冠层水 + Σ wᵢ mcᵢ) − Σ(雨 − wet − bare − transpir) + 径流 + 排水`。

其中 `wᵢ=(dzᵢ+dzᵢ₊₁)/2`，末项取零；此网格 11 节点，权重和 2000.000000922 mm。源积分依据 `hydrol.f90::hydrol_soil` 6300–6313；土壤入出账与数值修正见同一子程序 5922–5929、6018–6047。植冠截留与落地水见 `hydrol.f90::hydrol_canop` 4992–5117，水量整体组成见 `hydrol_waterbal` 9427–9432。此训练面板的模型范围为单活跃矿土块、无雪、无外加水位及零外加灌溉/回流，不能将这条简式直接外推到其他分支。

145 条轨迹共 317,550 个站臂日，日残差绝对最大 **4.0323e-9 mm**；六个每年第一日的最大值为 **1.6539e-9 mm**。`compact_prepare.reset` 只重置根及热诊断，不改变 `mc`、`store`，因而前一日末水和下一日首输入应衔接；审计使用初始存水与每一连续日末水，并检查供水跨日接缝。每日日残差均不超过 48 倍的已保存当日最大半小时土壤账和冠层账之和；半小时土账最大为 1.2706e-10 mm，冠层账最大为 3.56e-15 mm。这说明现有记录中的半小时残差界足以覆盖所见日误差，并不识别逐步误差的符号或证明每步严格等式。`ledger.soil` 和 `ledger.canopy` 存的是逐日最大绝对值；若要求与教师逐位严格重放水账，最小补采应保存每半小时或逐日**有符号**土壤、冠层账残差，并保存实际土壤裸蒸发 `ae`；当前能量 `bare` 经 `compact_water.split_evaporation` 的上一时步 `ae`、限制因子和裸地比例分支后才是实际扣量，这两个逐半小时状态并未保存在标签中。已有样本上的小残差不能证明所有新轨迹 `bare=ae`。

`transpir` 是 `enerbil_evapveg` 的实际能量分配通量，非 `transpot`（`enerbil.f90::enerbil_main` 539–545）；土壤真正扣除按入步 `us` 总和严格大于 `1e-8` 才分配（`hydrol.f90::hydrol_split_soil` 8737–8768；本实现 `flux_replay.uptake`）。标签中每半小时入步 `humrel`、日末 `us` 和初始 `us` 使门可重建；本次所有样本中供水门关闭时非零 `transpir` 共 **0 步**，因此门控前后目标相同，仍建议显式保留原门。实际标签是浮点模型产物，不等于新的地面观测，也不保证模型训练能恢复其通量。

## 边界和干预

- 本次半小时 `wet`、`bare`、`transpir` 分别有 969,988、964,269、344 个负值；不得无依据把它们硬截为非负。日末冠层水最低 -0.0746804 mm；保持源符号及时间顺序。
- 矿土 `MCR=0.057`、`MCS=0.41`，对应均匀柱水约 114.0000、820.0000 mm。日末节点最小 0.056908704，最大 0.405012133；17 站合计 82,984 个节点日低于 MCR 超过 1e-12，最大欠幅 9.13e-5；没有超过 MCS 1e-12 的节点日。`hydrol_soil_smooth_under_mcr` 7663–7746 会在低水校正后向全层再分配，源代码明确指出可能低于 MCR，故硬夹 MCR 会改变源水账。
- 日末供水 `Σus ≤ 1e-8` 有 12,414 个站臂日，其中 19 站的 4,870 个站臂日，其柱水比均匀 MCR 基准高出超过 1e-8 mm；最大高 239.586 mm。根分布和各层水分共同决定供水，`is_under_mcr` 还会清零全部 `us`（`hydrol_soil` 6565–6576、6700–6713），所以零供水不是全柱残余水的标记。
- 8,049 个零 GPP 站臂日均没有同时满足入步供水 `>1e-8` 与短波 `>1e-8` 的半小时；其中 7,520 日整日供水均未过门，其余 529 日可能在无光时供水。所有零 GPP 日的 `active` 步数均为零。此为样本观察，不能倒推单一因果：`diffuco.f90::diffuco_trans_co2` 2341–2381 同时有 LAI、植被覆盖、光、供水和生长温度条件。
- 各个 `vc90`、`vc110`、`slow_minus`、`slow_plus` 干预相对 base，在全部 29 站都出现非零 GPP 和日蒸腾差异。六年累计 GPP 差异范围依次为 [-2676.09, 4.20]、[58.91, 2253.39]、[-185.75, 3202.62]、[-2403.66, 178.77] gC；累计蒸腾差异依次为 [-1356.03, 48.55]、[-59.22, 1044.03]、[-169.37, 828.79]、[-1205.92, 118.60] mm。方向并非处处同号，不能以固定符号约束替代真实干预轨迹。

## 用于日模型的最低接口

当前 `daily_reduced.State` 只携带植物、网络记忆、`humrel`、`qsurf`、淹水和时钟；`Record` 不输出实际蒸腾、冠层水、土壤水或径流排水。因此可先从既有目标训练带符号蒸腾头，再增设可自主推进并跨年保留的冠层及土壤水状态，以及日尺度雨、湿蒸发、实际裸蒸发、径流和排水通量接口。降水由输入给定；已有 `wet`、`bare`、`transpir`、日末 `store`/`moisture`、日径流/排水可作监督，且不能把未来教师状态喂给自由预测。用当前字段做软水账约束时，应容许上述真实数值残差；若要严格复现源账或扩到未验证分支，则按上一节补采实际 `ae` 和有符号账残差，并重新独立验证。

## 复算与证据

研究工作树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`；本次运行记录 HEAD `2eb43a8638c09fd87e02e832811e69720a788863`、物理树 `6219279e75803ed1d36847771e56e18689a55001`。使用 ORCJAX Python 3.11、JAX CPU x64、单逻辑 CPU 18、`PJRT_NPROC=1`、OMP/BLAS 线程数均 1，墙钟 43.32 秒、CPU 34.81 秒、进程峰值 333.63 MiB。运行前验证 `sys.executable` 与导入包在该工作树；最终记录包含这两项、源码、案例、强迫与所有目标回执哈希。固定选择 SHA256 `9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1`，录入 32 个计划训练站的终态，其中 29 admitted；其余不参与数值汇总。首个训练站 021 的普通物理控制是独立先前产物，共享日字段与 base 标签逐项精确相等；这个零变化控制不是额外新模拟。

在该工作树设置上述环境变量后运行 `conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.ledger_audit --root E:/ORCHIDEE-MAN-JAX --panel E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel --cache tmp/horizon_20261219/ledger-audit/cache --output <新的空输出目录> --cpu 18`。最终机器可复核清单位于 `outputs/research/monthly_coarse_graining/shared_20261219/ledger_audit/delivery/run.json`，SHA256 `86caa2b5ba784179ba94597ac73d90b14cba39cb88d6c76834fbf5336b2ce662`；每站每臂均记录来源及诊断。`shared_data.reference` 对每臂逐次核验原源码与收据，脚本运行前后核验相关研究源码 SHA。审计时 `hydrol.f90` SHA256 为 `39fa6d4bf4385c89a4370d75d314b07adf43fc1462b0c003d61d4c4dc3f20577`、`enerbil.f90` 为 `997538e93b622db72a1106deedd3e5beaaec74a3df7041a0d64caaf51d28bd3b`、`diffuco.f90` 为 `6150cf97760e29794ab642fa097caed049222076c04ad9e9817ca4dfe98d17ba`；仓库 JAX `hydrol.py` 为 `af61e86ab7ce5e29bdefb325fbba210b936289cc857959e770c20848d03a3b81`、`diffuco.py` 为 `bb7fe319f529014163299737f54dc2548416af88f357c59066b78fdaa3aa884d`。哈希只标识读取版本，不是跨平台等价性证明。
