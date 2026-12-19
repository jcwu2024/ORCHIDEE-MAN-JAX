# 原生重启和已有物理轨迹驱动紧凑逐日碳计算

[紧凑日碳核](CARBON_PILOT.md) · [维护呼吸反馈](FEEDBACK.md) · [复算入口](native_carbon_inputs.py)

**直接从原生重启与现有原模型逐半小时记录重建这两段日碳输入已验证。** 109 站 2002 年完整 365 日和 359 站 1963 年首周，连续推进自己的 21 个碳状态，并核对交付版物理日值与下一日光合入口的 LAI、有效 Vcmax。入口和日输入无需使用 v6 存档。两组是矿质活动土块4、满 PFT14 面积、已建立且常绿的条件重放。气象、水热和 GPP 仍来自原物理轨迹，独立预报需要由混合模型自己的水热及光合过程产生这些输入。

## 一次初始化、每天推进

- 109 的起点为 2001 年末 k718320，终点 k735840，359 的起点为 1962 年末 k35040，终点 k35376。使用已导出的 `roll_20261219/bundles/{109,359}-control` 内原生 `start.pkl`、有效 `used_run.def`、`manifest.json`。其 checkpoint 及配置摘要和物理记录完全相符，校验本运行物理包摘要、研究物理树、站点、年、时钟及四个参数。
- 21 个碳状态从 `slowproc_stomate_previous_step_state` 的 `biomass[0,13,:,0]`、`age[0,13]`、`leaf_age[0,13,:]`、`leaf_frac[0,13,:]` 提取。原生重启数组轴分别为 (1,14,12,1)、(1,14)、(1,14,4)、(1,14,4)。两个起点都是正叶量、正心材、在场、无衰老、PFT14 面积1、固定 SLA=.0153、`when_growthinit=1e33`。另取同源实际周湿度及 11 层月土温、湿度记忆。109 和 359 起始周湿度为 .06283330518 和 .99928006914，两站温湿记忆均已有内容。
- `leaf_frac` 与 `frac_age` 位于不同的更新时钟，原年底两字段已存在差异。实际使用 `leaf_frac`。由起始状态重新求冠层，109/359 的 LAI 分别为 .92785490264/3.03394449377，有效 Vcmax 分别为 42.0438103824/50.9514060530，与原始 `assim_param` 相符。后续每日日末由新叶龄与比例计算下一个日入口时刻的有效 Vcmax。
- `feedback_day` 从自身日初 12 个器官库存和温湿输入计算维护需求，原 `carbon_pilot.day` 连续更新 21 状态。分配、负库回补、死亡、逐龄周转、边心材转换、叶龄迁移及生长呼吸按原顺序处理。有效参数直接来自各自 run.def，并核对固定分配、周转、维护、面积和物候条件。VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME 的 109 基准为 65.1264312、0.0022861、0.2865736、73.7213699，359 为 63.292943、0.0296371、0.2323072、12.6732218。

## 四项日输入全部由当前物理记录重构

阶段记录为 `annual_horizon_20261219/109-boundary/stages.npz` 与 `stages_20261218/359-boundary/stages.npz`，均有 116 个字段。每个半小时源时钟必须按连续实际步号排列。每天通过 48 个1800秒的步长做原顺序累计，最后除以86400秒。

1. GPP 用记录中的 PFT14 真实 `gpp`，两个站的 `veget_max=1`，按原 STOMATE 从每步值乘 86400/1800，再逐步乘1800累计并除86400得到日 GPP。109 有15个、359 有4个负半小时值。第一轮误把日非负门用到半小时上，因此停止；更正为保留全部有符号半小时输入后，两个序列的日 GPP 均非负。日零光合分支按真实日值判定。
2. 维护用气温为实际 `t2m` 日均摄氏温度。JAX `diffuco.py:2173` 的原 C3 实参为该步 `temp_air`，`enerbil.py:1444–1453,2547` 的 `t2mdiag` 直接返回同一 `temp_air`，在 `orchestration.py:6939` 将其送进 STOMATE。源 Fortran `enerbil_t2mdiag` 1993–2021 行，2017 行直接赋相同变量。因此既有 `t2m` 字段足够。
3. 维护用根区温度从 `stempdiag` 的 11 层诊断温度，按边界深度 `[0,diaglev]` 与 (e^{-0.8z}) 的相邻差分并归一加权，取摄氏日均值。diaglev 从实际 run.def 原热水网格生成，使用 `znt[:11]`，实际层边界最后深度 1.749755620608 m，与水文最深节点 2 m 不同。每个半小时验证气温及根温的维护温度斜率因子非负，采用日均维护需求的线性前置条件得到核验。
4. 日分配的 W/N 限制需要**今天更新后的**三个记忆。给定当步 `liquid`（HYDROL 计算终态液态节点水分）、`dz`、`mcs`、`njsc`、`areas`、`under`，从同一参数表读入有效 USDA mcf 与 mcw。两站 `use_refSOC_hydrol=FALSE`，mcs 与记录逐帧核对。原积分对最上层、内部层、最底层分别用相邻节点三比一的加权式求层液态水量；同样积分 mcs/mcw 常数阈值。在单活动矿质土块且没有 SOC 改阈条件下求 `soil_wet_ns = clip((sm-smw)*(sms-smw)/(sms-smw)^2,0,1)`，原整柱低水保护 `under` 把湿度置零。格点 `shumdiag=clip(soil_wet_ns*(mcs-mcw)/(mcf-mcw),0,1)`。用本日 `slow_water`（原 HYDROL 的 vegstress）、11 层土温、重建的 11 层湿度折叠日均，再按原 7、20、20 日时间常数更新周根系供水、月土温和月土壤湿度。年首若相应记忆为空按源初始化条件用当天值，已有记忆自然延续。不重置这三项到每个样本平均。更新后温湿记忆按 (e^{-z/0.2}) 的归一层权重作氮代理，温度限制 `clip(2**((T-273.15-25)/10),.1,1)`，湿度限制 `clip(H,.5,1)`。取相乘后限幅与 `clip(moiavail_week,.1,1)` 二者之小值。

来源均为项目中的原接口及其 Fortran 对应实现。

- 半小时气象、GPP、湿度、温度入口 JAX `driver/orchestration.py:6930–6979`，`stomate/daily_inputs.py:199–225`、`stomate/daily.py:474–497,713–755`。Fortran `src_stomate/stomate.f90` stomate_main 3020–3032、3187–3267 与 `src_stomate/stomate_resp.f90` maint_respiration 205–379。
- 土壤诊断 JAX `sechiba/hydrol.py:1884–1945,7312–7347,7419–7463,7619–7627,7699–7776,8310–8445`；Fortran `src_sechiba/hydrol.f90` hydrol_var_init 4071–4088、hydrol_soil 6473–6562、6720 及 hydrol_diag_soil 9199–9284。垂向网格 `parameters/vertical_soil.py:50–130` 与 `sechiba/diffuco.py:881–920`，Fortran `vertical_soil_init` 185–444、control_initialize 593–595。
- 记忆 JAX `stomate/season.py:296–374,381–452,511–515`，进程顺序 `driver/orchestration.py:1917–2040,2085–2112`，Fortran `stomate.f90` stomate_main 4221–4251 与 `stomate_season.f90` season 386–473、593–598、748–772。
- 分配 JAX `stomate/carbon_kernels.py:2798–2804,2920–2950`，Fortran `stomate_alloc.f90` alloc 335–395、624–817。死亡及日碳过程源逐项参见[紧凑日碳核](CARBON_PILOT.md)的 Fortran 表：StomateLpj 1095–1118、1237–1268、1552–1559，npp_calc 332–387、447–530、542–588，gap 220–284，turn 577–655、841–921，vmax 197–310、320–356。

## 不重置日状态的实际闭合

两个站从自己的年末重启连续推进至终点，不读取记录的日碳状态作为下一天起点。以下数值为每日对照原物理输出的最大绝差，按各量自身单位计。

| 量 | 109 365天 | 359 7天 |
|---|---:|---:|
| GPP | 2.220e-16 | 4.441e-16 |
| NPP | 2.776e-16 | 4.441e-16 |
| AGB | 5.329e-15 | 0 |
| BGB | 2.665e-15 | 0 |
| 维持呼吸 | 3.331e-16 | 7.772e-16 |
| 生长呼吸 | 1.110e-16 | 4.441e-16 |
| 总活体碳库 | 2.274e-13 | 1.137e-13 |
| 死亡碳 | 1.388e-17 | 0 |
| 周转碳 | 1.305e-15 | 4.163e-17 |
| 日入口 LAI | 1.333e-15 | 4.441e-16 |
| 日入口有效 Vcmax | 9.948e-14 | 7.105e-15 |
| 活体日碳收支绝残差 | 4.031e-13 | 1.772e-13 |

两个原物理日账的外源 CO₂ 碳补入均为零，重放一致。这两份日账不包含每个器官的日末库存和四个叶龄年龄，因此逐日21维状态的验证使用可独立对回的总库、地上地下库存、死亡与周转、下一天入口 LAI 和有效 Vcmax 联合核对。最后一天日末冠层可以从自算状态生成，现有轨迹在终点没有记录对应的下一日入口值供比较。

109 有68个 GPP 严格为零的日子，日资源限制范围为 [0.1,0.9399953]，最小叶碳 31.8321 g C m⁻²；359 无零 GPP 日，日资源限制为 [0.9700649,0.9809602]，最小叶碳 198.2970。两站原物理均无整柱低水保护步。最终复算峰值工作集 350.29 MiB，进程合计 CPU 4.5156 s、墙钟 4.7045 s（含读取、编译、运行和写出，非热运行计时）。运行 ORCJAX/JAX 0.10.1 CPU x64，固定逻辑核14，`PJRT_NPROC=1`。本项仅运行小型21状态 JAX 日扫描，无原物理图编译、无原物理重跑、无新训练。干旱站的整年仍可条件重建原日碳，不保证水文网络给出的日水热和光合会保持原轨迹及这些分支。

## 高效耦合入口

- `initial_state(packet)` 输出 21 状态与三个物理记忆、当前源时钟；`build_daily_inputs(frames, start, soil, diaglev, params)` 所需半小时量是自身的实际 GPP、地表气温、11层诊断土温、根系供水限制 vegstress、液态含水率、当前湿度保护及有效水文配置（静态几何/土质一次设置）。现场进入模型时只需日内折叠这几项，从已有状态更新记忆。将得到的四列日输入接到 `feedback_day`；把返回的碳状态传至次日，并用 `canopy` 供次日光合。
- 如果为了独立核验要补采原日过程内部量，可利用正常逐日返回的 `daily_process_fold.daily_fields` 的 `gpp_daily,t2m_daily,tsoil_daily,soilhum_daily,humrel_daily,resp_maint_part`。最小资源核验追加 1 个 PFT14 的 `allocation.limit_w_or_n[0,13]`，可在原 `_paper_day_stomate_daily_carbon_from_bundles` 返回结果中读取其 `allocation` 字段。另从正常 `day_end_state` 每日抽取完整21维状态，及三个季节记忆、PFT在场与衰老/生长日标志。这样在无需半小时全量记录的后续原物理试验中可以独立核验上述压缩及分支。维护需求校验若需要原始 12 项需求，已有 `daily_fields['resp_maint_part']`；完整日碳原值无需修改。
- 适用原式分支由原生参数和初态、全部阶段覆盖与有符号日 GPP、日总状态及从叶龄给出的次日 Vcmax/LAI 核对约束。别的 PFT、非满 PFT14 面积、冠层清除、物候重置、SOC或泥炭阈值变化及日负 GPP 需要另外实现或原式对照。跨入后续年时须传递自产21状态与季节记忆，按年首源 firstcall 行为判空。

## 复算与输出

输入的 `manifest.json`、`used_run.def`、`start.pkl` 和两份 `stages.npz/days.jsonl/run.json` 均为已有冻结文件。最终输出在主树 `outputs/research/monthly_coarse_graining/native_carbon_20261219/final/{109,359}/`，4 文件共 306,061 字节。两份新的 `daily.npz` 保存日 forcing 四列 `[GPP,airC,rootC,resource]`、原参数四项（VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME，传入 `feedback_day` 时重排为后三者的 ALLOC_MIN、RESIDENCE_TIME、MAINT_RESP_SLOPE_C）、21维碳状态（含入口）、全部日温湿记忆和各项核算预算、日冠层参数及预测值。每站 `run.json` 记录运行身份、源输入摘要、逐项最大绝差和日期、峰值内存与输出摘要。第一轮为阶段 GPP 错误非负检查的诊断空目录，第二轮得到同一数值，末轮补充显式源时钟、适用分支和脚本摘要。三项轻量测试通过，Ruff 通过。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$out = "$root/outputs/research/monthly_coarse_graining/native_carbon-$(Get-Date -Format yyyyMMdd-HHmmss)"
$env:PJRT_NPROC = '1'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.native_carbon_inputs --root $root --output $out --cpu 14
conda run -n ORCJAX python -B -m pytest -q tests/test_monthly_native_carbon_inputs.py
```
