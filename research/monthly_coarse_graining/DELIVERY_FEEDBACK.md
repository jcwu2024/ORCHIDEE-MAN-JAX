# 光合参数提高，为什么 3 月的 GPP 会下降

2026-12-17 · CPU 交付版 ORCHIDEE-MAN-JAX · 两站短窗

**最值得保留的是前期耗水对后续光合的影响。** 在 109 站，1 月开始把 VCMAX25 提高 10%，前两个月增加了碳吸收和蒸腾。随后 3 月的 GPP 比基准低 19.6%。如果只在 3 月提高同一个参数，3 月 GPP 反而增加 2.6%。模型要分清这两种情形，需要知道到达 3 月时植被和土壤各自处于什么状态。

## 先看一次月初切换

取 109.0-103.0 站 1962 年，前两个月分别按本站 VCMAX25 的 90%、100%、110% 连续推进。对每一份完整的 2 月末状态，在 3 月分别给出三个参数值。其余参数、气象、CO₂ 和 ARJV 相同。表中数值是 **3 月 GPP 总量**，单位 g C m⁻²。

| 1–2 月用量相对基准 | 3 月用 90% | 3 月用 100% | 3 月用 110% |
|---|---:|---:|---:|
| 90% | 20.17 | 20.80 | 21.28 |
| 100% | 16.52 | **17.00** | 17.44 |
| 110% | 12.95 | 13.34 | **13.67** |

同一行向右，GPP 均增加。沿对角线，固定参数贯穿三个月，结果正好相反。具体看从 17.00 到 13.67 的变化，先改变前两个月的历史，保持 3 月参数不变，会减少 3.658。再把 3 月参数也提高 10%，增加 0.327，合计减少 3.330。交换干预次序后两项分别为 +0.437 和 −3.768。前史包含碳库、叶龄、土壤水热等全部状态，不能把这个差额全部归给某一土层。

3 月切换从第 60 天植被更新开始，只覆盖生产参数向量中的 VCMAX25。3 月 1 日光合仍使用 2 月末传来的有效 Vcmax，保留约一天滞后。九组首日 GPP 均对回各自历史。三条对角线逐日结果及状态摘要与普通运行相同。切换用于解释机制，正常反演可以全程使用同一个参数。

## 用四组证据核对原因

1. **前期耗水。** 109 站基准与 +10% 的 1–2 月 GPP 总量分别为 63.55 和 68.84，蒸腾累计分别为 157.18 和 166.09 kg m⁻²。3 月蒸腾分别为 42.08 和 33.49 kg m⁻²。按每日有光半小时先求平均、再对 3 月各日平均，光合供水系数从 0.353 降至 0.263。
2. **根区变化。** 在基准和 +10% 两条自然轨迹上，首次只有第 2 层吸水权重为正的日期分别为第 88 和第 77 日。−10% 在前 95 天未出现。它描述原模型的吸水权重，不代表实地树根位置。仅据出现日期也无法解释所有供水差异。
3. **直接替换。** 保留 +10% 轨迹每半小时实际冠层、气象、盐潮和比湿，只把光合入口 humrel 换回基准轨迹，3 月 GPP 从 13.672 变成 18.263，高于基准的 17.002。只换回地表比湿，结果为 13.672。降低 10% 时，实际为 20.172，只换回基准供水后为 15.675。这是对同一光合方程的离线干预，未把交换后的蒸腾再送回水文。
4. **累计检查。** 109 站前 95 天从基准到 +10% 的 GPP 增量为 1.975。若供水不随参数变动，保留其余实测变化，得到 6.679。将各自的真实供水按六小时或一小时分段平均，增量分别为 2.079 和 1.989。这里有真实供水轨迹可用，不代表网络能够准确预测。前 95 天累计 NPP 从 41.85 升至 43.69，末日 AGB 从 4.8473 升至 4.8622 Mg 干物质 ha⁻¹。3 月下降不能外推到全年或多年。

## 对月模型的要求

- 从相同的月初状态和气象开始，改变参数后，环境模块需要响应植被耗水的改变。跨月传递应保留与分层液水和各层吸水能力相关的信息。月内仍可一次输出多个时刻的供水。只看平均天气、单个日均生长水分指标或站点编号，无法完成这里的机制核查。
- 将上述九格列为日后开发时的诊断样例。分别检查同一月初状态下的参数变化、不同历史的月初状态和固定参数连续推演。检验目标同时包括变化方向、月增量、根系状态和累计碳量。两个站均已用于设计，不能再当盲测站点。
- 本轮为 ±10% 有限扰动。离散的吸水层变化可能使局部导数与大幅度参数响应不同，现有结果不能验收月模型梯度或真实多参数同化。首要风险是漏掉参数对耗水和下月状态的作用。[上轮时间分辨率试验](ROOT_TRANSFER.md)的 263 站固定环境结果仍单列。

## 运行和证据

脚本基于研究分支 b6d5245c9ebc25692c0cecbc0f9e5b19dcb64cff。Windows，ORCJAX，JAX 0.10.1，双精度，物理包 Git 树 6219279e75803ed1d36847771e56e18689a55001 与交付 055207b5 相同。运行时包摘要 b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361。两个站均以交付验收实际用过的年末状态启动，[重启文件及摘要来源](ROOT_TRANSFER.md)见第 5 节。109 从 k17520 连续到 k22080，359 从 k35040 到 k35376。原论文气象由生产驱动读入，逐半小时计算。用各自交付 centre/used_run.def，除 VCMAX25__00014 外全不变。109 基准为 65.1264312，359 为 63.292943，ARJV 分别为 2.41047489333 和 2.45495497223。

- 生产入口 jax_orchidee/driver/orchestration.py 第 13228–13440、12386–12832 行。独立进程在第 6893–6955 和 7623–7664 行的慢过程入口观察实际光合、水文和能量模块结果，原样返回。对照进程不注册观察。日末完整 fields_by_component 按树路径、形状、类型和原始字节比较 SHA-256。日 GPP 取 modelout，日终重启 gpp_daily 已清零。两站基准前两天与交付 centre 的 369 个状态数组及日值核对。
- 过程依据见[光合输入与时钟](WATER_INTERFACE.md)和[根区权重](RAIN_TIMING.md)。Fortran 的 src_sechiba/sechiba.f90 中 sechiba_main 第 997–1055、1184–1191 行按光合、能量、水文、慢过程顺序接线。hydrol.f90 的 hydrol_soil 第 6571–6727 行更新根权和供水，hydrol_diag_soil 第 9043–9107 行加总。光合用步初 humrel，慢过程接收步末 vegstress。逐步核对二者各自的写读，未用 v6 日均量替代实测半小时输入。原光合重放只借用既有 359 光层表及共同常数，逐帧读取本站的动态输入和 ARJV，给定气温气压重算饱和比湿。
- 普通和记录两条路径共核对 306 个站点情景日，日表与所有日末状态摘要逐日一致。14,688 步原样 C3 重放最大绝差 6.88×10⁻¹⁵ g C m⁻²。活体碳收支和 GPP 减自养呼吸减 NPP 的日最大绝差分别为 2.74×10⁻¹³ 和 3.34×10⁻¹⁶ g C m⁻²。未检验全生态系统水热及碳收支。
- 359.0-071.0 站 1963 年首周为对照。VCMAX25 取基准或提高 10%，累计 GPP 分别为 21.322 和 22.486 g C m⁻²，蒸腾为 15.709 和 16.127 kg m⁻²。换回基准供水，GPP 增量保持 1.164。这个窗口未出现 109 站的反转。
- 首次尝试因过严的全数组有限值断言中止。核对两个站交付的四个日末原件，只有 diffuco_previous_step_state 和 sechiba_finalize_state 中 roughheight_pft 的 PFT1 位置为 NaN。仅这两个位置按原件断言，完整字节仍纳入对照。未改物理代码。首次冷编译曾提示代数简化器迭代，交付数值对照通过。

## 成本及复算

输出根为主目录 outputs/research/monthly_coarse_graining/delivery_20261217。采用 control、recorded、analysis 和 march。ordinary 为早期停止记录，check109 为同一输入先查。source 中保存实际运行脚本，入库时仅调整导入排序。六份半小时压缩包共 2,947,932 B。每个 run.json 保存命令、输入摘要或上游记录，analysis/days.csv 给逐日预测，analysis/periods.csv 给时段增量，march/summary.csv 给九组切换结果。

本机各积分进程分别固定一个逻辑 CPU。普通、观察两轮先后在 CPU 2 运行，分别约 276、845 CPU 秒。额外月初切换在 CPU 6，用约 357 CPU 秒，与观察部分重叠。各进程峰值工作集约 12.1、9.8、9.3 GiB。三轮共约 0.41 核时。另有冷启动失败尝试约 160 秒及短时分析。全部远低于两核时预算。正式重放分析的内部计时约 2.93 秒。观察回调会增加编译与执行开销，各轮包含不同的缓存和负载条件，不据此计算加速比。

从研究工作树调用。ProjectRoot 指主目录，Output 取新的独立输出目录，Cache 指系统 TEMP 下的本任务独立缓存。

```powershell
$Module = 'research.monthly_coarse_graining'
conda run -n ORCJAX --no-capture-output python -B -m "$Module.delivery_capture" --root "$ProjectRoot" --cache "$Cache" --output "$Output/control" --scales 100 110 90
conda run -n ORCJAX --no-capture-output python -B -m "$Module.delivery_capture" --root "$ProjectRoot" --cache "$Cache" --output "$Output/recorded" --scales 100 110 90 --observe
conda run -n ORCJAX --no-capture-output python -B -m "$Module.march_switch" --root "$ProjectRoot" --cache "$Cache" --output "$Output/march" --control "$Output/control" --cpu 6
conda run -n ORCJAX --no-capture-output python -B -m "$Module.delivery_feedback" --root "$ProjectRoot" --control "$Output/control" --recorded "$Output/recorded" --output "$Output/analysis"
conda run -n ORCJAX --no-capture-output python -B -m pytest -q tests/test_monthly_carbon_pilot.py tests/test_monthly_architecture.py tests/test_monthly_carbon_audit.py tests/test_monthly_root_turnover.py tests/test_monthly_feedback.py tests/test_monthly_cost.py tests/test_monthly_water_interface.py tests/test_monthly_rain_timing.py tests/test_monthly_root_transfer.py tests/test_monthly_delivery_feedback.py
```
