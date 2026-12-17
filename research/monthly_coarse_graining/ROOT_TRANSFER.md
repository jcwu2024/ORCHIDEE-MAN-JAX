# 月模型需要保留多细的供水时间信息

2026-12-17 · PFT14 · Windows CPU · 存档条件重放

**建议保留月初状态和六小时气象输入，每月一次估计月内环境。先比较半小时和一小时的光合供水，保留半小时原光合和逐日植被碳更新。** 月调用频率与月内输出分辨率可以分开选择。具体网络尚未确定。109 站前轮所用日均量的物理解释需要订正。

在 263 站 1990 年的单参数试验中，设定有效光合能力为基准的 110%，用 12 个月的 GPP 回推。把光合供水平均到每六小时，估计只得到 100%，每小时得到 108%。若预先用完整的基准年逐月纠偏，两者分别得到 109% 和 110%。这说明基准偏差会妨碍反演，同时还需单独检查参数改变后的增量。此例固定了其他输入，未验证完整模型中的 VCMAX25 反演。

## 1　两个同名水分指标

[上轮两站](WATER_INTERFACE.md)和[降雨时段](RAIN_TIMING.md)中的 daily 是 v6 的 daily_interface.humrel_daily。它来自水文写出的 **vegstress**，描述生长的水分条件。光合实际读取的是上一步的 **humrel**。水文对二者使用了不同的归一化阈值。前者到了田间持水量才取满值，后者可更早取满值，且还有残余水等分支。不能固定乘一个系数相互换算。

- 直接证据来自原版 Fortran 的两次完整日记录。263 站第 359 日光合实读 48 步均值为 0.077298，同日水文写出 humrel 均值为 0.085359，日累计的 vegstress 均值为 0.068287。273 站第 116 日三者分别为 0.246288、0.256787 和 0.251263。两日逐步核对前步写出的 humrel、当步光合读取、当步 vegstress 和生长端实际接收值，并核对日终累计量。
- 旧报告表格保留为代理试验。月均、日均、按雨量分配都混入了生长指标。用 48 倍日均减日末构造的 47 步预算仅为人为假设。先前 359 站连续一年的误差和导数仍描述使用这一代理时的表现。两站 730 天的全部旧重放列重新计算后 days.csv 逐字节相同。
- 原版 src_sechiba/hydrol.f90 的 hydrol_soil 第 6571–6727 行分别构造 us、humrelv 和 vegstressv，hydrol_diag_soil 第 9043–9107 行分别加总。sechiba.f90 的 sechiba_main 第 997–1003、1049–1055、1184–1191 行先传 humrel 给光合，再传 vegstress 给慢过程。slowproc.f90 的 slowproc_main 第 346、399、976 行将后者命名为 humrel，src_stomate/stomate.f90 的 stomate_main 第 2483、3201 行累计。JAX 的 driver/orchestration.py 在 v6 提交 19087b17 第 5786–5789、5878–5881 行和交付物理树第 6852–6855、6951–6954 行同样改名，stomate/daily.py 第 474–489 行累计。v6 的 fast_day_target 与 daily_fold 已逐日核对。配置文件中的 PEAT_HYDRO 与水文局部分支需分别检查，263 站原生实参中水文局部开关为假。

## 2　跨站检查月初根系状态是否有用

固定 1963、1990 和 2004 年，在 v6 时空训练交集中读取 535 站共 1,605 个已验摘要的年末检查点。只有第 2 层吸水权重非零的年末分别为 25、27 和 37 个。72 站至少出现一次，2 站三次都是。年末抽样无法估算全年发生频率或全球面积占比。

排除早期探索的 001、109、359 站，从同站出现两种状态的站点中取年份距离最近的一对，若并列先取较早的第 2 层独占年。未按 GPP 挑选。共 69 站、138 站年、1,656 月、50,370 日。月初只看上日末根权，一月不使用上年旧权重。年末状态只用于筛选站年。每日入口、日均生长指标、当日末供水、盐潮等均有存档输入，逐日独立重放。按月比较 GPP 总量的绝差之和除以对应组的存档 GPP 总和，5 个零 GPP 站年也计入分子。

| 处理 | 全 69 对 | 两年年均 GPP 均通过论文对照的 53 对 |
|---|---:|---:|
| 固定月初 humrel | 27.34% | 27.25% |
| 月平均生长指标 | 7.08% | 7.06% |
| 日平均生长指标 | 6.05% | 5.98% |
| 全部按六小时降雨量分配代理预算 | 5.30% | 5.36% |
| 仅月初第 2 层独占时按雨量分配 | 4.59% | 4.52% |
| 改用日初判断 | 4.52% | 4.46% |

- 全部样本的 528 个第 2 层独占月占 GPP 的 18.4%，贡献日均法月绝差的 69.0%。切换后这组误差从 22.69% 降至 14.77%。其余 1,128 月维持 2.29%，若强制按雨量则升至 3.16%。逐站比较两年各月绝差之和，61 站改善、7 站变差、1 站变化不超过 10⁻⁸ g C m⁻²。后续应检查根系状态能否预测，暂不采纳人为分配规则。
- 将 v6 年均日 GPP 对论文年表按 10⁻⁵ + 10⁻³ × |参考值| 复核。118 个站年通过，20 个超限，逐项见 summary/years.csv。只纳入两年都通过的 53 站，48 站改善、4 站变差、1 站持平。年均一致仍允许月内偏差。以上结果只代表有意挑选的配对样本。
- 20 日代理预算超出可行范围，最大越界 0.0984，统一回退日均代理。合计 GPP 约 1.06×10⁻⁶ g C m⁻²。另有 108 站年至少一个日末地表比湿与气象比湿绝差超过 10⁻¹⁰ kg/kg，93 站年超过 0.001。两站上轮看到的近似相等不宜外推。这里用前一半小时气象比湿替代地表比湿的残差也计在重放误差中。

## 3　只改变光合读到的供水时间

主线旧审核保留了 263.0-107.0 站 1990 年第 60、128、246、359 日和 273.0-101.0 站 1995 年第 116 日的 JAX 半小时输入。另有原生 Fortran 的第 359、116 日完整记录。所选日期原本用于追踪两个实现的分歧，不能直接代表其他时段。各自以自己的实际 GPP 为准。对原生侧采用实测有效 Vcmax、LAI、温度记忆、辐射、水分、盐潮及 CO₂ 等输入，同站配置常数和光层表来自对应 JAX 记录，气温气压核对后重算饱和比湿。仅验证 GPP。

原样输入重放 336 帧，单帧 GPP 最大绝差 2.37×10⁻¹⁴ g C m⁻² 以内。逐帧有效 Vcmax 同乘一个系数，固定 ARJV、供水和其余状态。系数为 1 处的自动微分与中心差分（步长 10⁻⁵）最大绝差 2.39×10⁻⁹。每个供水平均区间从当日第 1 帧开始分组，其他输入逐帧照旧。下表为日累计 GPP，括号内为有效 Vcmax 增加 10% 后多出的 GPP，单位 g C m⁻²。

| 输入 | 原版 263 第 359 日 | 原版 273 第 116 日 |
|---|---:|---:|
| 保留半小时供水 | 0.13836（0.01226） | 0.29798（0.01538） |
| 供水按日均分 | 0.39770（0.03534） | 1.87025（0.16435） |
| 供水按六小时均分 | 0.19694（0.01819） | 0.38697（0.03313） |
| 供水按三小时均分 | 0.15040（0.01379） | 0.37295（0.03144） |
| 供水按一小时均分 | 0.14006（0.01248） | 0.29829（0.01532） |
| 换成日均生长指标 | 0.35590（0.03174） | 1.90365（0.16710） |

273 站这天第 13–24 帧均有光却没有供水，最后 12 帧有 11 帧无光，供水系数之和却占全天约 91%。平均处理把部分供水移到了强光时段。仅把地表比湿换成上一帧气象比湿（首帧保留），原版两日 GPP 分别变化 −0.00054、−0.00603。JAX 263 第 60 日供水一直为 1，同样换比湿导致 GPP 从 5.19146 降低 0.16418。JAX 273 的自然值只有 0.07596，六小时供水误差 +0.00803，明显不同于原生路径。

## 4　固定其他输入，检查全年误差与反演

263 站原版 1990 年有 17,520 步水文和能量记录，缺完整逐日有效 Vcmax。采用两种条件组合。第一组使用原版逐日入口 LAI，第二组换用 v6 逐日 LAI。两组都使用 v6 同站同年的有效 Vcmax、温度记忆、盐潮控制、配置和气象重建。原始气温、短波和气象比湿与原版输出逐帧核对。供水和地表比湿按原版上一步写出平移，首帧用原始重启，59 个实测入口核对供水、比湿和 LAI。

**这里每组都用自己的半小时重放作真值。** 没有恢复原生完整年轨迹，也没有模拟冠层、耗水和参数之间的反馈。表中为第一组，月总量绝差之和除以参考月总量绝对值之和。参数响应单独用月增量作分母。比湿修正为进入光合的地表比湿与滞后一帧气象比湿之差，气象仍逐帧计算。

| 保留的信息 | 月 GPP 误差 | 局部导数误差 | 光合能力增加 10% 时的增量误差 |
|---|---:|---:|---:|
| 日均光合供水 | 28.69% | 42.86% | 44.36% |
| 六小时供水 | 8.43% | 17.35% | 18.36% |
| 三小时供水 | 3.06% | 7.19% | 7.74% |
| 二小时供水 | 1.92% | 4.73% | 5.17% |
| 一小时供水 | 1.12% | 2.53% | 2.81% |
| 半小时供水，直接沿用气象比湿 | 1.23% | 1.13% | 1.12% |
| 半小时供水，六小时比湿修正 | 0.20% | 0.27% | 0.28% |
| 一小时供水，六小时比湿修正 | 0.99% | 2.33% | 2.59% |

前五行均保留真实地表比湿。第二组的六小时、一小时供水月误差分别为 8.58%、1.20%。这些值评估真实序列被压缩后的损失，环境预测还会增加新的误差来源。

**单参数回查。** 取半小时版本在 90%、100%、110% 下的 12 个月 GPP 为无噪声目标，在基准的 75%–125% 之间逐 1 个百分点搜索，最小化 12 个月等权平方差。另将各近似在 100% 时每月的偏差预先扣除，固定该修正后再搜索。后一试验刻意给出理想基准信息，检验拟合基准后仍有多大偏差。回代取估计参数放回本组半小时光合核，只衡量这一步的迁移。

| 供水 | 原设 90% / 100% / 110% 的估计值 | 逐月基准纠偏后的估计值 | 未纠偏的 110% 目标回代月误差 |
|---|---|---|---:|
| 半小时 | 90 / 100 / 110 | 90 / 100 / 110 | 0% |
| 日均 | 75 / 75 / 80 | 93 / 100 / 107 | 18.85% |
| 六小时 | 83 / 92 / 100 | 91 / 100 / 109 | 5.74% |
| 三小时 | 88 / 97 / 106 | 90 / 100 / 109 | 2.24% |
| 一小时 | 89 / 99 / 108 | 90 / 100 / 110 | 1.11% |
| 半小时及六小时比湿修正 | 90 / 100 / 110 | 90 / 100 / 110 | 0% |

75 落在搜索边界，只能说明估计触及下限。命中格点也受步长限制。第二组 110% 目标下六小时和一小时分别找回 99%、108%。按全年总量拟合时第一组六小时仅找回 97%。跨站跨年能否估计纠偏量、完整 VCMAX25 变化后的耗水、参数可辨识性及多年碳库漂移仍待检验。

## 5　下一轮最小验证建议

两份前驱均已在本机只读核对。109 的来源为 outputs/reviews/main-physics-20261201/first-eight-forward-execution/sample-109-1961.tar.gz 内 results/109.0-103.0/compiled_checkpoints/paper_driver_1961_year_end_state.pkl，359 为 outputs/hy12/b2/natural/r/359.0-071.0/compiled_checkpoints/paper_driver_1962_year_end_state.pkl。原件分别为 229,370、238,461 B，站点、年末、年内 tstep=17519 符合预期，SHA-256 分别以 b9b04843、286c3d40 开头。完整摘要和 used_run.def 均与 outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/multisite 对应站点 centre/result.json 相符。该目录的 states.pkl 是两日对照输出。历史普通两日含编译的墙钟分别约 163 和 143 秒，峰值均低于 5 GiB。新记录开销待测。

1. 优先用 CPU 交付复验过的 109.0-103.0 站 1962 年 k17520 和 359.0-071.0 站 1963 年 k35040 两个入口。核对版本、时钟、配置、入口散列和前两天普通轨迹。109 旧版在第 88 日末只余第 2 层，建议从年初连续推进到第 95 日，重点记录第 82–95 日，同时保留前两天。新版若没有发生同样的转折，如实记录。359 用第 1–7 日作对照。禁止用 v6 日末裁剪数组充当完整入口。
2. 先核对开启记录前后的 GPP、日末状态和供水。记录步初 humrel、qsurf，步末 humrel、vegstress、分层液水和根权，以及辐射、降雨、LAI、有效 Vcmax、GPP、蒸腾和每日碳收支。只扰动原参数 VCMAX25，固定 ARJV，先比较基准和 +10%，预算允许再补负向。交换相同时间的水分与冠层输入分离直接效应和反馈。
3. 先限制在本机单逻辑 CPU，建议两站累计不超过 2 核时，包含编译和重试，优先完成 109 的零改动对照。先保存短窗，不训练、无集群、无全量生产。后续比较每月一次输出半小时供水与一小时供水，基于月 GPP、参数增量、回代偏差和包含环境计算的 CPU 成本选取。即使输出更细也无需每半小时运行一次网络。

## 6　版本、成本和复算

- 研究工作树 research/monthly-coarse-graining，基点 127925f7a2021f25f0429f95a138b830d4b510aa。物理包树 6219279e75803ed1d36847771e56e18689a55001 与交付 055207b5 相同。[v6 版本说明](V6_AUDIT.md)及[源时钟和 C3 行号](WATER_INTERFACE.md)。原版写出见 hydrol.f90 第 1408 行与 sechiba.f90 第 1487 行。旧 JAX 捕获版 6a006d79，两个站点上游水分分歧见主目录 outputs/reviews/main-physics-20261210/root-supply-parity/README.md。原版观测来自作业 130669565 的 native-control/readback，年序列及入口来自 outputs/reviews/main-physics-20261207/native-annual-wave/native/263/extracted-130391813/A/1990。两批材料均为已有输出。
- 主目录输出为 outputs/research/monthly_coarse_graining/root_transfer_20261217。采用 snapshots、pairs、summary、control、frames_replay 和 annual_offset。输入分片、前驱、站点配置及观测文件散列见各 run.json、meta.json 和 summary.json。frames_native 与 frames_replay 的 frames.csv 相同，早期 annual、annual_recovery 与 annual_offset 的 months.csv 相同。未将复测算入样本量。
- i7-13700，Windows、ORCJAX、JAX 0.10.1、NumPy 2.4.6、双精度，计算固定逻辑 CPU 2。年末筛查读取 342,263,040 B，55.86 秒、峰值 386 MiB。138 站年条件重放 66.86 秒、486 MiB。7 日核对计时段两次 4.28 和 15.16 秒，峰值不超过 387 MiB。含两种冠层、7 种处理和 51 个参数格点的全年回查 83.63 秒、562 MiB。各为对应脚本内部计时，含当段编译，运行受本机其他任务影响。初查、重跑、测试另计。这里按天分批，未测完整环境预测和连续生态模拟速度。
- 在研究工作树运行。ProjectRoot 为主目录，V6Archive 为只读 v6 站点包目录，NewOutput 取新的结果目录。论文年表来自此前 root_turnover_20261216 的训练站年表，内容散列已记录。

```powershell
$Module = 'research.monthly_coarse_graining'
$Paper = "$ProjectRoot/outputs/research/monthly_coarse_graining/root_turnover_20261216/fortran_train.csv"
conda run -n ORCJAX --no-capture-output python -B -m "$Module.root_screen" --root "$ProjectRoot" --archive "$V6Archive" --output "$NewOutput/snapshots"
conda run -n ORCJAX --no-capture-output python -B -m "$Module.root_transfer" --root "$ProjectRoot" --archive "$V6Archive" --panel "$NewOutput/snapshots/states.csv" --output "$NewOutput/pairs"
conda run -n ORCJAX --no-capture-output python -B -m "$Module.summarize_transfer" --input "$NewOutput" --paper "$Paper" --output "$NewOutput/summary"
conda run -n ORCJAX --no-capture-output python -B -m "$Module.water_interface" --root "$ProjectRoot" --archive "$V6Archive" --output "$NewOutput/control"
conda run -n ORCJAX --no-capture-output python -B -m "$Module.water_frames" --root "$ProjectRoot" --output "$NewOutput/frames_replay"
conda run -n ORCJAX --no-capture-output python -B -m "$Module.native_supply" --root "$ProjectRoot" --archive "$V6Archive" --output "$NewOutput/annual_offset"
conda run -n ORCJAX --no-capture-output python -B -m pytest -q tests/test_monthly_carbon_pilot.py tests/test_monthly_architecture.py tests/test_monthly_carbon_audit.py tests/test_monthly_root_turnover.py tests/test_monthly_feedback.py tests/test_monthly_cost.py tests/test_monthly_water_interface.py tests/test_monthly_rain_timing.py tests/test_monthly_root_transfer.py
```
