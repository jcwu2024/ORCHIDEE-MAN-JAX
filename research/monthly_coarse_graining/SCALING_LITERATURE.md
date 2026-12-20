# 训练数据规模、混合结构与参数回代的文献依据

[四轮研发计划](SCALING_PLAN.md) · [现有结构](HYBRID_ARCHITECTURE.md) · [梯度与回代讨论](PARAMETER_TRANSFER_DISCUSSION.md)

2026-12-20 阅读记录，供首轮结束后讨论及第二轮结构比较。本文中的设计均为待检验的假设，沿用四轮计划的训练划分、参数定义、物理初态、独立评估与费用口径。

## 重点原始研究

### 可微生态与水文模型

| 原始研究 | 数据、时序与模型 | 观察到的结果及证据范围 |
| --- | --- | --- |
| Fang, Bowman, Zhao, Lian & Gentine (2026), *Differentiable land model reveals global environmental controls on latent ecological functions*, Nature Communications | Methods 的 DifferLand、Model training and evaluation。JAX 中三层各 32 神经元的空间 MLP 输出 DALEC 的 31 个生态参数、7 个初态和 2 个物候参数。月步长水碳模型保留碳库、蒸散与供水反馈。2001–2023 年，共 276 个月。944 个有效 4°×5° 块中 95 块留作测试，其余 849 块约九成逐成员采样训练。训练和开发共 164,152 个 0.25° 格点、45,305,952 格点月。每块约 320 格点一批，每成员 199 轮。 | 结果 Fig. 2，仅用 PFT 的方案较完整空间预测因子方案具有高出 3%–20% 的平均绝对误差。留出块 LAI、SIF、NBE、ET、EWT 的总时空 R² 依次约为 0.88、0.76、0.71、0.68、0.45。Fig. 3 及 Methods 以跨随机初始化参数的 CV 诊断可辨识性，再选 13 个参数做 PCA。证据覆盖观测约束下 DALEC 的同一 23 年空间泛化，评分剔除头两年。讨论将参数协变作为未来复杂陆面模型的先验依据，复杂原模型的参数回代仍待验证。[原文](https://doi.org/10.1038/s41467-026-73395-4) |
| Tsai et al. (2021), *From calibration to parameter learning: Harnessing the scaling effects of big data in geoscientific modeling*, Nature Communications 12, 5988 | Fig. 2–7，Methods 的 VIC surrogate、CAMELS test、Global PUB test。训练一个输入到参数的通用映射，给 VIC 的 LSTM 替代模型或可微 HBV。SMAP/VIC 分别按 16×16、8×8、4×4 网格块取一点，校准 1 或 2 年。CAMELS 531 流域按 1999–2008 水文年校准、1989–1999 水文年评估。全球 HBV 原始数据 4,229 流域，尺度曲线在指定气候组上比较训练比例。 | Fig. 2 两年组达到 RMSE 0.05 每点折合完整推演次数由 810 降至 370、45。同一替代器的 SCE-UA 需约 950 次。论文 Fig. 2c–d 的每点耗时随密度降至 0.31 s，SCE-UA 约 90 s，同 GPU 替代器且后者未并行。Fig. 7b，全球 PUB 训练比例由 2% 至 25% 时中位 KGE 从 0.38 至 0.54，上升随后变慢。VIC 真实模型参与回代并约束替代器迭代，作者四次在估参近最优区补扰动和重训，直到 CPU VIC 的 NSE 收敛。Fig. 4 未参与校准的 ET 与独立卫星产品更接近。记录了邻近留出、时间泛化与回代验证，迭代补采需要计入费用，真实生态参数同一性仍需干预对照。[原文](https://doi.org/10.1038/s41467-021-26107-z) |
| Feng, Beck, Lawson & Shen (2023), *The suitability of differentiable, physics-informed machine learning hydrologic models for ungauged regions and climate change impact assessment*, HESS 27, 2357–2373 | §2.1–2.4，HBV 水量守恒水库与 LSTM 参数映射，比较静态或部分逐日可变参数以及纯 LSTM。CAMELS 671 流域，常用 531 流域统计。每批 100 条随机两年日序列，第一年热身，第二年计损失。1989–1999 用于同时段空间试验，10 折随机流域留出 PUB 与 7 个连续区域整块留出 PUR。 | Fig. 3、6–8，Daymet 驱动下 PUR 的两动态参数 HBV 中位 NSE/KGE 0.62/0.63，LSTM 为 0.55/0.51。十年均值和高流量趋势更稳健，低流量仍较困难。参数图跨数据划分较稳定，并有未训练 ET 的比较。证据支持区域留出与约束物理结构的价值，地理稳定性并无已知真参数对照。两年训练窗口亦与十年趋势评估有别。[原文](https://doi.org/10.5194/hess-27-2357-2023) |
| Fang, Kifer, Lawson, Feng & Shen (2022), *The data synergy effects of time-series deep learning models in hydrology*, Water Resources Research（阅读作者预印本 v1，2021） | §2.1–2.3，CONUS SMAP 36 km 土壤水与 2,773 USGS 流域。LSTM 的土壤水窗口 30 日、流量窗口 365 日。后者 1979–2009 训练，2010–2019 测试。用本区、邻区、远区、异质区训练，统一在目标区的时间留出上评估。 | §3.2、Fig. 4–6 和 Table 5，等样本数的对照只在土壤水上实行。整体而言远区、异质区数据均改善相对邻区的效果，远区与异质区在该等量试验中的差异较弱。流量试验样本量与多样性共同变化。土壤水作者预印本的 §2.3.3 与 §2.1 对时间划分文字存在差异，此处仅采用窗口与明确的采样设计。纯观测预测，未做物理参数回代。[论文](https://doi.org/10.1029/2021WR029583) · [所读版本](https://arxiv.org/abs/2101.01876v1) |

Fang & Gentine (2024), *Exploring Optimal Complexity for Water Stress Representation in Terrestrial Carbon Models: A Hybrid-Machine Learning Model Approach*, JAMES e2024MS004308，直接研究水分限制与光合、蒸散耦合的复杂度。出版页的全文请求受阻，本处核对了登记摘要及原作者的开放归档 README（含 Table 1）。16 个 FLUXNET 站、日 ET/GPP/RECO/LAI 观测，比较六种从无水分限制到联合 GPP/ET 神经网络的 DALEC990 结构。摘要显示单变量水分网络足以表达月尺度站点通量，增加水分与天气的相互作用虽改善更细尺度拟合，却带来过拟合和等效参数问题。归档的六种配置从 24 个物理参数到 24 个物理参数加两个分别含 31 和 201 个参数的网络。README 的单站示例为 25,000 次校准更新，论文的精确训练与外推时间划分、算力开销目前未核实。参数与网络共同优化使它尤其适合讨论模型结构与参数混淆。下一轮可据此比较有物理含义的水力接口和跨时尺度响应。[论文](https://doi.org/10.1029/2024MS004308) · [作者代码及驱动](https://doi.org/10.5281/zenodo.14009133)

### 长序列与计算效率

| 原始研究 | 数据、时序与模型 | 观察到的结果及证据范围 |
| --- | --- | --- |
| Gauch et al. (2021), *Rainfall–runoff prediction at multiple timescales with a single Long Short-Term Memory network*, HESS 25, 2045–2062 | §2.1–2.3，516 CAMELS 流域，1990–2003 训练，2003–2008 验证，2008–2018 测试。多时间尺度 LSTM 将较早的日输入和近期小时输入分开，传递门控状态，两个输出头预测日与小时流量。 | §3.3，同一 V100 上，朴素小时 LSTM 每次 4,320 步，多尺度结构用 365 日与 336 小时步。训练由超过 24 h 降到约 6 或 8 h。生成 516 流域十年小时预测由约 9 h 降到约 13 min。主要是滑动历史窗口中多尺度计算的节省，十年是测试覆盖期。研究未检验十年连续生态库自由积分或物理参数回代。[原文](https://doi.org/10.5194/hess-25-2045-2021) |
| Wesselkamp et al. (2025), *Advances in land surface forecasting: a comparison of LSTM, gradient boosting, and feed-forward neural networks as prognostic state emulators in a case study with ecLand*, GMD 18, 921–937 | §2.1–2.5，ecLand 6 小时合成标签，源数据覆盖 2010–2022，开发 7,715 欧洲格点。主欧洲集 10,051 格点，2015–2019 训练、2020 验证、2021 测试，计算预报时限另用 2022。相同时间拆分在 47,892 个较粗全球网格上重新开展。比较状态增量 MLP、XGB、LSTM 编码解码器及多步损失。 | §3 的一年积分，31 km 欧洲，XGB 5.4 min、LSTM 3.09 min、MLP 约 3.2 s，原模式在 16 CPUs 上约 240 min。§3.3 用异常相关检验误差到饱和的时限，短期好分数并不能确定全年状态漂移。§4 也指出离线性能与耦合性能有区别。全球比较属于配置迁移并重建模型，参数干预与回代未进入本试验，速度为不同执行设置的前向时间，无法折为本文单核反演倍率。[原文](https://doi.org/10.5194/gmd-18-921-2025) |

### 参数估计及回代的有效性

| 原始研究 | 数据、时序与模型 | 观察到的结果及证据范围 |
| --- | --- | --- |
| Dagon et al. (2020), *A machine learning approach to emulation and biophysical parameter estimation with the Community Land Model, version 5*, Advances in Statistical Climatology, Meteorology and Oceanography 6, 223–244 | §2.4、3.1、3.3。34 个参数筛到 6 个，以 100 个拉丁超立方参数组合生成全球 CLM5 教师。每组合重复 2000–2004 年驱动，15 年预热，后 5 年作平均。前馈网络输入六参数，预测 GPP 和潜热通量的 EOF 系数，另用独立 100 参数组检验。 | §4–5，合成 1,000 个组合只要秒级，原模型一个全球组合数小时。将估参实际回代 CLM 并再次预热与积分，主模态大致可复现改善，部分高阶模态不准（Fig. 10，PC3 潜热通量例外）。该替代器针对五年平均场，支持参数干预和真实回代，连续递推、长期动态与真参数不变对照仍待检验。[原文](https://doi.org/10.5194/ascmo-6-223-2020) |
| Xie, Li & Yoshimura (2026), *Enhancing Parameter Calibration in Land Surface Models Using a Multi-Task Surrogate Model within a Differentiable Parameter Learning Framework*, EGUsphere 预印本，讨论始于 2026-08-24 | §2.3–2.6，20 个 PLUMBER2 站，4 类 PFT。ILS（Integrated Land Simulator）每站 12 参数各四档单因素一年试验（48 条），另加默认轨迹。共享四层 LSTM 加两个两层分支，隐藏宽度 128，约 109.7 万网络参数，窗口 48 步（两天），训练 200 轮。每站另做 100 个联合参数扰动比较同气象下的替代器与 ILS。 | 两输出中位相关均大于 0.9 的 18/20 站进入主校准。回代原 ILS 后相对默认参数，PFT 均值感热与潜热 RMSE 分别降低 14.1% 和 13.9%。四站另有 Sobol 采样校准对照，未用作目标的 GPP 总体未系统恶化。参数接近边界仍较常见。100 个联合样本检验的是整个通量序列的相关性，对小幅干预的响应偏差与真参数不变误调仍欠直接约束。GPU A100 训练和六个 CPU 节点并行 ILS，短窗与本项目多年单核反演费用差异大。文章尚为预印本。[原文与 PDF](https://doi.org/10.5194/egusphere-2026-4009) |
| Raoult et al. (2024), *Exploring the potential of history matching for land surface model calibration*, GMD 17, 5779–5801 | §2.2.3、2.3.1，真实 ORCHIDEE 默认参数构造含白噪声合成观测，法国温带阔叶林 FR-Fon 单站。6 个参数，NEE 与潜热通量，2005 年校准、2006–2009 年检验。比较 L-BFGS-B、遗传算法与带高斯过程替代器的 history matching，每轮 60 个物理运行。 | §3.1 和 Fig. 2–4，优化后拟合好，但真参数可能落在优化后分布之外，history matching 保留更宽参数范围并覆盖真值。加入针对物候等过程的指标有助辨识参数。该研究直接说明即使没有复杂替代误差，观测与参数等效也能导致真参数恢复失败。单站的模拟与费用范围有限。[原文](https://doi.org/10.5194/gmd-17-5779-2024) |
| Sun, Guo, Dong & Lin (2026), *Automatic adjoints from a differentiable general circulation model enable global 4D-Var assimilation*, arXiv:2612.18269v1，2026-12-11 | §2.4，两个环流型于 6 小时窗口末给背景增温 1 K 的单观测，引起有物理方向的上游初态增量，加回完整非线性模型实际检验。§4.4 及补充 §5.2–5.3，冻结垂直湍流交换系数的导数路径，并在 Kuo 对流闭合采用有界反向代理导数，前向轨迹保持严格一致。 | 补充 §5.5 的两窗口测试，把 FP64 的普通切线有限差分 Taylor 检查与实际 FP32 运行线性化的伴随内积检查分别报告。6 小时 Taylor 检验的最小相对余项约 0.152% 和 0.404%，较大扰动会跨越离散开关，微小扰动受浮点误差影响。生产伴随内积相对差最大约 0.0117%，CUDA Graph 与同路径回放逐位一致。补充 §5.6 中 RTX 5090、90 步窗口的前向/伴随耗时中位分别约 2.53/9.88 s，计时排除了编译与 I/O。这里同化的是 GCM 初态，预报验证与长期生态参数的可迁移性需要另行实证。[原文](https://arxiv.org/html/2612.18269v1) |

补充 Feng et al. (2024) 的全球扩展表明，3,753 个流域中使用两年日序列（一年热身），原训练时间覆盖 2000–2016。时间检验为 1980–1997，另做随机流域与整洲留出。§3.3 欧洲整洲留出时可微 HBV 中位 KGE 0.58，LSTM 0.52，南美均更差，动态参数版本还出现过拟合迹象。它支持跨区域检验的必要性，并说明物理结构缺口也会限制模型扩展。[原文](https://doi.org/10.5194/gmd-17-7181-2024)

## 开放实现的实际入口

- DifferLand 全球版。核对 [JianingFang/DifferLand_Global](https://github.com/JianingFang/DifferLand_Global) 提交 02f4668bbb191093b79546230f4e239b552b20d7。README 可从 experiments 中运行 python calibration.py -r 1 -p PFT+CLIM+SOIL+AGE，见代码 [calibration.py](https://github.com/JianingFang/DifferLand_Global/blob/02f4668bbb191093b79546230f4e239b552b20d7/experiments/calibration.py)。forward 调映射网络，再用 jax.lax.scan 迭代 DALEC，update 经 jax.value_and_grad 求导，当前入口明确实例化 DALEC993(water_stress_type="default")。论文 Methods 文字记载其改自 DALEC 1006，当前代码文件名为 993，版本名称须随发表归档核实。当前开放实现便于参考 JAX 动态状态迭代与空间批训练，局部网络和 DALEC 的一层水库与本文 11 层土壤物理之间仍有接口差异。
- DifferLand 站点版。2024 年 [Zenodo v1.1](https://zenodo.org/records/14009133) 的公开源码和驱动压缩包已读 README，MD5 实测与登记 254f7c00cd2343902d5b6a75a7563251 一致。experiments/ce_precalibration.py 先校准良好水分条件的冠层光合能力，experiments/calibration.py -n US-Var -d US-Var.nc -c 1 -i 1 单站运行，配置切换六种水分限制，实际模型名 DALEC990。此入口提供逐站参数与网络联合校准。全球版代码和该站点版有不同用途。
- Wesselkamp ecLand。核对 [MWesselkamp/land-surface-emulation](https://github.com/MWesselkamp/land-surface-emulation) 提交 ce6128232eecc9010f2c8bd77bbad5caafadcabc。src/evaluation/forecast_module.py 的 ForecastModule.step_forecast 以已有状态启动，MLP 逐步把预计增量加回自身状态（torch.no_grad），LSTM 调 forecast 后用 lookback 以后的预测替换状态。src/lstm、src/mlp、configs 提供训练及预测变量设置。当前评估入口可参考状态增量、自由推演和多步损失，直接用于反演还需带梯度推演入口与可调参数输入。[预测代码](https://github.com/MWesselkamp/land-surface-emulation/blob/ce6128232eecc9010f2c8bd77bbad5caafadcabc/src/evaluation/forecast_module.py)
- NeuralHydrology。核对 [neuralhydrology/neuralhydrology](https://github.com/neuralhydrology/neuralhydrology) 当前提交 ab4df047c3562825dcecabcba4ecde19cf644eca。modelzoo/mtslstm.py 的 MTSLSTM 用低频状态向高频支路映射，支持不同频率隐层大小与状态传递。modelzoo/transformer.py 使用 PyTorch TransformerEncoder、时间位置编码以及屏蔽未来时刻的上三角掩码。这里可借鉴时间特征提取与状态交接。离线已知当天完整天气的 ORCHIDEE-MAN 使用条件允许一天内双向天气编码，同时物理耗水仍要沿发生顺序结算。原模型回代不能从这些通用网络类的可用性推断。Gauch 论文另提供冻结[复现代码](https://doi.org/10.5281/zenodo.4687991)。
- Xie 预印本 PDF 的 Code Availability 指向 [Zenodo 15748737](https://doi.org/10.5281/zenodo.15748737)，含预处理、训练、ILS、校准与绘图。已下载并核对 model.zip 的 MD5 e920400ac15da46831bac9000152a2b9。model/src/dPLFrameWork.py 的 Model_Inv 冻结替代器参数后回传梯度，forward 返回通量与所估参数。Surrogate.py 有共享 LSTM、时间位置编码和任务专属分支。归档另含各结果图对应的 script_ILS 和 script_MdPL。未执行外部代码。
- Tsai 的归档 README 指定 script_data/script/surrogate_LSTM_example.py 训练替代器，dPL_SMAP_train.py 固定替代器进行参数学习。README 明确建议迭代补采近最优参数，Fig. 6 的数据直接来自真实 VIC 与 HBV。Feng dPLHBV 发布页提供同一 HBV 方法的开放代码。见 [Tsai v4](https://zenodo.org/records/6383415) 与 [Feng v4](https://zenodo.org/records/7943626)。

## 五种候选的可证伪假设和成本

五类结构的物理接口、输入、标签和训练配比先沿用四轮计划。以下是建议观察结果与否证方式，具体超参数由第二轮另存实验方案。

| 候选 | 可检验的假设与最小改变 | 足以削弱假设的结果 | 算力和教师需求 |
| --- | --- | --- | --- |
| 当前根系网络 | 48 维门控日记忆和 24 维日内特征已足以表示主要水热约束。维持共享教师标签并增加样本，可用共同权重数据和完整求导复验。 | 开发站随着训练样本和训练收敛增加，原配置与同站参数变化误差仍停在相近水平，且受控重放把原因定位在缺失的状态或反馈。 | 已有 34,512 个参数，记录正推、参数求导、完整六年权重更新作为速度基线。 |
| 大容量门控网络 | 宽度 48 → 96，日内编码固定。若表示容量是限制因素，应降低已见站的基准和响应误差，并且随新数据增加改善同一批开发站。 | 训练误差低而新站的回代、弱参数误差恶化，或在额外样本与等训练量后无稳定改善。 | 用现有初始化器分别核对 48 和 96 维，后者参数量为 75,504，约 2.19 倍。每日门控参数由 22,032 增至约 57,888，实际算力倍率还取决于物理部分与编译。可复用当前标签。 |
| 日内 Transformer | 只用注意力替代 48 个时段编码器，保留同一日记忆与物理结算。假设降雨发生顺序、辐射与空气湿度的跨时段关联解释了水热误差。 | 降雨后复湿和干燥下午的水热与光合误差在相近参数量、训练量及数据覆盖下无改善，特别是改 VCMAX25 后午后供水偏差持续。 | 已知长度 48，每头每层共有 2,304 对时段的注意力分数，算力按 O(T²d) 加前馈网络增长。仅改编码时可沿用标签，独立推演必须遵守已知气象与物理反馈接口。 |
| 多时间尺度记忆 | 参考 Gauch 的快慢状态传递，在等参数量起步，快记忆响应日尺度湿润与干旱，慢记忆通过持久性门控承载多日到季节的累积信息。保留显式叶和慢碳库。 | 选定长开发站的复湿、跨季与累计碳偏差无改善，或改慢参数后长期响应反向。须分开验证多个跨度的自由积分与自身导数。 | 日内计算维持不变，快慢更新次数、门控矩阵和梯度重算分别测量。先复用六年标签，只有长时漂移确证再按第三轮计划使用更长标签。 |
| 带实际耗水反馈 | 在核实分层存水接口并保留原有根权和 C3 计算的前提下，比较一天一次水热预测与少量分段的日内反馈。通过每段已经发生的耗水更新后段供水。假设因果缺口在改参数当天午后而非日初天气编码。 | 受控重放显示供水变化方向已经正确，或补上反馈后目标 GPP、年库存和参数响应并未改善。 | 每日增加 k 个依赖顺序的解码或水量计算，须分项报告热正推和梯度成本。优先沿用现有日内、分层及通量教师字段，若新增分段水量监督，匹配比较须控制新增标签。 |

表格按研发计划排列。大容量、注意力和多尺度在文献中对应不同任务，其胜负要看同一生态入参与水热、碳状态响应数据。尤其当前 29 站的五条同起点参数轨迹仍是 29 个空间样本，物理参数变化只张成两个独立方向。增加至 60 站主要增加已有区域的密度，按原计划用等站数的跨块组合考查多样性收益，同时保留开发站与独立新块。Fang/Kifer 的等量对照与 Tsai 的数据尺度曲线说明应画出实测的训练站数和空间块数，曲线在小样本段的排序可能发生变化。

## 第二轮候选能从现有教师学到什么

在本轮开始前已约定采用原五组物理轨迹。现有数据可以拿来检验多种网络。若要使用额外监督，先列清相同标签下的对照，尤其要避免把新增监督的效果归给网络结构。

| 已经取到的量 | 1963–1968 年单臂形状 | 对下一轮的实际用途 |
|---|---|---|
| 进入光合的供水 `humrel` 和地表比湿 `qsurf` | 各 2,190 × 48 | 定位雨前、雨后和干湿季的误差。当前时段光合读取上时段末值，跨日首步从前一日末接续 |
| 层湿度诊断 `shumdiag`、土温 `stempdiag` | 各 2,190 × 48 × 11 | 重放已有根系规则，比较日内记忆与编码。湿度诊断经过分层、阈值和截断，不能直接当作可守恒的土壤水库 |
| 气孔导度 `gsmean`、光合 `gpp`、蒸腾 `transpir`、湿冠层蒸发 `wet`、裸土蒸发 `bare` 和地表温度 `temp_sol` | 各 2,190 × 48 | 可检查时段间的先后关系。已有标签不等于已有推演模块。当前联合损失未逐时段直接拟合蒸腾 |
| 分层土壤含水量 `moisture`、根权重 `roots`、吸水权重 `us` | 各 2,190 × 11，日末 | 可约束日末库存和权重，无法直接监督午间的实际分层库存 |
| 截留水 `store`、径流 `ledger.runoff`、排水 `ledger.drainage` | 各 2,190 | 第一项为日末量，后两项为日累计。不能据此还原每步分层输送 |

初步核对使用原训练站 021 及先导四站全部五臂。正式样本检查见[读回程序](scaling_cohort.py)，各变量和类型另存于 `cohorts/run.json`。时钟与过程依据为 [daily_labels.simulate](daily_labels.py) 第 35–75 行、[compact_model.advance](compact_model.py) 第 192–235 行、[daily_fit.sample](daily_fit.py) 第 64–75 行，以及[原过程审计](PROCESS_MAP.md)第 5 节 C、D、E。湿度与权重转换依据 [ROOT_REPLAY](ROOT_REPLAY.md) 的暖区 USDA2 分支。

**先把两个问题分开。** 每天输出 48 个值的网络可能从已知的天气和日初冠层预测出全天耗水影响。当前 [signed_rooted.forcing_at_dawn](signed_rooted.py) 和 [rooted_boundary.decode](rooted_boundary.py) 先给出全天水热条件，再执行光合。上午算出的蒸腾没有作为一条显式通路回到后半天。在 [compact_model.half_hour](compact_model.py) 第 140–189 行，气孔交换通过能量收支影响蒸腾，随后[分层水文计算](compact_water.py)第 264–319 行更新存水和下一步胁迫。气孔导度与实际蒸腾单位及含义不同，不能直接互换。要求模型输出蒸腾可以检验这一通量能否学准，只有让前段实际计算的耗水进入后段状态更新才能检验显式反馈。

因此前四种候选可先复用同一教师和训练目标。第五种若进入分段耗水计算，应先确定如何保留蒸腾与能量、水量收支的联系，列出新增输入、顺序依赖和求导费用。原始时段 `mc`、实际分层吸水和日内输送若确实需要监督，可在同一初态和气象下只补缺少的诊断。现有资料没有证明必须整批重算，也没有证明某一种分段方案一定足够。

## 如何判断参数是否能够交回原模型

### 准确地定位误调来源

令参数向量为 theta，原物理观测算子为 P(theta)，混合观测算子为 H(theta)，观测为 y，所有观测权重组成 W。用相同参数变换、初态、气象、时钟、观测时点和先验，以下三项可依次诊断。

1. **数值梯度。** 在混合模型自身，比较 JVP 与普通双边差分，并和 VJP 做内积检验。按照 Sun §5.5 的方法做扰动幅度扫查，同时记录阈值分支是否改变。局部线性区的 Taylor 余项和较大实际干预的差商分别报告。若调整反向线性化，继续测准确前向的有限扰动和实际损失，内积检验只回答所选线性化的转置是否正确。
2. **参数响应。** 在原物理与混合模型的同一参数点，各自计算有限变化量及响应雅可比 Jp、Jh。采用同一个有噪或无噪但非零的观测残差 r（两模型共用的数值向量，不随哪条模型轨迹而改变），比较 Jp 的转置乘 Wr 和 Jh 的转置乘 Wr 的方向、大小及各参数符号。再比较模型各自实际的残差。用 e = H(theta) − P(theta) 表示基准预测偏差，则在 θ 一致时两套平方损失观测项的梯度差恰为 (Jh − Jp)ᵀW(P(theta) − y) + JhᵀWe。第一项是给定物理残差的响应差异，第二项是由基准偏差引起的额外调参方向。W 固定且对称，同一先验在该差值中抵消。真参数正确且无噪时物理残差为零，误调由 JhᵀWe 引起，即使两响应方向一致也可能发生。
3. **实际更新和预报。** 按原方案的匹配优化预算，比较物理与混合模型方向，并在开发诊断中选择数个实际可行步长从相同初态回代原模型，报告物理目标下降、参数偏离真值及未来留出期误差。随机残差与共同残差试验均保存相同权重。相关系数和梯度余弦只是中间诊断。最终仍由原模型的拟合改善率、后期预测及真参数误调率共同决定。

### 何时值得针对阈值试验新的反传方式

叶层数及取水层集合是离散分支，可以出现两种不同情况。一是分支基本固定的小扰动中梯度非常大，随时间积累放大，导致更新过猛。此时可以在开发样本中定位异常的局部通路，然后考虑类似 §4.4 的受控导数冻结或限幅。二是分支内梯度很小、有限参数扰动越过阈值才造成明显变化。此时裁剪梯度没有提供跨分支信息，应先比较分支稳定与跨阈值样本的有限响应、真实目标降低及参数不变误调。任何反向逼近均须保持前向物理模型一致，并以普通差分、真实步长和零改动对照建立证据。新反向规则及新标签都属于后续待讨论试验。

### 等质量成本的共同分母

目前文献中的秒、小时和倍率跨硬件和任务，三项必须分别记账。

- 教师生成及训练一次性成本 C_off，覆盖所有标签、驱动准备、失败、权重训练、配置选择及监督所需的额外输入。若补采出现在近最优参数区域（如 Tsai 的四次循环），累积记入 C_off。
- 单次估参的完整成本 C_est，包含输入准备、首次编译与缓存加载、所有有效值及梯度计算、线搜索、优化迭代与优化过程内部必需的物理复核。记录每次求值和每个点年的核秒、墙秒、峰值内存以及实际跑成功的点数。
- 固定质量判据后，以 C_phy 表示物理直接估参的平均完整成本，C_back 为估参结束后单独交回原物理模型验证的成本，和 C_est 不重复计费。若 C_phy > C_est + C_back，可按 N > C_off / (C_phy − C_est − C_back) 求重复使用开始节省的次数。若分母非正，直接记录在该规模和质量门槛下没有总成本优势。冻结比较样本和失败分母，同 CPU 核数、精度、时段和输出，不把文献 GPU 的前向倍率当成本项目结论。

现有论文分别提供可微混合、水碳反馈、多尺度、数据扩张、已知真参数反演和真实物理模型回代的证据。本项目能进一步验证水碳动态近似的梯度是否保留原模型同站参数干预响应，以及误调是否会伴随长时预测失真。评价需覆盖原配置正确、原配置偏离及多个独立参数方向三个条件，最后由物理回代和后续预测判断。
