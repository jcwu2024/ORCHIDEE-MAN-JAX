# M96 的多土类静态输入

研究接口 `large_boundary.initialize("m96_soil", seed=43)` 沿用 M96 的天气编码、96 维跨日记忆、半小时解码和根系递推。六类共用一组权重。每站从原初态包的 `site.heat.njsc` 读取形状为 `(1,)` 的一基整数，准入随 `compact_water.TEXTURES`（1、2、3、4、5、7）。冷启动和分段连续运行均用 `compact_water.texture_matches` 核对水力表残余和饱和端点。站点身份和教师轨迹不参与静态特征。

## 数据与单位

`multisoil_net.properties(njsc)` 依顺序读取原 JAX 表，输入单位与原表一致。网络对前两个通道取相对 USDA2 的自然对数，其余通道减去 USDA2 的值，再分别除以下表的固定尺度。USDA2 中心为零，尺度不依赖站点统计。字段和数值源见 `multisoil_net.CHANNELS`、`jax_orchidee/sechiba/hydrol.py` 和 `thermosoil.py`。

|矿质土属性|原表|尺度|
|---|---|---:|
|饱和导水率（mm/d）|USDA_KS|4|
|van Genuchten α（mm⁻¹）|USDA_AVAN|2|
|van Genuchten n|USDA_NVAN|1|
|残余含水量|USDA_MCR|0.05|
|饱和含水量及矿质孔隙度|USDA_MCS、SMCMAX_USDA|0.05|
|田间持水量|USDA_MCF|0.20|
|萎蔫点|USDA_MCW|0.06|
|石英体积分数|QZ_USDA|0.75|
|干矿物固相热容量（J m⁻³ K⁻¹）|SO_CAPA_DRY_NS_USDA|250000|

原表出处见 [COMPACT_TEXTURE.md](COMPACT_TEXTURE.md) 和 `fortran_source/ORCHIDEE/src_parameters/constantes_soil_var.f90` 第 250–273、285–294、330–344 行。水力表对应 `hydrol.f90` 的 `hydrol_var_init` 第 4150–4159、4172–4244 行，根系胁迫对应 `hydrol_soil` 第 6474–6725 行，根层支撑更新见第 6584–6629、6641–6673 行。六类的 PCENT 同为 0.8，沿用 `root_replay._step`。热属性对应 `thermosoil.f90` 的 `thermosoil_getdiff` 第 2678–2740、2810–2840 行。网络使用矿物端元，教师的土层有效孔隙度与热容量还受参考土壤有机碳和水分影响，见 `compact_heat_scan.prepare_factors`。这些通道仅为混合网络的静态条件。物理教师仍计算水热传输，混合模型预测水热边界后沿用根系、C3、碳库和守恒检查。

## 调用约定

初始化沿用同种子 M96 的 75,504 个参数，另用独立随机流生成 9 × (3 × 96 + 24) 个非零投影权重，共 78,312 个参数。每日按站点属性给保留门、重置门、候选状态及解码偏置加入相应投影，首日起生效。训练时这 2,808 个参数与其余权重一同求导。使用同种子初始化的 USDA2 轨迹作零变化回归。其他土类的初始差异只检验特征是否送达。评价精度前还需在获准的多土类训练数据上完成拟合。

- 训练样本用已核验的冷启动 `Example`，包括 `case.site` 和原始水力表。调用 `multisoil_net.item(example, "conditional")` 或 `multisoil_net.item(example, "joint")`。条件预训末尾新增 `njsc`，联合训练直接读取 `site`。紧凑缓存按站保留原静态包即可，无需在每日标签中复制九通道。已冻结的训练名单及截断仍由原数据集入口执行。
- 经检查的批次可送入 `large_check.objective(kind)(p, norm, *batch)`，或分别用 `large_loss.conditional` 和 `large_loss.objective`。在更新前检查 `checkify` 错误和梯度。当前 D3 带预注册凭据的正式训练命令仍只接受原四种模型。
- 自主运行用 `large_loss.unroll(p, norm, site, column, params, seed, days)`，其首日调用 `large_model.hybrid_first`，后续调用 `large_model.hybrid_continue`。分段时传递全部返回状态。年度重置保持原规则。预编码推理经 `large_inference.prepare` 和 `trajectory` 也走同一解码器。每个 JIT 入口都应包裹 `checkify.checkify` 并对返回的错误调用 `throw()`。严格运行用 `signed=False`，允许日 GPP 微负的结果分开报告。
- `large_runtime.weights` 根据新模型名、网络叶形状、参数计数及哈希恢复。保留原 `m96` 的权重格式、USDA2 准入和气象归一化。复现旧实验须使用对应版本的源文件和原始凭据。新实验在记录中另绑定 `multisoil_net.py`、`compact_water.py`、上游水热表、代码版本及初态包的哈希。

## 合成检查

## 七日双路径核验

`multisoil_net_probe.py` 仅接收 `multisoil_common.SITES` 的主组训练站，保持协议顺序。每站核验 `input-01`、`labels-01` 及原参首个五年块的封存链，按实际水力表名和矿物热属性逐值比较初始化收据与九通道。调用 `multisoil_input.load` 的原气象模式，读取截至 1965 年的首块；物理标签读取走 `multisoil_labels.read` 的相同截止年。每次只保留首 30 日。获准训练站按站等权计算气象、湿度残差、土温的尺度，沿用 `large_data` 的最小标准差。静态物性始终使用上文固定尺度。分批运行时，结果中 `fit_sites` 和 `normalization` 标明归一化所用的实际子集及统计值。

对首 7 日分别计算给定冠层的条件损失，以及从 1961 年空碳库、首日建群开始的自主轨迹。后者每日更新碳、根系、记忆和边界。日量和教师标签只在自主预测返回后计算误差。两条路径都用原有的十项边界损失取均值，联合路径另外报告 GPP、NPP、AGB、BGB、维持与生长呼吸六个量的逐日值。按年定义的五项碳损失需要全年序列。本次使用保留有符号 GPP 的入口，同时记录负值日数，执行建群、根支撑、有效碳状态和活碳平衡检查。未训练的固定种子只核对代码通路。

土壤作用的对照保持初态、实际水力表、驱动和全部原网络参数一致，将新增的 9 × 312 投影临时置零，记录损失分量、半小时边界及碳量的最大绝差。USDA2 自身正是特征参考点，新增投影的反向梯度应为零，另独立运行相同种子的原 M96，逐字段比对边界和六列日量，记录全体元素最大绝差及 1e−10 门槛。其余土类以土壤投影损失梯度除以其 Frobenius 范数作为单位方向，分别以 1e−4、1e−6 做双边差分，与 AD 范数对比，保留两个间隔的原始值及较小相对差是否在 1e−5 内。湿润门跨过零时有限扰动可改变分支，差分不一致应连同站点及阶段披露。没有优化器状态或参数更新。代码记录数值实现与输入、标签、教师块的 SHA256、进程环境、编译、同步求值、CPU、墙钟和峰值内存。单站缺失、非法物性或模型失败各自记录，整批报告中的 `complete_sites` 只计两条路径均返回的站。

工作树根目录启动模块为 `python -B -m research.monthly_coarse_graining.multisoil_net_probe --root <project> --output <project>/outputs/research/monthly_coarse_graining/multisoil_631620da/net-probe-01 --cache <同一新目录>/cache --cpu 17`，使用 ORCJAX 的 CPU x64 单核环境。可加 `--sites` 传入主组的有序子序列。每次都需要新目录。复核时先用 `teacher50_store.sealed` 校验报告，再看各站的 `conditional` 和 `joint` 条目。

## 测试入口

`tests/test_monthly_multisoil_net.py` 固定其他输入，切换六种水力表和热属性代码，检查冷启动、紧接次日、模拟年度根系重置、初始 USDA2 与原 M96 逐字段一致性、碳平衡、错误土类与水热错配拦截。四日合成样本在第 3 日主动置年标志。条件损失反向检查使用 7 类，检查投影矩阵各行各列的有限非零范数。这组测试不需要任何真实站点、训练或已归档权重。
