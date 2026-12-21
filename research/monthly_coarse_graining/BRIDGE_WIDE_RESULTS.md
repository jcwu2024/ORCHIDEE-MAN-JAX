# B4c 湿度条件诊断的五十站扩展

按 [BRIDGE_WIDE_PROTOCOL.md](BRIDGE_WIDE_PROTOCOL.md) 使用剩余 50 个训练站，种子 43、71 的相同延长权重及五组训练参数，各运行 2190 天。W 使用原物理湿度剖面，并显式传播根系、供水和生长供水。Q 使用原物理地表比湿。土温保持网络预测。原 8 站沿用 B4 已复跑核对的四组结果。

## 数值控制

新增 2000 / 2000 条尝试，成功 2000 条，状态或控制失败 0 条。此处使用有符号训练方程。
50 站按半小时的 B3 无替换过程量控制与 W/Q 替换入口控制，最大绝差 7.77e-16，超门限元素 0。重新读取 B3 原始日观测和完整终态及 A/D 分数，最大绝差 0，未通过 0 项。
连续量绝对门限 1e−8，离散量精确匹配。土温一直预测，因此没有加入全教师替换。B4 原八站已核对过同一算法的全教师数值控制。

## 共同完整站的误差比较

A 为五个参数组的轨迹误差，D 为四个变化组相对原参数的响应增量误差。六分量尺度沿用 B4，站和种子等权。以下两因素 Shapley 是土温预测时的平均边际下降量。

|站组|完整站 / 预定站|指标|无替换|W|Q|W+Q|W Shapley|Q Shapley|W×Q 交互|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|long8|8 / 8|A|0.123684|0.0438557|0.121455|0.00814807|0.0965677|0.0189681|0.033479|
|long8|8 / 8|D|0.10907|0.0619735|0.0947107|0.00903191|0.0663879|0.0336507|0.0385818|
|other50|50 / 50|A|0.0957613|0.0376787|0.0906035|0.0109169|0.0688846|0.0159598|0.0216041|
|other50|50 / 50|D|0.0976724|0.0464211|0.0934082|0.0161574|0.0642511|0.017264|0.0259995|
|all58|58 / 58|A|0.0996127|0.0385307|0.0948589|0.010535|0.072703|0.0163748|0.023242|
|all58|58 / 58|D|0.0992446|0.0485663|0.0935879|0.0151746|0.0645458|0.0195242|0.027735|

|站组|指标|W 单项下降|Q 单项下降|W+Q 共同下降|剩余误差 / 原误差|
|---|---|---:|---:|---:|---:|
|long8|A|0.0798282|0.00222862|0.115536|6.6%|
|long8|D|0.047097|0.0143598|0.100039|8.3%|
|other50|A|0.0580826|0.00515778|0.0848444|11.4%|
|other50|D|0.0512513|0.00426421|0.081515|16.5%|
|all58|A|0.061082|0.00475376|0.0890777|10.6%|
|all58|D|0.0506783|0.0056567|0.08407|15.3%|

A 的其余50站共同替换后残余比例与原8站相差 +4.8 个百分点。

D 的其余50站共同替换后残余比例与原8站相差 +8.3 个百分点。

GPP、总自养呼吸及两个碳库的响应误差 D。在两项共同替换下的剩余误差如下。

|站组|D.GPP 原值→WQ|D.Ra 原值→WQ|D.AGB 原值→WQ|D.BGB 原值→WQ|
|---|---:|---:|---:|---:|
|long8|0.13343→0.00937|0.09233→0.00554|0.03743→0.00197|0.02784→0.00142|
|other50|0.11147→0.01505|0.08197→0.00981|0.03058→0.00434|0.02326→0.00329|
|all58|0.11450→0.01427|0.08340→0.00922|0.03153→0.00401|0.02389→0.00303|

## 站间差异

|站组|指标|W+Q 未改善|Q 的贡献大于 W|W 单项未改善|Q 单项未改善|
|---|---|---:|---:|---:|---:|
|long8|A|0/8|0/8|0/8|5/8|
|long8|D|0/8|1/8|0/8|2/8|
|other50|A|2/50|14/50|8/50|13/50|
|other50|D|2/50|13/50|7/50|14/50|
|all58|A|2/58|14/58|8/58|18/58|
|all58|D|2/58|14/58|7/58|16/58|
long8 A 共同替换后的最大残差在 189.0-093.0（0.0245）。共同替换未改善站为 无。Q 贡献较大站为 无。
long8 D 共同替换后的最大残差在 189.0-093.0（0.0287）。共同替换未改善站为 无。Q 贡献较大站为 189.0-093.0。
other50 A 共同替换后的最大残差在 101.0-097.0（0.0628）。共同替换未改善站为 025.0-109.0, 307.0-097.0。Q 贡献较大站为 325.0-087.0, 101.0-097.0, 169.0-095.0, 307.0-099.0, 173.0-095.0, 307.0-097.0, 175.0-095.0, 329.0-089.0, 315.0-097.0, 327.0-085.0, 309.0-089.0, 289.0-087.0, 301.0-095.0, 325.0-081.0。
other50 D 共同替换后的最大残差在 101.0-097.0（0.1206）。共同替换未改善站为 025.0-109.0, 307.0-097.0。Q 贡献较大站为 325.0-087.0, 169.0-095.0, 301.0-085.0, 231.0-075.0, 173.0-095.0, 307.0-097.0, 175.0-095.0, 329.0-089.0, 315.0-097.0, 327.0-085.0, 309.0-089.0, 289.0-087.0, 301.0-095.0。

|站组|种子|A 剩余比例|D 剩余比例|D W Shapley|D Q Shapley|
|---|---:|---:|---:|---:|---:|
|long8|43|6.3%|8.3%|0.06080|0.04012|
|long8|71|6.9%|8.3%|0.07197|0.02718|
|other50|43|11.2%|16.7%|0.06244|0.02090|
|other50|71|11.6%|16.4%|0.06606|0.01363|
|all58|43|10.4%|15.4%|0.06222|0.02355|
|all58|71|10.8%|15.1%|0.06687|0.01550|

同一站的两个种子按贡献较大者比较，A 的次序改变 10/58 站。

同一站的两个种子按贡献较大者比较，D 的次序改变 11/58 站。

所有样本来自已有训练站。两个种子共享同一物理材料，站点分组和替换结果用于解释已有训练误差传播。湿度剖面的贡献包括供水及根权重变化。

## 复算与执行

两进程 CPU 合计 0.355 核时，最大单进程工作集 811.6 MiB。汇总读回 16.7 CPU 秒。
所有原始数组指纹、封存权重及同站教师标签已复核，重新计算归一化误差与两因素贡献。

- [各分组、种子和站的全部误差分量](BRIDGE_WIDE_EFFECTS.tsv)
- [逐站例外与贡献](BRIDGE_WIDE_EXCEPTIONS.tsv)
- [各参数组六分量和总自养呼吸](BRIDGE_WIDE_ARMS.tsv)
- [2000 条实际尝试](BRIDGE_WIDE_ATTEMPTS.tsv)
- [新增站逐过程控制](BRIDGE_WIDE_CONTROLS.tsv)
- [独立 B3 原数组、终态和评分读回](BRIDGE_WIDE_BASELINE.tsv)
- [完整组与失败的分母](BRIDGE_WIDE_STATUS.tsv)
- [新原始证据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/wide)
- [原八站 B4 原始证据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/swap/replica)

```powershell
$env:PJRT_NPROC='1'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'; $env:JAX_PLATFORMS='cpu'; $env:JAX_ENABLE_X64='1'
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_wide --root E:/ORCHIDEE-MAN-JAX --trace E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/trace --metrics E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/metrics --cache tmp/bridge_wide/cache43 --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/wide/seed43 --seed 43 --cpu 10
# 另一份将目录和种子替换为71，并将 CPU 替换为14。
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_wide_summary --wide E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/wide --swap E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/swap/replica --trace E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/trace --metrics E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/metrics --output research/monthly_coarse_graining
```
