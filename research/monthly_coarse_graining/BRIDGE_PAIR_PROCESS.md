# B10 训练区完整混合模型日内过程预报与同站比较

按 [BRIDGE_PAIR_PROTOCOL.md](BRIDGE_PAIR_PROTOCOL.md) 第一项判据，使用原 58 个训练站、最初六年、每站五个完整物理参数臂。两个已注册种子各对四种损失目标的第 232 步权重评价一次。逐臂有符号完整混合模型的前向计算及读回沿用 [B3](BRIDGE_PROTOCOL.md) 和 B5 原入口，由各臂本身的日初状态和气象推进，每组独立生成预测。物理标签仅进入读回和评价。预报范围包括原来训练用 24 年的八站（`long8`）最初六年和余下 50 站（`other50`）。

## 过程预报控制和数据来源

[bridge_pair_process.py](bridge_pair_process.py) 首先复核对应种子的 B5 过程无变化控制，原 M48 第 1450 步权重在 021.0-111.0 一站五臂的逐元素读回和 B3 指标均须一致。四组续训报告、完成标记、训练站域、原起始权重、环境、精度、参数结构及其第 232 步检查点由 B10 的训练验证器和 `shared_assess.provenance` 绑定。新权重预报使用 `bridge_trace.site_trace` 和 `bridge_read.site_rows`。021.0-111.0 的每臂附带有符号普通入口与追踪入口无变化控制（连续量差异上限 1e-8，离散量一致）。遇到其他站的原前向运行检查异常，保留原臂失败原因。如果首站无变化控制不能完成，该运行没有完整封存。每份完整运行须包含 290 个尝试，并保存全部成功臂的源绑定、最后时钟和碳闭合控制。

每站由原 B3 追踪器独立生成真实入口供水 `humrel`、入口比湿 `qsurf`、步末生长湿度、根分布、光合作用和热湿剖面误差矩等。原湿度、日值、根支持和光照条件统计全部复用。变量比湿误差及参数响应以 g/kg 报告，供水为无量纲。每份 B10 运行保持 B5 的 `targets.tsv`、`layers.tsv`、`supply.tsv`、`periods.tsv`、`response.tsv`、`scores.tsv`、`failures.tsv` 格式，以及逐站 `site.json`、逐臂 `.npz`、运行报告和 SHA-256 完成标记。预报区结果目录位于 `bridge_644ca7bf/pair/process/{objective}/{seed}/`。

## 读回统计

[bridge_pair_process_summary.py](bridge_pair_process_summary.py) 验证八份新运行及两个同种子原 `extended` B3 运行的完成标记、源和检查点、逐站逐臂凭证、已保存统计表的完整性和 SHA-256。核对全部已完成臂的原始预测数据的 SHA-256，并从五臂完整站的原始预测和认证教师数据读取 `obs` 与 `clock`。沿用 `shared_score.score` 的月长、年末库、教师原参数均方根及固定下限，核对现存 A、D 与原始数组重算的结果。

- A 为五臂的六变量等权实际归一化 RMSE，B 为 `base` 参数组的六变量等权实际归一化 RMSE，D 为四个扰动臂分别扣除各自模型的原参数预测后的响应误差，按四臂及六变量等权。评价使用实际 RMSE，训练的 0.01 平滑和权重不进入该读回。表中还保留 `A/B/D_<variable>` 的逐变量结果、`A_<arm>`、`D_<arm>` 及各臂的每个变量分量。
- 每种模式给出全部五臂完整站的均值和站数，同时给出 `all58`、`long8`、`other50` 的分组结果。两个种子分别评价。`both` 将同一站的两种子等权平均后再对站等权平均，要求该站两种子均完整。
- 七个有注册关系的匹配比较分别使用双方完整站。四个新目标各自与旧 `extended` 比较，`base`、`response`、`joint` 各自另与 `grouped` 比较。在与 `grouped` 的第二组比较中，报告每个种子原方案四项训练区判据：`base` 的 B、`response` 的 D、`joint` 的 B 与 D。两个种子每项都要求 58 站完整、站均值下降且至少 30 站下降。每项保留分母、差、降低/增加/相等站数与缺站。
- 四种新目标均完整的站用于 `joint − base − response + grouped` 的因子交互，对每种子和两种子等站权结果报告均值、站数和交互符号统计。过程变量既有全时段水平误差，也有光照供水和比湿水平的偏差、绝差、根权重/支持与剖面门差，以及各扰动相对原参数的物理、预测和误差响应。所有比较均沿用五臂完整站，另提供十份运行且两种子均完整的共同站集上的逐臂水平和响应汇总。

所有汇总均输出至 `pair/summaries/process_all/`，含运行报告、文件指纹及完成标记。表名统一前缀为 `BRIDGE_PAIR_PROCESS_`。

|后缀|内容|
|---|---|
|`SITES.tsv`|10 份运行的全部站（含无完整五臂站），A/B/D、分量与过程指标|
|`MEANS.tsv`|各模型、种子和站组的完整站均值与缺站|
|`PAIRS.tsv`|相同站上相对原 `extended` 和 `grouped` 的指标差及站数|
|`INTERACTION.tsv`|四新目标的匹配因子交互|
|`GATES.tsv`|训练区第一项判据的八个分项及通过状态|
|`ATTEMPTS.tsv` / `FAILURES.tsv`|全部 2,900 个尝试的分母和失败原因（其中旧 `extended` 为 580 个）|
|`LEVELS.tsv` / `RESPONSE.tsv`|共同完整站集的逐臂过程水平、响应幅度及符号统计。在存在共同站时输出|

此入口的结论范围为训练区六年数据。七个开发站、原八个长站、严格入口、回代参数与物理后窗评价由 B10 另一评价入口覆盖，训练区过程判据本身不产生这些结果。

## 本机命令与当前验证

工作目录为 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，研究分支 `research/efficient-differentiable-hybrid`。开发起点 `f231034256ccaeb85490f442b6a549b99b6cb3a8`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。使用 ORCJAX CPU 双精度，单核，OMP/MKL/OpenBLAS/PJRT_NPROC 均为 1。

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/pair'
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_pair_process --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --output "$b/process/joint/43" --objective joint --seed 43 --cpu 0
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_pair_process_summary --root E:/ORCHIDEE-MAN-JAX --output "$b/summaries/process_all" --cpu 0
```

以上第一条预报命令为单个注册组合示例，正式运行需要由本轮资源安排替换 CPU 号并运行全部八份组合。第二条在全部八份封存后运行。七项轻量测试已通过，覆盖物理归一化、原参数和双臂误差、自然月日数、年末库、配对与交互缺失分母、八项门限、训练报告绑定、输出注册以及碳包时钟和闭合。只读复核旧 B3 的 021.0-111.0 两种子已有五臂和教师包，核实 SHA-256、源凭证、A/D 的已有结果及补算 B，两个 B5 控制完成凭证均有效。
