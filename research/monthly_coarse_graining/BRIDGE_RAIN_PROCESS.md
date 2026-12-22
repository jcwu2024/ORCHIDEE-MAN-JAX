# B20 六年自主过程评价及降雨记忆读回

按[B20 登记方案](BRIDGE_RAIN_PROTOCOL.md)，评价两个种子 43、71 和 today、weather、living 三个模式固定第 232 步权重。和 B10 joint 保持原 58 个训练站、五个普通参数臂、物理重启与 1963–1968 年源时钟一致。评价使用完整混合模型的自主植株及根系递推，结果属于同站训练域。

## 前向和状态核查

[评价入口](bridge_rain_process.py)校验原 M48 第 1,450 步起点、原训练年数及归一化来源、37,704 个参数、新 Adam、四轮共 232 次更新和 9,840 站臂年、B/D 系数以及登记的同种子 B10 joint 摘要。每个臂独立以有符号入口进行完整六年扫描，天气和本臂初态及参数构成预测输入。原教师结果和其他扰动臂用于事后评分。

保留 B10 的原入态、气象和碳收支检查。完整的记忆含原 48 个分量及新增 12 个降雨记忆分量，核对初末形状与精度、首日尾部清零及末步非负。today 的末步雨记忆必须精确为零，原模型前向控制覆盖其逐日清零。weather 同一站、种子及模式下各成功臂的末步雨记忆必须逐值一致。living 同站各臂间的记忆差异独立报告其分布。每臂原终态数值包保留 60 个记忆分量及对应摘要。

021 站逐臂额外运行相同模式、种子和权重的公开 `signed` 入口，比较诊断追踪与常规前向的完整每日记录和末态。连续量绝差限 10⁻⁸，离散量和末步根支持、供水门严格一致。对于科学失败，记录所在站、臂、参数、原因和成本，并继续其余臂的自主计算。B10 的逐日碳收支、根权、前步供水与比湿、当日 GPP 和活跃步的原核验直接复用。逐层湿度和温度误差保留逐日充分统计。

## 独立读回、配对与零响应

[报告入口](bridge_rain_process_summary.py)读取六份 B20 和两份 B10 joint 对应封存，检查源码、训练回执、固定末步权重和原物理标签身份。采用 B17 原始数值读回过程重新执行 B10 `bridge_read.site_rows`，将七张逐站表每一字段同运行保存值核对，并由原每日六碳量独立重算 B10 的 A、原参 B、D 及其分量。针对 B20 再逐臂读取 60 维末状态和尾部指纹，独立检验 today 和 weather 状态约束。常规供水评价使用进入 C3 的 h 和该半小时短波 >10⁻⁸ 的掩膜，比湿及根支持采用 B10 的原口径。碳评分使用月均通量、年末库存与对应原物理基准的归一化。

受光供水水平 `h_mae` 与扰动相对各自模型 base 的供水响应误差 `response_supply_error_abs` 为两项主指标。先臂内求误差，再站内五臂水平或四扰动响应等权，最后按站等权。主配对为 living 对 weather，其次 weather 对 today，并给出 living 对 today 的总差。各模式另与同种子 B10 joint 比较。对每一对，两个种子分别须有 58 个共同完整站、两项误差均值均下降，并且各自至少 30 站下降，才通过供水稳定改善条件。逐站主指标差和各组共同交集均保留。两种子合并描述限定于该配对两种子均完整的站，先在同站平均两种子，再按站等权。各臂 `LEVELS`、`RESPONSE` 汇总采用四模式两个种子的完整交集，单臂明细另列全部成功样本。8 个长期训练站和另外 50 个短训练站沿用 B10 分组。

零响应对照以相同物理臂相对原参臂的受光 h 响应绝对幅度为 MAE，对应 B10 `response_supply_physical_abs`。同站该物理量跨模式和种子逐值核对，再在对应候选的共同完整站比较真实预测响应误差与零响应误差。逐站及汇总分别给出两项 MAE、差值、低于零响应的站数和完整分母。

另对新增雨记忆保存每站臂尾部值的最小、最大、均值、总和和非零分量数，以及相对 base 的逐分量差异数和绝对差均值、最大值。每站对成功臂的 12 个分量分别求范围，报告最大范围、平均范围、有变化分量数及有变化扰动臂数。站级完整案例的最大范围按模式、种子和原站组分别给出最小值、四分位数、中位数、90% 分位数、最大值及均值，并保留有差异与全相同的站数。living 在单站出现相同雨记忆仍按原模型结果纳入。雨记忆值是模型内部降雨历史特征，其分量没有土层含义。

## 执行与封存

ORCJAX 双精度 CPU 一进程绑定一逻辑核，复用 B10 的编译缓存和 3 GiB 工作集资源上限。例示 CPU22，正式资源分配由协调者安排。`$b` 指向原研究输出目录 `bridge_644ca7bf`。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_rain_process --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 22 --output "$b/rain/process/living/43" --mode living --seed 43
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_rain_process_summary --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 22 --output "$b/rain/process/report"
```

B20 计划 1,740 条新预测，B10 joint 580 条参照，报告核对 2,320 条尝试。原始评价保留每站 `site.json`、成功臂数值包和 B10 七张过程指标表，以及 `run.json` 和 `complete.json`。汇总文件统一前缀 `BRIDGE_RAIN_PROCESS_`，含 `MEANS`、`PAIRS`、`SITE_PAIRS`、`GATES`、`ZERO_RESPONSE`、`ZERO_SITES`、`ATTEMPTS`、`FAILURES`、`SITES`、`ARM_LEVELS`、`ARM_RESPONSE`、`LEVELS`、`RESPONSE`、`READBACK` 和 `RAIN_ARMS`、`RAIN_SITES`、`RAIN_SUMMARY`。报告随运行记录封存原数据和权重摘要、各比较的供水稳定改善条件结果、完整交集、逐站读回行数和最大误差、计算成本及峰值内存。

## 合成验证

测试在研究 checkout 的 ORCJAX 环境、CPU22 单核和 JAX x64 上使用合成数据。[评价测试](../../tests/test_monthly_bridge_rain_process.py)及[报告测试](../../tests/test_monthly_bridge_rain_process_summary.py)最终共 8 项通过（5.40 秒，峰值私有内存 207.14 MiB），Ruff 检查通过，测试夹具自行清理。覆盖原入态时钟和年界根支持、完整雨记忆及初尾检查、today 和 weather 独立约束、同候选公开入口、登记训练范围、各主配对、零响应及完整交集、living 记忆差异分布和末态篡改拒绝。当前研究分支相关脚本未被主树图谱覆盖，接口直接按源文件核对。真实新预测和报告由协调者安排，资源与科学结果待封存。
