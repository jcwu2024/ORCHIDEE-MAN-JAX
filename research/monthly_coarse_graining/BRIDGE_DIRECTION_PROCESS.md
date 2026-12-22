# B18 普通五臂的六年自主过程评价

依据[B18 登记方案](BRIDGE_DIRECTION_PROTOCOL.md)第 2 项前半部分，评价两个种子的 rotate 第 232 步权重，与同种子已封存的 B10 joint 自主过程结果配对。沿用 B10 的 58 个训练站和每站 base、vc90、vc110、slow_minus、slow_plus 五个普通参数臂，均从原重启连续自主推演 1963–1968 六年。8 个长训练站与其余 50 个短训练站单列。所有这些评价属于原训练站范围。

## 训练来源、预测和失败

[评价入口](bridge_direction_process.py)在读入权重时校验 B18 和 B10 joint 对应种子的原 M48 模型、历史第 1,450 步起点、归一化、原五臂、原站点、8 长 50 短、四轮与 9,840 站臂年、B/D 权重系数和第 232 步封存。绑定原 B10 训练顺序摘要、B18 轮换顺序摘要、新方向 selection 和完整 teacher 的封存摘要。按冻结的 38 个名额原顺序核对实际获得七臂完整补充标签且参与轮换的站。未获准名额沿用训练中原名次及原 slow 对。六年普通过程评价始终使用原五臂的物理标签。

前向及读出直接使用 [B10](BRIDGE_PAIR_PROCESS.md) 的 `bridge_trace.site_trace`、`bridge_read.site_rows`，保留原 M48 的有符号整轨迹入口、日碳检查、气象时钟、根系及半小时供水/比湿入口。五臂分别从同一物理初态自主运行，其他参数臂仅用于事后响应评分。021 站每臂另执行 B10 原公开有符号预测控制，核对完整日量、末态和过程输出的离散量及 10⁻⁸ 连续绝差。021 如出现来自模型检查的科学失败，保留原臂失败并继续该站其余臂；其他站沿用原 B10 失败记录。上游身份、诊断或读档核验失败作为技术中断记录。每份评价有 290 条计划尝试，逐站记录实际耗时、编译和峰值内存。

## 独立读回及同站统计

[报告入口](bridge_direction_process_summary.py)核对 B18 两份和对应 B10 joint 两份过程、权重及原参数臂的输入指纹。逐臂重新读取已认证预测包，并通过 B10 原评价器重算七张过程指标表，对既存逐站表全部字段及分母逐值核对。使用 B10 独立碳评分，由原每日六碳量重算 A、原参 B、D 及各碳量和参数臂分量。每条成功原 M48 轨迹另核对状态中的 48 维记忆形状和精度。

指标沿用 [B10](BRIDGE_PAIR_PROCESS.md) 的受光供水与比湿、根支持和六碳量水平及响应。`h_mae` 以进入 C3 的实际 h 与同一半小时短波 >10⁻⁸ 的掩膜计算；`response_supply_error_abs` 是相同光照样本上各扰动相对 base 的供水变化与相应物理变化之差的 MAE。比湿采用原 g kg⁻¹ 口径，根支持错日采用原逐日正支持。碳量 A 为五臂整体、B 为原参数臂、D 为四个扰动扣减各自模型基准后的误差，沿用 B10 原月尺度通量、年末库存及物理原参数归一化尺度。

每站先按原定义求单臂指标，站内五臂水平或四扰动响应等权，再按站等权。`PAIRS` 分别报告每个种子各自完整五臂的共同站，并给出两种子两个模型都完整的交集，后者先在同一站平均两个种子，再按站等权。保留预定站数、实际共同完整站数、双方均值及差值、改善/退化/相同站数与缺失站列表。`SITE_PAIRS` 逐站保存同一比较分母中的双方指标和差值，分别包括单种子和两种子交集。`SITES`、`ARM_LEVELS` 和 `ARM_RESPONSE` 给出逐站、逐臂结果，并标记 B18 中该站是否实际参与新增方向轮换、对应五臂是否完整。汇总的 `LEVELS`、`RESPONSE` 对三个维度（模型、种子、参数臂）使用 B10 原等权方法，限定于四组完整交集。该普通过程结果与 B18 另行登记的单参数方向、开发站和长期评价共同解释。

## 输出及成本

在研究 checkout 中使用 ORCJAX CPU 双精度，一进程绑定一核，保持 B10 的 3 GiB 峰值工作集资源门。评价及报告各仅缓存一个物理案例。`$b` 为原 `bridge_644ca7bf` 输出目录；实际任务核分配由协调者统一安排。下面给出 CPU22 的接口示例。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_direction_process --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 22 --output "$b/direction/process/43" --seed 43
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_direction_process_summary --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 22 --output "$b/direction/process/report"
```

B18 共 580 条计划新预测，B10 joint 参照另有 580 条，报告共核对 1,160 条尝试。评价输出 `run.json`、`complete.json`、每站 `site.json`、成功臂原始数值包以及 B10 原七张指标表。报告统一输出 `BRIDGE_DIRECTION_PROCESS_*.tsv`，包含 `MEANS`、`PAIRS`、`SITE_PAIRS`、`SITES`、`ATTEMPTS`、`FAILURES`、`ARM_LEVELS`、`ARM_RESPONSE`、`LEVELS`、`RESPONSE` 和 `READBACK`。最终报告记录独立读回总行数、最大数值差和末态记忆检查数，以及输入、末步权重、两种子配对交集和完整交集的封存记录。

## 合成验证

评价与汇总用 CPU22 单核、ORCJAX x64 在研究 checkout 内进行轻量合成核验。[评价测试](../../tests/test_monthly_bridge_direction_process.py)和[汇总测试](../../tests/test_monthly_bridge_direction_process_summary.py)最终共 8 项通过（3.55 秒，峰值私有内存 147.07 MiB），Ruff 检查通过，合成夹具随测试结束自行清理。覆盖原 M48 预算和训练来源、轮换名册原顺序及未获准站、021 科学失败分母、B10 原 trace 入口、同种子严格配对、缺失站及完整交集、原 M48 状态形状。图谱未覆盖相关研究脚本，现有接口使用直接源码核对，并按 B18 拟合接口契约延迟导入。实际普通五臂评价和读回由协调者安排，真实耗时和结果待对应封存。
