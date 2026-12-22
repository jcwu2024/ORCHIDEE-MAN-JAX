# B17 六年自主过程评价和独立读回

依据[预登记方案](BRIDGE_LAG_PROTOCOL.md)第 1 项，使用两个种子的 water、canopy 第 232 步完整封存权重。与 B10 joint 相同，58 个原训练站、五个原参数臂、1963–1968 年同站六年序列和物理重启均保持原资料口径。登记的 B10 joint 两份训练及自主评价按种子分别绑定，为主要比较参照。8 个长期训练站和其余 50 站另列。本次属于训练域自主过程评价。

## 前向和核对

[bridge_lag_process.py](bridge_lag_process.py) 每个参数臂独立调用 B17 有符号整轨迹扫描。只有原物理重启、气象、该臂参数和冻结网络参数进入预测。每日植被、根系、前步供水与比湿和两段 48 维记忆均由模型形成并带入后续日，额外反馈记忆首日为零。按原日内诊断湿度与根权递推，从各日 48 步预测末值重建下一半小时的 C3 入口供水、比湿，原物理年首重置仅作用于其规定的物理状态及根权。额外反馈记忆继续由前一日形成，符合 B17 训练控制。

复用 [B10](BRIDGE_PAIR_PROCESS.md) 和 [B3](BRIDGE_PROTOCOL.md) 的时钟及碳收支核验。对每条轨迹，检查源钟逐日顺序、首步物理供水/比湿、年界根支持、日内 GPP 汇总、活跃步、受光供水门、日碳余额和末端所携带的完整状态。初末记忆形状为 96，其中新增 48 个分量在首日严格为零；原始末态及收据分别保留记忆值和摘要。跨日的两个光合入口继续按上一半小时步末值构造，年首同样沿用进入状态。

021 站的每个臂额外调用同模式、同权重的公开 `signed` 预测器，独立执行无详细过程输出的常规前向。将预测的完整每日记录和末态与过程追踪版比较，连续量绝差 ≤10⁻⁸，结构及离散量逐值一致，并核对末端正根支持及供水门。若轨迹或控制发生科学失败，保存原臂、参数、原因与耗时，该臂计入计划 290 条轨迹分母；基准失败时后续臂仍独立预测。对照原物理的数据仅于该臂自主预测完成之后读入。

计算仅在 CPU 双精度上运行，一进程绑定一逻辑核。采用与 B10 相同的 checkify 编译缓存和 3 GiB 峰值工作集资源门。每站最多保留一个物理案例于案例缓存，按臂归档原有 B10 日碳、C3 入口、根诊断、GPP、激活开关、状态及逐层误差充分统计，匹配扰动响应采用相对同站 base 的误差。原始 3D 湿度、温度轨迹只在压缩为逐日层误差矩时使用。记录编译、实际推演、独立入口控制、CPU 时间、墙时和峰值内存。

## 指标与独立读回

[bridge_lag_process_summary.py](bridge_lag_process_summary.py) 从 B17 四份和 B10 joint 两份封存过程证据读回。核对模式、种子、源树、参数起点、对应的训练报告及末步权重摘要、物理案例与各臂原标签摘要。使用 B10 `bridge_read.site_rows` 从保存的数值包重新计算 `targets`、`layers`、`supply`、`periods`、`response`、`scores`、`failures` 七张逐站指标表，逐行核对运行时保存的表，包括分母、空统计和所有数值。对 B17 的末端 96 维记忆另读状态、核查形状和指纹。日碳 A、base 原参 B、改参 D 及各分量从相同物理基准的每日六碳量独立复算，使用 B10 原归一化评分。

供水为实际进入 C3 的 h，受光掩膜为同一半小时短波 >10⁻⁸。`h_mae` 是受光步水平 MAE；`response_supply_error_abs` 是四个扰动各自相对本模型 base 的受光步供水变化与相应物理变化之差的绝对均值。比湿亦沿用 B10 的 g kg⁻¹ 及受光分区口径，同时保留全时段比湿误差。根支持错日率、原根总变化以及有光供应开关分区均直接使用 B10 原指标。六碳量原评分为 A（五臂整体）、B（原参数臂）、D（四扰动相对基准），通量按原月尺度及库存按原年度末状态评分，尺度来自原物理基准。

各臂先在登记样本上按原定义求指标，站内五臂水平或四扰动响应等权，再按站等权。主比较为 canopy 对 water，两组分别与同种子 B10 joint 比较。每个种子的两项供水指标均须有 58 个共同完整站、均值下降、各至少 30 站下降才通过；两个种子均达到四项条件才称相应比较有稳定收益。报告以各配对自身的共同完整站计算均值和改善站数，保留缺失站清单。两个种子的合并描述只纳入各比较在两种子均完整的站。按 B10 口径的各臂汇总 `LEVELS`、`RESPONSE` 另用三个模式、两个种子的共同完整站；所有成功的单臂水平和已匹配响应同时逐站报告，用于查看不完整站及其余各臂。

## 调用和封存

在研究 checkout 执行，`--cache` 使用原项目的编译缓存路径，`$b` 为原 `bridge_644ca7bf` 输出目录。示例的 CPU22 为合成验证绑定，实际分配由协调者单独安排。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_lag_process --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 22 --output "$b/lag/process/canopy/43" --mode canopy --seed 43
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_lag_process_summary --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 22 --output "$b/lag/process/report"
```

四份 B17 评价输出各自的 `run.json`、`complete.json`、逐站 `site.json`、成功臂 NPZ 和原 B10 七张指标表。全计划 B17 共 1,160 条六年尝试，独立汇总包含 B10 joint 的 580 条参照，共 1,740 条。报告统一输出 `BRIDGE_LAG_PROCESS_*.tsv`，包括 `MEANS`、`PAIRS`、`GATES`、`ATTEMPTS`、`SITES`、`FAILURES`、`ARM_LEVELS`、`ARM_RESPONSE`、`LEVELS`、`RESPONSE`、`READBACK`，其中 `READBACK` 按模式种子记录独立重算的总表行、最大数值差及完整 B17 记忆复核数。报告封存 `run.json` 与 `complete.json` 含原证据摘要、各末步权重及比较门和成本。

## 合成验证

使用研究 checkout 内的 ORCJAX 解释器、CPU22 单核、JAX 双精度执行[评价测试](../../tests/test_monthly_bridge_lag_process.py)和[报告测试](../../tests/test_monthly_bridge_lag_process_summary.py)，最终 10 项测试通过（5.62 秒，峰值私有内存 207.52 MiB），Ruff 检查通过。覆盖日内/年界入态时序、根支持严格删减、96 元记忆、同候选有符号入口控制、科学失败保留、登记约束和两种子完整性判据，以及读回指标、末态或权重文件被改动后的拒绝。研究分支图谱缺少相关脚本覆盖，接口经源码直接核对；真实过程评价和独立汇总的资源及科学结果待正式运行确认。
