# B16 单参数诊断执行及读回

冻结方案见 [BRIDGE_WEAK_PROTOCOL.md](BRIDGE_WEAK_PROTOCOL.md)。原八个训练名额中七站有物理资料，一个继承失败。所有 13 臂独立从原状态出发，连续运行 1963–1968 年，预报后才读取物理目标。真实训练来源及其终点均由各自原训练验证入口核对。

## 运行

在研究工作树、ORCJAX 下各组独立单逻辑核运行。例如种子 43 的 historical：

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_weak --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/weak" --cpu 19 --output "$b/weak/forecast/historical/43" --kind historical --seed 43
```

四组为 historical、grouped、joint、expand，各使用种子 43 和 71。历史与扩展组末步为 1450，B10 两组末步为 232。训练来源、权重、训练名册、对应站的原收据和六年配置、物理源树及运行环境均封存在各目录的 `run.json`。严格和有符号入口中的逐臂成功、失败原因、逐日和末态文件以及两入口重叠核对都有记录，`complete.json` 封存完整运行摘要。

前三组完整后可读回早期结果。B15 经其冻结训练检查合格且完成后，在独立目录读回四组。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_weak_report --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/weak" --cpu 19 --output "$b/weak/early" --without-expand
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_weak_report --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/weak" --cpu 19 --output "$b/weak/report"
```

所有输出目录必须是新目录。独立读回重新认证对应权重及原训练收据、物理重启和气象、普通及额外配置的原物理收据。它逐臂重验已保存的逐日和末态文件摘要、六年钟、碳闭合、GPP 符号、两入口重叠诊断，以及原三年观测、参数响应和通道指标。物理逐日数组须与原始标签完全一致，严格及有符号预报的数组须与 response 文件一致。跨模型、种子保持同样的物理配对身份。读回只重算指标，无需重新推演。

## 输出

所有 TSV 都按模型、种子和入口分别给出，方向和两个三年窗均保留。空白指标表示该值未定义或没有对应预报。

- `BRIDGE_WEAK_DIRECTIONS.tsv` 每个模型、种子、入口、窗口、方向按八个冻结名额一站一行。主指标 `weighted_half_contrast_l2_error` 为加权对称配置半差的 L2 误差，物理中心割线范数乘扰动步长给出 `zero_error`。基准臂失败时，若正负配置均成功，中心响应仍可计算。记录两端和基准臂状态及失败原因。
- `BRIDGE_WEAK_CHANNELS.tsv` 为原六碳通道的平均通量或末态存量的中心响应、有效判据及方向。有效反号表示物理和预报符号相反，另报有效响应中预测为零及总方向不符。
- `BRIDGE_WEAK_ATTEMPTS.tsv` 保留 13 臂的全部计划名额、失败、负 GPP 日数、末钟、两入口重叠以及逐日和末态文件摘要。
- `BRIDGE_WEAK_DIRECTION_SUMMARY.tsv` 和 `BRIDGE_WEAK_CHANNEL_SUMMARY.tsv` 保留计划分母 8、物理合格分母 7，以及每一指标的有效分母或有效通道数。方向误差、范数、范数比、相对误差和余弦按站等权报告。比较中的最差站为最大误差站。
- `BRIDGE_WEAK_PAIR_SITES.tsv` 逐站比较同种子的 historical，另有 joint 对 grouped，以及每组对零响应的独立对照。负的误差差值表示误差下降。
- `BRIDGE_WEAK_PAIR_SUMMARY.tsv` 分别保留前组、后组的全部可用数值及共同有效站的均值、中位数和极值。每一个种子、窗口、入口分别判断七站全齐、共同站均值下降且至少四站误差下降。
- `BRIDGE_WEAK_STABLE.tsv` 按比较和方向归纳稳定性，严格及有符号各需四个种子与窗口组合全部满足上述条件。零响应比较单列。

汇总目录的 `run.json` 保留原预报、训练权重与原物理数组的来源摘要、运行成本及每张表的文件摘要和行数，`complete.json` 封存总摘要及逐表摘要。

合成验证覆盖冻结入口、训练名册收据、78 维半差公式、零响应、基准失败而两端成功、单端失败、物理失败、有效反号、按站配对分母、稳定门限及原始数组和末态读回。此项只能支持训练域内有限方向诊断。
