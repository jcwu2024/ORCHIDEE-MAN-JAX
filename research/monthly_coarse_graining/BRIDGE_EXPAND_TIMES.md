# B15b 新增长期站与 B1 四站的预报及读回接口

[登记协议](BRIDGE_EXPAND_PROTOCOL.md) · [原四站时间外推](BRIDGE_EVAL.md) · [原长期评分](WINDOW_PROTOCOL.md)

本页记录运行前的评价接入方法和收据格式。实际预测及结论由本轮各阶段封存后形成。

## 固定站、模型与参考

四个 B1 站继续使用六年训练输入，组标识为 transfer。本轮新增 rank 5–16 的 12 个名额逐一保留。五臂新增长期资料获准的站归入 added，未获准五臂但拥有独立验证的 48 年原参物理控制的站归入 other_control，未通过物理参考的剩余名额归入 unavailable。

预报读两份各自封存的教师收据。B1 绑定原气候名单、站址收据和物理参考。新十二站绑定 B15a 逐站尝试及总体收据，以通过原物理检查的 physical_attempt 为来源。若第二次尝试标签失败，但较早尝试留下完整物理参考，仍可在 other_control 评估。读回原 1962 年末初态、气象、原参、case 与控制指纹以及每日物理轨迹，其源钟为 35040–876000。每次加载一个站，完成该站两入口及核查后再进入下一站，避免把多站 48 年气象同时驻留。

同种子用原八站延长末步 historical 和本次正式加长末步 expand。新模型额外核对同一 58 站名册、同种子预训练及初始 Adam、1450 次更新、六年归一化、原日碳配方和本轮获准资料 SHA256。加长后的 24 年训练站集合等于原八站加本轮 added，其他站仍为六年。预报从同一原参物理初态连续自主推演 1963–2010 年。调用原 M48 的严格入口及有符号入口，沿用日时钟、末态、活体碳闭合、负光合日与重叠误差门限。

历史入口先在 B1 四站逐一与上一批同权重的封存预报核对，包含成功日值与末态、旧评分、离散量及严格失败的原因和时钟。这四站本身就是零改动对照。任何 B1 零改动核查失败时，后续历史组名额记作 control_blocked 并保留原因。新增模型可以独立生成预报收据，比较阶段必须通过同种子历史零改动检查。

## 运行入口与单独读回

下列入口供上游完成数据、代码和相应模型锁定后的正式运行使用。每种模型和种子分别产生一个收据，输出目录固定为 expand/times/historical/43、expand/times/historical/71、expand/times/expand/43、expand/times/expand/71。CPU 参数由正式运行的资源分配决定。选项 reference-sha 可显式给出已封存的 B15a 总体 SHA256。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$base = "$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/expand/times"
$kind = 'historical' # 或 expand
$seed = 43          # 或 71
$cpu = 21           # 替换为该进程已分配的单核
$ref = '<已封存的 B15a 总体 SHA256>'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_expand_times --root $root --cache "tmp/bridge_expand/times/$kind/$seed" --output "$base/$kind/$seed" --kind $kind --seed $seed --cpu $cpu --reference-sha $ref
```

四件预报封存后，以单独进程核查权重身份、参考、每项尝试、原始日值、末态、闭合、评分及 B1 零改动证据。预报、读回失败均保留原状态、原因和已有尝试路径，评分缺项仍占计划名额。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_expand_time_report --root $root --cache tmp/bridge_expand/times/report --output "$base/report" --cpu $cpu --reference-sha $ref
```

各预报目录的 run.json 和 complete.json 绑定版本、源码指纹、输入、fit、weight、时窗、两入口尝试、计时及结果。报告另封存 run.json、complete.json 和下列 TSV。表中状态 readback_failed 表示独立复核未通过，verification_failed 表示原执行中的复核失败。后一种状态即使后续读回恢复也保留原失败记录。

- BRIDGE_EXPAND_TIMES_SITES.tsv 保留 16 个名额 × 两种子 × 两模型 × 两入口的完整结果格点，包括失败、参考和权重指纹、时窗、2010 年末库存与原始日值收据。
- BRIDGE_EXPAND_TIMES_PAIRS.tsv 按同站、同种子、同入口配对，给出两模型指标和差值。失败双方状态并列。
- BRIDGE_EXPAND_TIMES_SEEDS.tsv 分组、分种子给出计划、两模型成功、共同成功、完整性、下降站数及登记判据。在共同成功子集内计算可用均值，完整性不足时不达标。
- BRIDGE_EXPAND_TIMES_GROUPS.tsv 每个入口与站组分列两种子的完整数、达标数及两种子在同站均成功的交集均值。
- BRIDGE_EXPAND_TIMES_LOO.tsv 固定原种子和共同站集合依次剔除一站，记平均差、下降站数以及方向反转。
- BRIDGE_EXPAND_TIMES_RUNS.tsv 记录每个预报进程、各入口尝试的 CPU 秒、墙钟、峰值内存、文件数和字节、独立复核时间。完整的原编译与零改动核查收据在 JSON 中。

## 比较规则

T 和六分量仍用后 24 年各原物理量的归一化 RMSE。两类库存误差用 2010 年末混合值减物理值，原单位 t 干物质/ha。所有均值按站等权。同一站的两次种子不可当作两个独立位置。

added 组至少有四个获准站，每种子须在组内全站、两模型均完成，T 均值下降且严格过半站下降，末年 AGB、BGB 的平均绝差均不增加。transfer 的计划分母固定为四站，至少三站下降且其余门限相同。other_control 与 unavailable 单列可用量和失败。主要判据分别在严格入口实现，两种子须各自达标。有符号入口独立计算完全相同的判据。

报告 run.json 提供 eligibility.added 与 eligibility.transfer，各自含 strict、signed、strict_with_signed_support 三个布尔值。前两项分别要求该入口两种子都达标，最后一项同时要求两个入口。groups 数列保留四个站组各自的分母与结果。原八站及开发区判据由其他已登记评价入口提供，最后由 B15 总报告逐项合并。

当前验证仅为合成测试和静态检查，正式资料、权重与预报待本轮获准阶段实际接入。
