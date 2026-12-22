# B10 和 B18 补充检验　原八站的收益能否传给短记录站

在[事先固定的十六站](BRIDGE_TRANSFER_PROTOCOL.md)，历史 M48、[B10 joint](BRIDGE_PAIR_RESULTS.md) 和 [B18 rotate](BRIDGE_DIRECTION_RESULTS.md) 都只训练过 1963–1968 年。在原八站出现的收益没有稳定迁移到这两组站。它们和[加长到二十站](BRIDGE_EXPAND_RESULTS.md)共用气象、物理原参数和评价年份。后者额外见过其中十二站 1969–1986 年的标签，训练量有别。

## 后 24 年

自 1962 年末状态自主运行到 2010 年末。1987–2010 年的库存取年末 MAE，末年取 2010 年末绝差，单位 Mg 干物质 ha⁻¹。按站等权，先在站内平均种子 43、71 各自的误差。两个入口单列，严格入口保留所有缺失名额。

|站组|方案|逐年 AGB|逐年 BGB|末年 AGB|末年 BGB|
|---|---|---:|---:|---:|---:|
|十二站，严格 12/12|历史|5.208|2.128|10.734|4.010|
||joint|4.765|1.859|10.083|3.718|
||rotate|4.774|1.883|10.147|3.769|
|四站，严格交集 3/4|历史|3.731|1.163|12.598|3.600|
||joint|5.616|1.807|17.972|5.641|
||rotate|5.293|1.680|16.397|4.907|
|四站，有符号 4/4|历史|5.760|2.062|13.687|4.198|
||joint|6.721|2.341|17.149|5.506|
||rotate|6.351|2.196|15.712|4.872|

1. 十二站的 joint 相对历史，种子 43 逐年两库均值上升，分别 4、3 站改善。71 则均下降，各 10 站改善。后 24 年的年累计 GPP、NPP 平均绝差从 106.24、64.53 变为 104.40、61.28 g C m⁻² yr⁻¹。四站的有符号结果两次地上、地下逐年均值都上升。[种子与分母](BRIDGE_TRANSFER_JOINT_GATES.tsv) · [通量、偏差和 T](BRIDGE_TRANSFER_JOINT_PAIRS.tsv)
2. 十二站的 rotate 相对 joint，43 分别 4、4 站改善，71 分别 4、3 站改善，均不及半数。年累计 GPP、NPP 为 105.08、61.66。另四站 43 的有符号结果四站均有改善，71 各仅两站改善。[种子与分母](BRIDGE_TRANSFER_ROTATE_GATES.tsv) · [通量、偏差和 T](BRIDGE_TRANSFER_ROTATE_PAIRS.tsv)
3. 这些模型的 253.0-105.0 在种子 43 严格入口都失败。十二站[未稳定受益](BRIDGE_TRANSFER_JOINT_DECISIONS.tsv)，四站[严格入口不完整](BRIDGE_TRANSFER_ROTATE_DECISIONS.tsv)。有符号入口提供补充信息，不替补失败。不能由任一组推断空间独立或时空联合外推。

## 复核

[十六站预测及逐年读回](BRIDGE_TRIAL_TRANSFER.md)只补 joint 和 rotate，历史直接读取 B15b。两次[配对](BRIDGE_TRIAL_COMPARE.md)各核对物理身份、原参数、48 个年钟及年度参考，对每个变量、站、种子、入口给出配对、缺失和逐一去站结果。另从两份 TRAJECTORIES 重算 336 个后窗配对的绝差、偏差、末年和下降站数，与报表一致。原配对目录的小表只改文件名，内容逐字节保留。

ORCJAX 本机 CPU 双精度。四份预报和独立读回合计 1223.52 核秒，两份配对汇总 180.98 核秒。目录 `bridge_644ca7bf/trials`，各模型天序列在 `模型/transfer/种子`。完整配对 run.json 摘要如下。

- joint_vs_historical　`8d4a4d4a27253de40c3f39962847b0a05c845d71ed9ff029b9cf88eca2105c0c`
- rotate_vs_joint　`d15baaf81af02a34ef0fd0b5931eabcbcc3a4cb1996f7e15ebcf8e8b4524a966`
