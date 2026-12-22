# B23 二十个未见新浓度训练站的响应预报与独立读回

按 [BRIDGE_ENRICH_PROTOCOL.md](BRIDGE_ENRICH_PROTOCOL.md) 固定方案，诊断原八个 24 年长站及其余十二个六年短站，两组均已有普通浓度训练暴露。新浓度标签从未进入两组权重拟合。全部二十站保留原名额，报告分组不混合。

## 运行

在研究工作树、ORCJAX、本机双精度单逻辑核执行。先封存并独立验证原物理教师资料，joint 可先做，enrich 需相应末步训练完成。

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_enrich_response --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/enrich_response" --cpu 21 --output "$b/enrich/response/joint/43" --kind joint --seed 43
```

四组为 joint/43、joint/71、enrich/43、enrich/71，各使用 232 步。每站原参、相同重启、气象、源钟、ARJV，分别从初态独立自主推演 1963–1968 年。只改变实际空气 CO₂ 的全部半小时年度原值倍数 1.00、1.10、1.20。严格和有符号入口都执行全部三浓度名额，预测完成后再读相应物理目标。气象输入中唯一允许变化的字段为 `days.air.ccanopy`，三个实际浓度年度值及数组摘要、所有原参数和 ARJV 均封存。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_enrich_response_report --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/enrich_response" --cpu 21 --output "$b/enrich/response/report"
```

各输出目录须新建。独立读回重新验证名册、教师的物理身份、原始浓度与补充浓度标签、权重及训练来源。每站教师目标只读取一次，四份预报逐臂从原存档验证时钟、碳闭合、末态、严格和有符号入口重叠、所用浓度和年度得分。保留失败原因和成本，各模型 `run.json`、`complete.json` 封存预报收据。

## 年度指标和判断

GPP、NPP、维持呼吸、生长呼吸用每年累计的 g C m⁻² yr⁻¹，AGB、BGB 用各年末 Mg dry matter ha⁻¹。六碳量分别列绝对量、误差、响应及零响应误差。物理响应为新浓度年度量减同站原浓度年度量，模型响应为该模型对应两浓度年度量的差。主响应误差为上述差值之差的绝对值在六年内平均，每站等权。对原物理和模型响应另报年度有符号量、响应偏差和 RMSE。零响应误差等于物理响应绝对值。

使用 B16 有效方向的 1% 约定，阈值为物理原浓度六年度量的 RMS 与原单位下尺度下限较大值的 1%。流量下限换算为年度累计值，存量保持原单位。逐年原响应过阈值时标记有效，并保留预测同号、反号、预测零及物理响应幅度太小的结果。主 MAE 及门限使用所有年度响应。

物理教师部分成功时保留已独立验证的浓度标签，另一浓度失败不替补。若原浓度零改动对照未通过，可读数据和原始数值诊断仍保留，但该站响应收益的完整性门不得通过。模型原浓度失败时，即使高浓度成功仍保留该高浓度绝对误差，模型响应保持缺失。

各组、种子、入口和浓度幅度分别判断。enrich 对同种子 joint 的 GPP 和 NPP 响应 MAE 均须下降，两量各自过半站下降，原长组 8 站完整且至少 5 站下降，短组 12 站完整且至少 7 站下降。严格和有符号入口两种子均须支持，1.20 C 为主幅度，1.10 C 单列。joint、enrich 对假定零响应分别作同站诊断。该结果只支持训练域的受控浓度响应解释，长期主问题另有固定试验。

## 文件

报告文件前缀为 `BRIDGE_ENRICH_RESPONSE_`。

- `ANNUAL.tsv` 保留 17,280 个计划年、配置、碳量行，含绝对量、有符号误差及绝差、物理与预测响应、响应误差、零响应和方向判据。
- `STATIONS.tsv` 保留 2,880 个逐站六年指标行，MAE、偏差、RMSE 及方向计数均保留。
- `ATTEMPTS.tsv` 保留 480 个计划模式、站、浓度和入口的状态、成本、原物理目标及逐日和末态摘要、负 GPP 日数及两入口重叠证据。
- `SUMMARY.tsv` 站间等权汇总，分物理可用、已核验、模型可用、响应可用及通过原浓度控制的分母。
- `PAIR_SITES.tsv` 与 `PAIR_SUMMARY.tsv` 同站同种子比较绝对及响应 MAE，零响应单列，保留双方可用、共同数值、核验完整、改善、变差和持平的站数。
- `GATES.tsv` 逐种子和入口列 GPP、NPP 两个预定门，`STABLE.tsv` 汇总两种子及两入口的一致判断。

独立读回报告的 `run.json`、`complete.json` 封存每个输入、权重、物理数组及各 TSV 的摘要和行数。合成测试覆盖教师 CO₂ 唯一变量变化、配对训练归属、年度量与响应、原浓度失败、物理标签部分缺失、原浓度控制失败、原始逐日和末态读回、固定分母与稳定门。
