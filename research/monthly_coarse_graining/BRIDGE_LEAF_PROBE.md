# B24b 自主叶面积与分配方向预报

依据 [BRIDGE_LEAF_PROTOCOL.md](BRIDGE_LEAF_PROTOCOL.md)，使用 [B24a](BRIDGE_CANOPY_RESULTS.md) 原有 54 个名额及普通初态、气象、源钟、原参和分配下限 ±10% 配置。原 38 站组、新 8 站和原 7 站分列，原 219.0-109.0 上游失败保留。四份新增末步为 leaf/43、leaf/71、leaf_pair/43、leaf_pair/71。原 joint 的实际有符号 B24a 轨迹以及 B18 严格和有符号原始日量、检查点及失败收据全部复用。

## 执行

在研究工作树、ORCJAX 双精度本地 CPU 单逻辑核执行。原 B24a 和相应训练的末步收据须完整。各目录为新目录。

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_leaf_probe --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/leaf_probe" --cpu 21 --name leaf --seed 43 --output "$b/trials/leaf/leaf/43"
```

其余组合为 leaf/71、leaf_pair/43 和 leaf_pair/71，目录相应改变。每个配置从同一站原重启开始，自主连续运行 1963–1968。严格入口按原 1095 日段连续携带状态，有符号入口运行完整六年。移植的物理日推进和原 M48 保持原入口，由日初自身状态给出叶面积，记录该日末叶碳、实际半小时 GPP 与同化活动掩膜。预报结束不作叶面积替换或额外 C3 重放。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_leaf_report --kind report --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/leaf_probe" --cpu 21 --output "$b/trials/leaf/report"
```

同样也可用 `bridge_leaf_probe --kind report` 调用报告。报告不重新预测任何模型。由 B24a 的独立读回入口重验物理叶面积、GPP、层表及原 signed 档，并逐臂读回 B18 原 strict/signed 日量和末态，保留历史严格失败。旧 strict 成功档未单独记录日初 LAI，故旧 strict 的叶面积和错层指标保持空白，原参和响应 GPP 可直接由原 strict 日量计算。这些 strict 指标均单列，不进入 signed 主判断。

新增权重通过 `bridge_trials.accepted` 各自的原训练验证入口重新认证并封存其证明。独立读回验证各自主档案、首日实际 LAI、每日入口 LAI 与上一日末叶碳乘 0.0153、末态叶碳、源钟、半小时 GPP 与日量、活动掩膜及原严格日非负 GPP 条件。两入口都成功时比较完整逐日资料及末态，并记录逐字段误差与原零值和离散条件。某入口失败仍保留其失败原因。

## 指标及输出

沿用 B24a 各年、前三年、后三年及全六年计量。原参日初 LAI 的 MAE 和原表潜在叶层数错日率均按站等权，层数采用含等号的原 20 层下界。GPP 使用每年累计，原参年 MAE 为六个年绝差的平均，分配响应为原正臂年累计量减原负臂的完整差，再比较同年的物理差。假定零响应的年绝差按物理全差的绝对值计算。两端成功且原参失败时仍可计算分配响应。

主要判断由 training 的 38 个计划站、signed、full6 给出。leaf_pair 对 joint、leaf 对 joint、leaf_pair 对 leaf 分别比较。两个种子各自需要全部 38 站完整，日初 LAI MAE、错层日率、原参年 GPP MAE、分配方向年 GPP MAE 四项站均值分别下降且每项至少 20 站下降。两组未参与原分配单向拟合的站及旧物理失败另列。零响应基线单作同站配对比较。

报告文件前缀为 `BRIDGE_LEAF_PROBE_`。

- `ARMS.tsv` 为每臂逐站逐期 LAI、错层和 GPP 绝差。
- `STATIONS.tsv` 和 `SUMMARY.tsv` 为原参及分配响应四项误差、方向有符号量、零响应及完整计划与数值分母。
- `PAIR_SITES.tsv`、`PAIR_SUMMARY.tsv` 保留同站同种子同入口同窗配对、两方可用及共同站数、均值、中位数、极值站及改善数。
- `GATES.tsv` 和 `STABLE.tsv` 为两种子采用原 38 站四指标的预定主判断。
- `ATTEMPTS.tsv`、`FAILURES.tsv` 保留原 54 名额、三配置、两入口、失败原因、重叠验证、文件摘要及新增自主预报成本，旧 B24a 重放成本单列。
- 各目录 `run.json`、`complete.json` 封存训练权重、真实输入、源代码、实际自主预测及报告的数值和成本证明。报告记录物理数组摘要和各表的封存摘要。

CPU21 ORCJAX 双精度合成测试覆盖真实入口和末态 LAI 时钟、半小时汇总、原严格 GPP、双入口比较、缺失和零响应、原训练组四项门及年度全差。新模型实际结果尚待真实作业。
