# B14b 通量反馈条件评价与读回

按[登记方案](BRIDGE_FLUX_TRAIN_PROTOCOL.md)，评价两个种子 43、71 的 aux 和 coupled 固定第 2,987 步权重。两组都从同种子 B13b linked 末步分叉，使用原 58 训练站、五臂及六年源时钟。前四年是拟合年份，后两年为主要同站开发窗。本次保留给定日初植株的条件，完整自主碳与独立空间检验须另行登记。

## 独立轨迹与入态

[评价脚本](bridge_flux_eval.py) 使用两种相互独立的逐日扫描。

- free 在每臂初日接收共同重启水分、根权、前步 h、前步 us 和零日记忆，其后水状态及记忆均来自该轨迹自身。天气和日初植株保持已给定。
- day 每日回给对应物理臂的日初节点含水率、根权、前步 h 和前步 us。只有该预测自己的日记忆在日间连续传递。

年首仅由原解码器重置根权，us 和 h 保留该入口已形成的前步值，记忆延续。逐臂核对初日与单日调用、日界和年界。六年内按实际节点的单行诊断形状独立复算每一步剖面，与模型输出比较正湿及满湿开关。用独立 NumPy 根系递推重建步末根、h、growth 和 us；步首 us 从实际当日入口和上一半小时步末递推结果构造。由其和有符号蒸腾提案独立复算 U*，逐值核对正、负及无取水开关、第一层恒零、全部 48 步、每日日首及每年年首。校验 U* 的全柱量等于门控后蒸腾，严格 `sum(us)>1e-8` 才有取水。连续量绝差不超过 10⁻⁸，复用 B13b 的首日及节点诊断控制时仍采用原 10⁻¹⁰ 绝差和严格开关。

从实际逐步库存和重建 U* 复算混合候选 C，校验原节点分数控制的上下界及全非正时保留 A 的分支。aux 的实际节点为 A，coupled 为 C。实际有效增量 Q实际=V新−V旧+U*，日内求和复核日末减当日实际入口的储水变化与取水之和。物理目标 Q 由认证的 [B14a](BRIDGE_FLUX_METHOD.md) 标签缓存 U 和原 B13a 相邻水文步末节点重建，首步用原重启。实际节点、us 以及对应臂的携带状态用于各臂独立计算；匹配臂只参与误差和响应统计。

## 保存与指标

每条成功的六年尝试保存两个紧凑原始证据包（NPZ）。水分包沿用 [B13b](BRIDGE_NODES_EVAL.md) 口径，包含 48 步供水、日末节点和根权、日界和记忆，以及全时段、前四年和后两年的节点、z、两湿度头、严格阈值、供水开关和分层响应统计。实际湿度头均取节点诊断。通量包另存逐日入、出 us 和逐层每日 Q*、Q实际、U* 的和，以及下列逐窗充分统计。逐半小时预测大数组在每臂评价和匹配响应计算完成后释放。

|变量|量纲及定义|
|---|---|
|`q_star`, `q_actual`|每层网络 Q 提案、实际 Q，均为 mm/步|
|`n_star`, `n_actual`|分别为各层 Q*、Q实际之和，mm/步|
|`u`, `u_total`|逐层有符号 U* 和全柱 U*，mm/步|
|`q_correction`|Q实际−Q*，mm/步|
|`candidate_correction`, `state_correction`|分别为候选 C 或实际节点相对 A 的库存差 w·Δmc，mm|

前六项分别以对应物理 Q、N、U 为目标，统计水平误差及四个参数扰动相对同站 base 的响应误差。后两种节点库存改动及实际 Q 对提案的偏离以零为诊断参照，用以识别状态提案、夹限与反馈引入的修正量。库存改动的日内和与累计值定义为逐步修正量的累加，实际土柱净库存变化可由储水指标和每日入口进一步计算。

通量报告同时给出逐层及全柱相应变量的步均有符号误差、MAE、RMSE、原值和预测值绝对幅度、每日和的 MAE/RMSE、窗口净累计误差、逐步累计及日累计最大绝差。窗口累计均由该窗口首步重新起算。`daily_cancellation` 为 1−Σ日|Σ步误差|/Σ步|误差|，`net_cancellation` 为 1−|Σ步误差|/Σ步|误差|，分母为零时留空。它们刻画时间上有符号误差抵消程度。层索引 1–11 保留源节点，层 0 表示独立全柱量。响应同样对日和与前缀误差单列上述统计。

另报原节点分数非正遮罩次数、活跃层候选夹限上下边界次数、全非正回退、全柱低残余、无供水、负蒸腾提案、负取水及原物理负取水、取水支持错次和正负翻转率。夹限按限幅前严格越界判断，已落在边界的候选不计入越界数。保留每层 g 的均值、极值、≤0.01 和 ≥0.99 比例及六格分布，区间边界为 0、0.1、0.25、0.5、0.75、0.9、1，最后一格含右边界。Q* 和门前蒸腾提案绝对幅度达到各自有界变换极限 99% 计为接近饱和。

[报告脚本](bridge_flux_report.py) 独立验证每个包的指纹、样本分母、原 Q/U 与参数响应原值、日和、累计误差可核对部分、us 日界、日末根权和节点诊断，并由每日库存差与每日 U 对 Q实际 日和重新核对。各层与全柱的同站响应先匹配 base，基准失败时仍保留其他臂的独立水平统计。全逐步候选和分摊复核在评价阶段完成并保存元素数、误差上界和严格门回执。

日末土柱储量 S=Σwᵢmcᵢ 另行报告水平与响应，单位 mm。逐层根支持率、错日及 free 的每个源年首次失根日按 B13b 原定义直接复用。主要供水 h 的误差也沿用 B13b 的下一半小时受光掩膜。水平每站五臂等权，响应每站四扰动等权，再按站等权。表内 `complete` 为该组五臂完整站，`common` 为同种子四组模式与入口组合共有的完整站。主配对另按两组自身交集并显示预定 58 站。

## 判据和运行入口

以晚两年 free 的受光供水为主要检验，coupled 对 aux、各自对同种子 B13b linked 和旧 M48 分别比较。两个种子均须 58 个共同完整站、水平与响应均值均下降且每项至少 30 站下降。零响应仅比较响应一项，同一门限。储水改善单列，coupled 比 aux 的两个种子均须完整 58 站且两项均值均下降。按登记方案，候选仅根据相对旧 M48 的供水稳定收益取得后续独立自主碳、算量与梯度检验资格，coupled 优先；零响应单独限制有效响应的科学结论。

全计划为 2,320 条六年轨迹。评价必须在 B14a 增量归档、B14b 标签及对应末步权重已封存后启动。报告还核对 B13b linked 的对应种子正式评价与原 M48 参照，失败原因及未完成分母随表保存。入口如下，`$b` 指向原研究输出目录 `bridge_644ca7bf`。实际 CPU 绑定和作业启动由协调者另行安排。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_flux_eval --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --output "$b/flux/trial/coupled/43" --mode coupled --seed 43 --cpu 21 --pilot
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_flux_eval --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --output "$b/flux/eval/coupled/43" --mode coupled --seed 43 --cpu 21
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_flux_report --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --output "$b/flux/report" --cpu 21
```

每个组运行记录 `run.json`、`complete.json`、站级 `site.json` 及成功尝试的两个证据包。计算与编译耗时、单日复核、节点复核、峰值内存、源与权重封存摘要均包含在回执。汇总文件统一前缀 `BRIDGE_FLUX_EVAL_`，包含 ATTEMPTS、CONTROLS、COVERAGE、LEVELS、LAYERS、RESPONSES、SITES（同时含 h 与 soil_end）、PAIRS、SHAPES、ROOT_HISTORY、FLUXES、FLUX_EVENTS。另保存逐臂水分明细、根史及形状明细、`flux_entries.tsv`、`flux_event_entries.tsv`。真实预测大数组保留在运行期间内存，原物理归档及已封存结果不写入。

## 合成验证

实现用 ORCJAX CPU21 单核双精度合成数据验证，[评价测试](../../tests/test_monthly_bridge_flux_eval.py)及[报告测试](../../tests/test_monthly_bridge_flux_report.py)共 6 项通过，pytest 耗时 27.82 秒，峰值私有内存 798.12 MiB，Ruff 检查通过。测试仅覆盖 free/day、源年首只重置根且保持既有 us、独立分摊及库存增量、物理相邻节点及严格无供水门、步/日累计误差、响应与日和读回、损坏包拒绝和双种子主判据。研究树图谱未覆盖本轮新增研究脚本，相关接口通过直接源码核对。实际六年预测及真实报告的开销和误差仍待正式运行核对。
