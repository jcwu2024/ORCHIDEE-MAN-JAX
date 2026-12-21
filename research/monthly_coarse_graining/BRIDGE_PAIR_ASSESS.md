# B10 原开发站、长期预报及三配置评分复用入口

[固定协议](BRIDGE_PAIR_PROTOCOL.md) · [原 B5 读回方法](BRIDGE_ASSESS.md) · [原时间外推协议](BATCH_PROTOCOL.md) · [三配置原代价及共同残差](RESPONSE_CHOICES_PLAN.md)

B10 的 `grouped`、`base`、`response`、`joint` 四种训练目标，各自种子 43、71。评估入口先调用 `bridge_pair_fit.verify_fit` 核对训练与检查点收据，再核实原 M48 同种子延长组第 1,450 步起点、B10 第 232 步、58 站的训练名单和时窗、网络、物理树及固定训练协议。读取原正常自主预测器 `seed_assess.predictors`，原严格、有符号入口及其日步碳收支不变。

七个可用开发站及 229 原物理失败名额，六年三配置。48 年主站原八个，249 单列，083 原物理失败留名额。每份模型两个入口共 68 个预测名额，评分分别保留通过与失败。由 `window_review.check_validation`、`check_long` 原样读回各站物理参考、预报日值、终态、时钟、NPP、活体碳闭合和入口对比。失败原因及有效分母保留在各份封存报告。只有同一模型自身三个参数配置完整时，才进入 A、B、D 和三配置选择。单独成功的原参数值仍单列。

## 运行方法

固定研究树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`，ORCJAX CPU 双精度。各任务在已验证 B10 末步存在后执行。以一份模型为例，`$obj`、`$seed`、`$cpu` 由运行安排指定，所有目标目录须新建。

```powershell
$root="E:/ORCHIDEE-MAN-JAX"
$b="$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/pair"
$cache="tmp/bridge_traces/cache"
$obj="grouped"
$seed=43
$cpu=22
$fit="$b/fit/$obj/$seed"
$out="$b/assess/$obj/$seed"
foreach($kind in @("validation", "long")) {
    conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_pair_assess --root $root --cache $cache --fit $fit --output "$out/$kind" --kind $kind --cpu $cpu
    if ($LASTEXITCODE -ne 0) { throw "$kind failed" }
}
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_pair_assess_summary --root $root --cache $cache --validation "$out/validation" --long "$out/long" --output "$out/summary" --cpu $cpu
```

每份单独的汇总保存原评分完整小表与读回成功数，`run.json` 和 `complete.json` 封存预测报告、实际权重、原起点、版本、固定协议及所有小表哈希。单份汇总重新读取全部原日值及终态，使用从已验证训练账本提取的最大活体碳残差记录训练期闭合。原历史 M48 的日值由最终配对汇总一次性复核。只对已有预测执行读回时，可单独调用汇总入口并给出新目标目录。

按上述路径完成需要的模型后，运行：

```powershell
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_pair_summary --root $root --cache $cache --output "$b/assess_summary" --cpu 22
```

可传入 `--objectives joint` 仅取主检验和其必要的 `grouped` 比较，省略时读取全部四组。两种子对应的单份汇总都必须封存。程序在配对前重新核对报告和训练权重摘要。原历史 M48 的开发和长期数据从历史报告逐轨迹完成原读回门限，两个种子各读一次。B10 已完成的单份评分表逐份核对 SHA-256 及原报告摘要。

## 配对判据及输出

每种子、每入口分别比较四种目标和同种子旧 M48。对 `base/response/joint` 再与同种子 `grouped` 配对。每项指标原分母为开发七站、长期八主站。保留站内配对和缺失状态。两个种子汇总时，同站每侧均需两个种子成功，然后站等权取均值。原单种子判据使用七站完整、A 与 B 不增加、D 均值减少且至少四站减少，以及八站完整、后 24 年 T 减少且至少五站减少、末年 AGB 和 BGB MAE 各不增加。真参数误调在原七站共同完整下不增加。

`joint` 对历史及 `grouped` 两个参照均需两种子、严格和有符号各自达到完整门限才记为主检验通过。各组的分项及两参照分别报告。其余三个组用于训练效应的比较。全部四组齐全时另列完整站的 `joint − base − response + grouped` 交互，按种子及双种子完整同站均值描述。

最终可移植 TSV 的命名为 `BRIDGE_PAIR_ASSESS_*.tsv`。主要小表如下：

- `OVERVIEW`、`DEVELOPMENT`、`ENDPOINTS`、`ATTEMPTS` 保存各模型绝对分数、失败和附加站。原物理失败按规划名额计数。
- `PAIRS`、`SITES` 保存两个比较参照、逐种子及双种子站均、共同分母、方向和去一站结果。
- `GATES`、`ELIGIBILITY`、`PRIMARY` 分别记录逐种子入口门限、两种子完整比较，以及 joint 对两个参照的主结论。仅选择部分目标时没有 joint 则无 PRIMARY 表。
- `CHOICES`、`DECISIONS` 保存 163、321、其他五站及全七站的原参/改参三类目标，原代价和共同残差方法，以及实际物理前三年、后三年代价变化。每个比较都有原八站三目标的失败名额。原各模型的备选代价细节另存 `TERMS`、`RAW_CHOICES`。
- `FORECAST`、`WINDOWS`、`ANNUAL` 留分量、时间窗和年值。 `WORK` 记录训练报告及两类预测的版本、耗时和峰值。全部四组时另存 `INTERACTION` 和 `INTERACTION_MEANS`。

全八份模型均完成评估时，原模型单份绝对结果共有十个种子/模型组合（含两份历史），680 个严格/有符号名额。对历史四种比较、对 grouped 三种比较分别保留两种子、两入口，产生 28 个逐种子门限、252 个指标配对统计与 1,890 个站级配对记录。主检验只使用既有开发及原长期参考。原长站属于训练地点的时间外推，三配置是已验证离散备选下的参数选择诊断。训练站 58 站的前六年过程与碳结果另行评估。

## 开始预报前的核查

代码实现时研究树起点为 `f231034256ccaeb85490f442b6a549b99b6cb3a8`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。B10 原训练协议 SHA-256 `454f46e4dea451d60706d7f0dbc017c7e04f98f51606d375780b36b4a15e4793` 核对通过。

ORCJAX 固定 CPU22 下 16 个合成回归通过（峰值工作集 156.30 MiB），涉及 B10 八种末步身份、同种子原起点、训练时窗、五条轨迹检查、原失败分母、两参照门限、原参误调后果、双种子缺失支持和四条件交互。Ruff 检查和格式核对通过。pytest 停用缓存插件后提示项目 `cache_dir` 配置项未知。
