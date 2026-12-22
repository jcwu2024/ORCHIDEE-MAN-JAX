# B15 原开发站和原八个长期站评价入口

[固定 B15 协议](BRIDGE_EXPAND_PROTOCOL.md) · [原 B5 评价](BRIDGE_ASSESS.md) · [原三配置选择](RESPONSE_CHOICES_PLAN.md)

`bridge_expand_assess` 读取对应种子的 B15 `expand` 第 1,450 步并调用其原训练强校验。再次读取已封存的 `expand-reference`，绑定其摘要、12 个名额及全部状态。只有获准的新增站和原八站使用 24 年训练，其他原 58 站使用六年。每份训练总站臂年按 24,600 加获准新增站数 × 900 核对。原站点、五臂、两种子各自条件预训练末步、归一化、Adam 初值、学习率、分批时钟和样本日程须与同种子的原 M48 延长方案一致。新增获准不足四站时本扩展评价入口不启动。保留失败名额、固定 B1 比较组、新增站的独立长参考评价由相应专用入口处理。

预测复用 `seed_assess.predictors` 中的原严格和有符号入口。只打开原七个可用开发站及 229 原物理失败名额，原八个长期主站、083 原物理失败及 249 单列。每模型每种子两个入口合计 68 个预测名额。完整原始逐日及终态保持原碳收支和时钟门限。按原方式在两入口分别评分和保留全部失败。

## 运行与复核

固定研究树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`，本机 ORCJAX CPU 双精度。以下以一个已封存的种子为例，各新输出目录须尚未存在。

```powershell
$root="E:/ORCHIDEE-MAN-JAX"
$b="$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/expand"
$cache="tmp/bridge_traces/cache"
$seed=43
$cpu=19
foreach($kind in @("validation","long")) {
    conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_expand_assess --root $root --output "$b/assess/$kind/$seed" --cache $cache --cpu $cpu --seed $seed --kind $kind
    if($LASTEXITCODE -ne 0){throw "$kind failed"}
}
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_expand_readback --root $root --output "$b/assess/readback/$seed" --cache $cache --cpu $cpu --seed $seed
```

种子 71 同法。独立读回入口核对原 `window_review.check_validation`、`check_long` 门限，保存每种子全份原评分记录、实际预测报告、原参考、训练来源、扩展获准名册与小表摘要。随后汇总对旧历史 M48 各种子的档案也完成原逐轨迹核验，B15 每种子已封存的小表通过哈希、预测报告和训练收据复核后计入对照。

```powershell
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_expand_summary --root $root --output "$b/assess/summary" --cache $cache --cpu 19
```

旧方案标记为 `historical`，扩展组为 `expand`。最终小表名称前缀 `BRIDGE_EXPAND_ASSESS_`。汇总 `complete.json` 和 `run.json` 绑定训练、原预测、读回与数表的 SHA-256。

- `OVERVIEW`、`DEVELOPMENT`、`ENDPOINTS`、`ATTEMPTS` 含四个模型/种子组合的完整名额及失败（共 272 个规划名额），末年库存原值及有符号误差。
- `PAIRS`、`SITES` 逐种子及两种子同站等权统计 A、B、D、T、AGB 和 BGB 绝对误差，保留共同完整分母、去一站和站间方向。两种子同站每侧均完整才计其平均。
- `BIAS` 与 `BIAS_SITES` 另报两库有符号偏差和其变化，同种子配对及两种子同站完整等权，保留配对分母及去一站。末年非退步判据使用各站绝对误差。
- `CHOICES`、`DECISIONS` 分真实原参数、两组改参目标和 163、321、其他五站的原代价与共用残差方法，保留选择、失败以及物理前三年和后三年实际回代后果。候选代价及分解见 `TERMS`、`RAW_CHOICES`。共有 96 个规划站目标入口配对名额。
- `GATES`、`ELIGIBILITY` 分开给出每种子开发及原八长站门限。开发七站完整、A 与 B 不增、D 平均下降且至少四站下降、原参误调不增。原八长期站完整、未来 24 年 T 平均下降且至少五站下降，两项末年库存 MAE 不增。严格为主，有符号单列，分别核对两种子均通过的支持情况。汇总范围 `original_development_and_long8`，仅报告原开发和原八组，其余两个长期组与最终整体判定另行汇总。
- `FORECAST`、`WINDOWS`、`ANNUAL` 留六项分量、时窗、逐年数据，`WORK` 留训练及评估的报告、版本和计时。

## 当前核查

研究树起点 `681c08fb94908c9c8dd66b1bce2e222d86dd6741`，B15 协议 SHA-256 `bda4dd7d594b07163623368fb66603d3a59ef19a16e7ef5256ce281345af8a6e`。CPU19 ORCJAX 单核双精度 15 项合成测试通过（峰值工作集 155.74 MiB），包含动态获准时窗、原初始化与日程、原失败名额、评分收据、库存有符号偏差、逐种子及严格和有符号的分组门限。Ruff 检查及格式核对通过。pytest 停用缓存插件时提示未知 `cache_dir` 配置项。本阶段只进行了源码和合成测试，真实训练、预测及逐轨迹读回尚待执行。
