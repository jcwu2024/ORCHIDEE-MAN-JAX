# B11d 已有开发站及长期复验入口（备用）

[B11 条件评价协议](BRIDGE_CONDUCTANCE_PROTOCOL.md) · [B11d 自主接入协议](BRIDGE_CONDUCTANCE_LIVE_PROTOCOL.md) · [原 B5 评估](BRIDGE_ASSESS.md)

`bridge_conductance_transfer` 在打开开发或长期案例之前，调用 `bridge_conductance_guard.ready` 核查指定的 B11c 汇总 SHA-256、原两过程资格、同种子 `joint` 末步、原 M48 延长权重和两种子已封存输入控制。只有由原协议获准的供水（h）或比湿（dq）修正进入完整模型。核对实际修正开关、原 34,512 个权重和新增 19,371 个权重，总计 53,883 个权重。各预测记录完整封存所用资格、权重和控制证明。

预测和评分沿用原 B5 的七个开发站三种参数配置和八个长期主站。229、083 的原物理失败保留名额，249 单列。严格入口、有符号入口各自保留原日碳门限、失败原因及有效分母。每份模型两入口合计 68 个规划名额，包含 48 个开发和 20 个长期名额。预测器为 `bridge_conductance_predict.predictors`，原 B5 逐轨迹读回及评分入口保持原方式。新增完整终态的 104 维 packed memory 逐份按文件 SHA-256 读回验证形状、双精度与有限性，保留两个预测支路跨段的全部状态。

## 调用方法

固定研究树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`，本机 ORCJAX CPU 双精度。B11c 汇总、实际选中过程及两种子数值控制都按协议通过后，才执行下述正式预测。各输出目录须尚未存在。

```powershell
$root="E:/ORCHIDEE-MAN-JAX"
$b="$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/conductance"
$cache="tmp/bridge_traces/cache"
$gate=(Get-FileHash -LiteralPath "$b/report/run.json" -Algorithm SHA256).Hash.ToLowerInvariant()
$seed=43
$cpu=0
foreach($kind in @("validation","long")) {
    conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_conductance_transfer --root $root --output "$b/transfer/$kind/$seed" --cache $cache --cpu $cpu --seed $seed --kind $kind --gate-sha $gate
    if($LASTEXITCODE -ne 0){throw "$kind failed"}
}
```

对种子 71 同法运行（正式 CPU 由任务安排确定）。两种子均有完整预测报告后，可调用独立读回汇总：

```powershell
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_conductance_transfer_summary --root $root --output "$b/transfer_summary" --cache $cache --cpu 0 --gate-sha $gate
```

汇总对两组的新日值、终态、物理参考、时钟、NPP、活体碳闭合与原评分完成原读回门限，再依原报告复核两种子历史 M48。全部四份预测报告和输入证明重新绑定。旧模型标记为 `historical`，通过资格接入的联合修正标记为 `joint`。只同种子、同入口和同站做比较。另报双种子完整站内均值及等权站均。

新表前缀 `BRIDGE_CONDUCTANCE_TRANSFER_`，与 B11c 的条件评价小表区别开。汇总封存 `run.json`、`complete.json` 和小表 SHA-256。

- `ARCHITECTURE` 分列原 M48、附加修正参数数及供水和比湿修正开关、头权重报告指纹。
- `OVERVIEW`、`ATTEMPTS`、`DEVELOPMENT`、`ENDPOINTS` 逐模型保存成功、失败与误差，长期分别留八主站和 249。
- `PAIRS`、`SITES` 逐种子及双种子完整配对，保留每项原分母、方向及去一站。
- `CHOICES`、`DECISIONS` 保存真参数和两组改参目标、163、321、其他五站及全七站的原代价和共同残差，以及实际物理前三年与后三年回代后果。备选代价及其分解见 `TERMS`。每种子、每入口均保留失败，配对比较计划包含 96 个站目标入口记录。
- `GATES`、`ELIGIBILITY` 使用原七站及八主站条件。主判据要求种子 43、71 各自开发与长期完整达标、两库 MAE 不增、真参数误调不增，严格及有符号均通过。
- `FORECAST`、`WINDOWS`、`ANNUAL` 保留原六量误差分量和时间窗及年值。 `WORK` 记录原主干训练和历史、新预测的报告及耗时。B11b 头训练、B11d 控制及训练域过程和导度诊断的成本、首遍和最终导度范围由相应报告记录。

## 合成核查

研究树核查起点 `cac85c465b8641b01cc2f6dc7f0ad4d4be04acde`。B11d 协议 SHA-256 `e6ffc4f7d8c41dad0a8d859137b544e4f0ea31ed15b3ac07986f0d55e48712aa`。在 CPU0 的 ORCJAX 单核双精度下，9 个合成测试通过（峰值工作集 154.38 MiB），涵盖资格绑定与修正开关、完整权重与控制证明、104 维终态、失败名额、正确的历史和联合组身份、逐种子两入口主判据。Ruff 检查及格式核对通过。pytest 停用缓存插件时提示未知 `cache_dir` 配置项。此阶段只进行了静态源码核对和合成测试，实际训练、开发及长期轨迹未打开，真实评价尚未运行。
