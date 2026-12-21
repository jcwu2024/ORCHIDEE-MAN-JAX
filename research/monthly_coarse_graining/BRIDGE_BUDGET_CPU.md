# B12 本机 CPU 首步的逐值复现

研究树 `56548e8eb1b4c3c591c2d477cc8ae2cdca64bf6b` 上的小型对照。双精度单核，环境、训练数据和物理树同[登记方案](BRIDGE_BUDGET_PROTOCOL.md)。

## 触发原因

种子 71 的 `closed` 从 CPU0 先导换到 CPU16，第一步对 Adam 状态、权重和训练统计的逐字节签名检查失败。尚未记入任何训练步。失败的两个原文件完整保存在 `budget/controls/failed-closed71-cpu16/`，转存前后哈希相同。其中 `failure.json` 与 `run.json` SHA-256 分别是 `0b7669ff7ee68401a866fe226047d1a45930231a329872c7d9b5b83eb80483d7` 与 `a27999c0270c0ef71e438c0e9aa7ae894adbbad7a545a4dea3bfeac7275d84a1`。失败尝试 24.65625 核秒。

## 分离检查

用 [bridge_budget_probe.py](bridge_budget_probe.py) 对相同初值、相同种子 71 首批、三种模式各重放两次。CPU1 和 CPU16 各启动两个独立进程，每个进程内部还逐模式重复一次。输入、初始化、顺序、训练来源、StableHLO 与编译后 HLO 文本哈希全部相同。同一核心的不同进程和同进程的各次更新逐字节一致。在 CPU1 上三种模式均逐字节复现 CPU0 先导。在 CPU16，三种模式的全部损失、约束指标和范数逐字节复现，权重与 Adam 状态有浮点末位差异。下表为 CPU1 与 CPU16 的差异，逐进程复核同样结论。

|模式|有差异的权重数|最大权重绝差|最大一阶矩绝差|最大二阶矩绝差|
|---|---:|---:|---:|---:|
|closed|19|1.39e−17|3.47e−18|8.47e−22|
|open|21|5.55e−17|1.52e−18|5.30e−22|
|penalty|25|2.50e−16|2.17e−18|1.28e−21|

在当前机器及此计算图上，改变绑定核心可稳定复现或消除该差异。未定位到底层使用哪条乘加或归约指令，也不外推到所有硬件或长期训练。将正式 B12 训练放在和先导同类的 CPU 核心上，保留首次更新的精确签名核验。原训练脚本、样本、梯度、判据与损失均不变。首步极小的差异不能保证跨过多次生态阈值之后仍然很小。

## 复算

按[复算约定](BRIDGE_REPRODUCE.md)设置单核环境。用模块 `research.monthly_coarse_graining.bridge_budget_probe`，传 `--root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu N --output <本组新目录>`。4 个目录均在 `budget/controls/` 下。拒绝覆盖。各目录含 3 份首步叶数组、收据与文件摘要。按同一 JAX 叶顺序，0–26 为权重，27 为计数，28–54 和 55–81 为两组矩，82 为训练统计。额外检查共 99.109375 核秒，未并入正常训练成本。

|目录|收据 SHA-256|
|---|---|
|step1|47893ece5e391b9d379b23afbd67775eb0a3af7a82af1ffd95584ae58ad81717|
|step1b|f0249067abe5b4634714bedc3b78bb85ee8547aaace9e720b207e42b960e9ba1|
|step16|0acf32d05189bd5be5f48dc34070afb707eff00603d74db080a13cb706e2e9cf|
|step16b|4b463ce73e38452d0c207a9778e40df47c3d775e1adb26f9b2d381789b8c0203|
