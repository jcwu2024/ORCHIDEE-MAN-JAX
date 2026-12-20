# 第一轮教师扩充的执行与读回

本次只使用 [SCALING_CANDIDATES.tsv](SCALING_CANDIDATES.tsv) 中新增候选的第 1–31 位。
021.0-111.0 是原有训练站点的零改变对照，不计入新增名额。
先完成该站原配置与四个普通扰动的对照，再按表中顺序完成第 1–4 位，并核对先导收据。
其余第 5–31 位需要在先导收据通过核验后单独运行。

## 运行边界

- 物理树固定为 `6219279e75803ed1d36847771e56e18689a55001`，从 C108 1962 年末重启，源时钟 35040。
- 1963–1968 年各 365 天，每天 48 个源步长，固定气象、初态和 ARJV。
- 五条轨迹分别采用 base、vc90、vc110、slow_minus、slow_plus，沿用原标签脚本的四参数顺序与普通扰动。
- 在 ORCJAX 本地 Windows 环境的逻辑 CPU 6 上单进程、单线程运行。每站的历史恢复、气象和数值包准备、物理标签依次由独立子进程完成。
- 所有新结果位于 `E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/scaling_round1_3fed736e/expansion/`。

工作树为 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`。正式命令如下。

```powershell
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.expand_teacher --root E:/ORCHIDEE-MAN-JAX --mode pilot
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.expand_teacher --root E:/ORCHIDEE-MAN-JAX --mode expand
```

重复同一命令继续未完成的站点。每站最多两个编号的尝试。技术中断保留原尝试的文件、日志和可恢复计费记录后，在同一站同一输入重新尝试。物理失败和适用域剔除保留完整名单及原因。仅五条轨迹均通过原校验的站点可纳入后续配对训练。先导若仍有技术失败，扩充命令拒绝开始，等待先导问题查清。

## 校验

1. 按原静态清单的训练块、旧划分及早期排除整块重新推导候选，核对原完整文件与第二轮确认清单的 SHA-256，以及候选表全部 86 行的排序、块号和分批值。确认集合只使用空间划分元数据。
2. 复用 [compact_archive.admit](compact_archive.py) 和 [archive_panel.worker](archive_panel.py)，核对历史归档、检查点、时钟、静态支持、配置、气象摘要、参数及 ARJV。保留原数值包格式。原静态清单的脚本摘要为 `45e4293f3c25b0aceefceff5c7898a05729b0cc6750aa84d5e63bc2a662b6ee8`。当下代码的完整摘要另存于新清单，沿用原始划分清单内容并独立复算候选次序。
3. 复用 [panel_labels.label_site](panel_labels.py) 与 [daily_labels.simulate](daily_labels.py)，依次运行原有五组扰动。各组用原门限校验日有效性、活体碳闭合与水热收支、源时钟、活动标记、零光合日、数值范围和训练标签读回。021.0-111.0 另运行原公开 compact_run 的基线读出核验。
4. 021.0-111.0 重新生成的初态与气象逐字段核对形状、数据类型和完全相等的数值。五组物理标签沿用原公开基线控制的 1e-8 绝对误差界，所有整数、布尔掩膜及零光合掩膜完全一致，并逐项核对审计指标。各个数组报告新旧 SHA-256 与最大绝对差。

## 输出结构和下轮使用

根目录 `selection.json` 以 `selection-complete.json` 的 SHA-256 封存，包含固定输入、块号、原始归档来源及代码摘要。
各站有 `sites/<site>/attempt-01/` 等尝试目录，包含原格式的 `bundles`、`cases`、`weather`、`labels`、三类原格式收据以及日志和测量单。
`attempt.json` 核对目录内载荷每个文件的相对路径、字节数与 SHA-256。其封存摘要不参与自身的载荷计数。
最终每站的 `site.json` 引用各尝试的封存摘要。通过站包含相对于扩充根目录的 `case`、`labels` 路径及五组摘要。
`pilot.json` 和 `expansion.json` 分别汇总 4 和 31 个新增名额的状态、收据与费用，控制站另有自身 `site.json` 和 `control-comparison.json`。

下轮构建独立训练清单时，可调用 `expand_teacher.load_sealed(panel, "selection")`，再针对其中各行调用
`expand_teacher.validate_site(panel, row, selection_sha)` 完整核对每站封存收据及实际文件。
只使用其中状态为 admitted 的站的相对路径，将普通数值包交给 `compact_package.load`，标签交给 `daily_fit.labels`。
原来训练清单及其读取器仍按原规则使用；新收据有单独的清单版本。

费用包括每站各步骤的进程 CPU 秒、墙钟秒、峰值工作集 MiB、载荷文件字节及条目数。中断无法恢复的计费标为不完整，
不会假定少采计费等于全部成本；保留原日志。峰值按各阶段最大值汇总，控制成本单列。
本目录也保留未通过站点的部分结果，存储统计包含这些载荷。
