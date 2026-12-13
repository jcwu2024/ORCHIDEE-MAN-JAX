# 主分支与研究工作流入口

## 新对话从这里开始 · 2026-12-13

`main` 已可作为 PFT14 红树林后续研发的 **CPU 对照基准**。生产代码固定在
`29a2b31647623cdfbad0cc15b16e6e4370aed0d5`。交接提交补充文档和复算工具，
沿用该版本的 `jax_orchidee/`。旧研究分支保留了历史实现和经验，尚未同步这批修正。

| 研究问题 | 已验证的范围 | 使用时的限制 |
| --- | --- | --- |
| 能否复现论文的长期前向结果？ | `6a006d79`（C108）在 669 站各跑完 1961–2010 年。598 站直接达标。71 个超限站中，185 和 305 已通过受控实验确认浮点差异经阈值放大，69 站仍待查。 | 归因不改变原始通过数。后续跨年运行器及求导修正没有重跑全体 669 站。[超限复核方法](source_audits/pft14_exceedance_review.md) |
| 全年参数变化如何影响四个指标？ | `29a2b316` 在 359 站完成 1963 全年正向求导，得到四参数对 GPP、NPP、AGB、BGB 的 16 个导数。 | 同版重跑了 `vcmax25` 和 `alloc_min` 各一对普通扰动。前者在最细步长的四项相对差为 0.267%–0.517%。其余差分保留原版本标记。 |
| 能否反向求导并更新参数？ | 359 站实测跨年三日通量和两日生物量反传。另用 359、109、185 三站的两日正向导数检验共享参数，72 项分站比较和 6 项总体比较通过，一次更新使合成损失下降 58.57%。 | 三站试验固定各自窗前状态。全年反传、全球参数同化和真实观测拟合的效果尚待验证。 |

### 在仓库根目录复算

以下 PowerShell 命令只读两份随 Git 保存的数表，使用 Python 3.10 及以上的标准库。
可核对已保存日量的年均导数、普通中心差分和三站共享损失，无需计算节点。

```powershell
git rev-parse HEAD:jax_orchidee
$check = conda run -n ORCJAX python -B docs/source_audits/pft14_gradient_cpu_readback.py | ConvertFrom-Json
$check.production_commit
$check.annual.same_source_comparison.Count
$check.shared.total | ConvertTo-Json
```

交接时 `jax_orchidee` 的 Git 树为 `6219279e75803ed1d36847771e56e18689a55001`。
脚本输出的版本来自数表。预计有 16 个年均导数，三站总损失约由 13.31548 降至
5.51714。`finite_differences` 为空表示该参数没有同版本的普通扰动对照。

写论文时先读[参数梯度验证方法](source_audits/pft14_gradient_validation.md)。
重新积分时按[补充记录](source_audits/pft14_gradient_validation_evidence.md)查各试验的原命令、
输入和清单。完整积分依赖本地气象、配置和年末状态。
`outputs/reviews/` 下的[前向交付复核](../outputs/reviews/main-physics-20261211/main-model-delivery-check/README.md)
和[梯度交付原件](../outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/README.md)
留在本机，单独克隆 Git 可完成上述数表复算。

### 下一项研究建议

优先评估 GPU 运行方案。先核对研究分支与本页生产版本的差异，复用历史调度经验。
首个对照可选 359 站，从实际 1962 年末 `k35040` 接续至 1963 年末 `k52560`，
固定气象、参数、双精度和七日块，比较逐日通量、年末状态、四项年值及参数导数。
再分别报告首次编译、热运行、峰值显存和每点年成本。月尺度混合模型与观测同化可据此评估计算需求。

若从真实观测入手，US-Skr 的 AmeriFlux BASE-BADM v2-5 已在本地归档。
该包有净生态系统交换量（NEE），缺少可直接配对的日 GPP。拟合 GPP 前需核实独立分解产品
或明确呼吸分离方法。[观测字段、时钟和覆盖范围](../outputs/reviews/main-physics-20261212/us-skr-base-intake/intake.json)

## 工作树与历史资料

固定目录、阶段提交、资产与恢复步骤见[工作目录管理规范](WORKSPACE_MANAGEMENT.md)。
服务器使用规则见[部署说明](deployment-explore1000.md)。

共同代码的现有差异、验证证据和接入顺序见
[共享核心分支核查](source_audits/shared_core_branch_review.md)。
目标是一套共同物理过程，支持 CPU / GPU 运行方式及日尺度替代路线。
通用修复经核查后按独立提交进入 `main`，研究分支在阶段边界同步；
研究分支暂时存在差异，不意味着要长期维护不同的物理模型。

历史修复和分阶段的证据见[主线进度](source_audits/main_review_progress.md)
和[主分支物理过程检查](source_audits/main_physics_review.md)。

两个研究工作树已于 2026-12-10 收起。需要恢复某条线的旧聊天时，根据工作目录管理规范重建下表对应目录。主树保持可用。

| 用途 | 工作时的本机 cwd | 分支 |
| --- | --- | --- |
| Teacher / 管理 | `E:/ORCHIDEE-MAN-JAX` | `main` |
| 日尺度神经研究 | `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/daily-coarse-graining` | `research/daily-coarse-graining` |
| 全球物理吞吐 | `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput` | `research/global-throughput` |

日尺度从其五个当前入口读取：`docs/START_HERE.md`、`docs/NEXT_STEPS.md`、
`docs/CODE_MAP.md`、`docs/current-status.md`、`docs/DOCUMENT_STATUS.md`。
该分支的 `docs/RESEARCH_WORKFLOW.md` 汇集上述入口。按当前问题查阅对应的历史报告。

2026-09-26 的日尺度交接约定是原地更新这五份入口。先读前三份确定任务与代码范围，
用 `current-status.md` 核详细状态，按 `NEXT_STEPS.md` 操作。重启实验或重新讨论已接受
的架构前，核 `DOCUMENT_STATUS.md` 和具名合同。历史 `HANDOFF.md` 用于追溯具名实验或决定。
过时实验可连同专用脚本、配置和测试按既有授权成组退役。旧代码之间的相互导入不足以保留
整个系列，提取仍复用的实现，保留共享行为、已序列化数据准备类的名称与模块路径，以及
现行科学决定和证据。

制定或复验日尺度神经训练方法时，按当前具名合同使用历史训练决定与运行检查。
[日尺度神经训练规则](DAILY_NEURAL_TRAINING.md)

全球研究从其 `docs/research/global_throughput/README.md` 读取当前工作单，
按需要阅读 `EXECUTION_AUDIT.md`、`SERVER_BENCHMARK.md`、
`PRECISION_BOUNDARY.md`、`FROZEN_ARGUMENTS_ADMISSION.md`；
这些文件的责任与日尺度五入口不同，科学状态由该分支自己维护。
分支入口和相应合同给出证据、范围及授权边界。

每个聊天固定 cwd，编辑前核对 Git top-level、branch 和 Python import 路径。
已有聊天的 cwd 未被本轮维护修改；不要在根目录继续写研究分支的代码。
每个完整阶段审查并按明确路径提交，再普通 push；交接记录完整 SHA、dirty paths
和科学/资源停止边界。研究结果不自动合并 main，分支推送不授权新实验。
本地工作树链接依赖上述布局；其他 clone 应进入对应分支读取原相对路径。
