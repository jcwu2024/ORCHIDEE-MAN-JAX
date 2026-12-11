# 主分支与研究工作流入口

`main` 负责已接受的物理模型 / Teacher、通用运行能力和项目管理；
研究科学代码及状态留在各自分支。
本页是主分支导航，不复制日尺度历史或科学结论。
固定目录、阶段提交/同步、资产与恢复规范见
[WORKSPACE_MANAGEMENT.md](WORKSPACE_MANAGEMENT.md)；服务器入口见
[deployment-explore1000.md](deployment-explore1000.md)。

共同代码的现有差异、验证证据和接入顺序见
[共享核心分支核查](source_audits/shared_core_branch_review.md)。
目标是一套共同物理过程，支持 CPU / GPU 运行方式及日尺度替代路线。
通用修复经核查后按独立提交进入 `main`，研究分支在阶段边界同步；
研究分支暂时存在差异，不意味着要长期维护不同的物理模型。

主分支物理过程的既有验证、待查事项和当前检查结论见
[主分支物理过程检查](source_audits/main_physics_review.md)。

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
