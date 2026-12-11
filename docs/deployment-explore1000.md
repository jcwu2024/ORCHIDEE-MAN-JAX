# Explore1000 项目部署入口

本页是 `main` 的共享管理入口，记录部署流程及用户已批准的运行范围。
项目服务端统一入口为
`/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/deployment/README.md`；
其 `registry.json` 登记开发分支镜像、实际执行 checkout、source overlays、数据、
结果、环境和共享 Git 对象依赖。服务器维护副本可在本地
[部署 README](../outputs/maintenance/20261010/server/README.md) 和
[registry](../outputs/maintenance/20261010/server/registry.json) 核查；
副本属于一次验收证据，服务器现存登记才是后续部署状态。

## 版本同步与科学执行分离

统一 bare 分支镜像为
`/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/deployment/repository.git`。
先声明完整 commit SHA，核验 Git bundle 的 checksum、refs 和完整历史，再无 force
导入、读回 refs 并更新登记。镜像同步不改变实际执行目录，不需要为每次管理更新
新建代码副本。服务器 Git 1.8.3.1 没有 `git -C` / `git worktree`；使用部署 README
中的 `git --git-dir=...` 命令，不把本地现代 Git 工作树命令直接搬到服务器。

保留旧 execution checkouts、已批准 source overlays、成功 executables、科学数据、
结果、环境和 Git alternate 依赖。记录实际执行 SHA 与 overlay 身份，不用今天的
分支 HEAD 隐式替代历史运行源码。运行中或已排队的代码保持不变；需要新执行版本时
先按研究合同声明目录和版本。任何代码归档/回收都先检查依赖、活跃任务和可恢复档案。

## 两条研究线的完整合同

- 日尺度在 `research/daily-coarse-graining` 固定 cwd 阅读该分支的
  `docs/deployment-explore1000.md`、`docs/NEXT_STEPS.md` 和具名实验合同。
- 全球物理吞吐在 `research/global-throughput` 固定 cwd 阅读该分支的
  `docs/research/global_throughput/README.md`、同目录的 `SERVER_BENCHMARK.md`
  和研究入口指定的当前协议与执行账本。该分支沿用本页共享部署规则及自己的资源范围。

按需恢复已收起的工作树，也可用 `git show <branch>:<path>` 查阅分支中的跟踪文件。
[工作树与恢复](WORKSPACE_MANAGEMENT.md)

## 环境与权限

仅写 `/WORK/liwei_work/jcwu/`。全部项目 runtime 文件保持在
`/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime`；复用 canonical 环境
`/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_cpu`。GPU 环境
`/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_gpu` 构建并验收后使用。
`cln01`（`192.168.11.1`）和 `cln02`（`192.168.11.2`）用于连接、传输和调度。
按 2026-09-25 用户澄清，用现有 SSH 身份挑选当前更好用的入口，跳转和传输同走该入口。
缺少别名时可在当次调用指定 HostName。
计算在测试节点或 Slurm 分配的计算节点上执行。免费的小规模 CPU 检查使用 `test01`–`test04`，GPU 检查使用 `gln01`。
2026-11-28，用户已授权主线模型验收所需的同类小额短时 CPU 测试直接提交，随结果报告资源用量和费用。359 点的 `cnmix` 两年试跑是已批准的实例，申请 8 个 CPU、最多 1 小时，费用上限 0.40 元。其他付费作业仍须在提交前确认资源、时限、工作目录、命令和费用上限。
GitHub 不通时，走已验证的 Git bundle 流程，再对兼容的空闲检出执行
`git merge --ff-only`。进一步操作见 `explore1000-job-script` 技能。

## 付费 GPU 测量

按 2026-09-22 用户偏好，编译或性能探测前先查看调度占用和 CPU 负载，
在已批准额度内优先选空闲节点，条件允许时显式指定。单张空闲 GPU 不能代表整机空闲，
瞬时快照也不能代替节点预留或支持对旧作业争用的归因。作业启动时记录实际节点、
CPU 亲和性与分配、宿主负载和可见 GPU 进程。整节点独占和费用额度沿实际批准范围。

## 条目配额与归档

用户在 2026-09-13 指明，文件数超过 1,000 万后管理员不再扩展存储。生产扩展前
分别估算字节和文件、目录条目，从实账核对账户余量。跨训练复用带合并索引的多样本分片，
优先用容器文件内部的块，避免完整缓存按日、变量、采样窗或优化更新各建文件。
按 2026-09-22 约定，过时运行资产在确认依赖后归档。验证代码归档和恢复入口后再移除
松散检出，保留活跃和排队任务路径、共享 Git 对象、唯一 Teacher 数据和科学结果。
保留简明归档索引和还原方式，优先复用已声明的不可变检出。

## 历史 Fortran 与新追踪

仅在用户明确请求历史检查或新追踪时使用旧 qhcess/Cancon。所有 `zzhao` 路径只读，
新工作限定在 `/public/share/qhcess/qhcess2/User/jcwu`。使用 `shuguang-cancon` 技能。
