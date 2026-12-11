# Runtime 与共享资产

根 `runtime/` 保存本地传输资产和历史检出。日尺度和全球吞吐这两个具名工作树已于
2026-12-10 收起，分支和恢复资料仍在。旧聊天需要编辑时按原路径恢复对应工作树。
2026-12-11 的 `git worktree list` 还列有 `main-teacher-sync` 和两份 CPU48 历史检出，
它们共享主仓库的 Git 对象。

大型 data、reference、Fortran、Teacher 和历史输出有各自的来源。日尺度工作树的恢复清单
会重建指向共享资产的目录联接和文件硬链接。通过这些路径改写文件会影响其他使用者。
具体路径、恢复入口及保留原则见[工作目录管理](../docs/WORKSPACE_MANAGEMENT.md)。

服务器 runtime 独立位于 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime`，
统一入口为其 `deployment/README.md` / `registry.json` / `repository.git`。
服务端旧 execution checkout 和 overlay 不随开发镜像 refs 更新。
按[部署入口](../docs/deployment-explore1000.md)声明准确版本并验收，
没有本地↔服务器目录自动镜像或自动新建执行树。
