# D12 · 存储交接

[结果](SUCCESSION_RESULTS.md) · [恢复步骤](SUCCESSION_REPLAY.md) · [Git 索引](SUCCESSION_MANIFEST.json) · [本机证据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/succession_67abc5fd) · [N 盘说明](N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-succession-67abc5fd/README.md)

## 可恢复范围

- 作业 17770537，实际执行提交 `64bab151cfda74de488d7274cdedeb34c8aa968c`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。集群登记只追加本次完成记录，保留旧登记与共享 Git 对象关系。[只读核验](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/succession_67abc5fd/logs/pre-completion.log) · [登记读回](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/succession_67abc5fd/logs/registered-completion.log)
- 固定评分 `4bfc76b054d50e088d74f43f0b56f7ad620168f3567efa93e7a39b37ac77a867`，交付索引 `10a2fbdac5a50c10bb5916967597db693ac2f2afe553a93058db5639594dcd45`。索引给出 13 个模型、360 组统计、34 份去重后站表、10 组归档摘要、8 组新增权重与 Adam 恢复信息。实际评过 68 个开发站的两种入口，缺气象站保留在分母，未调用模型。
- N 盘按 preflight、八组端点、results 分包。10 组含 3,714 个 tar 文件成员，与各自清单逐项核对。加上成员摘要、Git bundle 与组清单共 31 个文件、2,195,286,301 字节，不含说明、恢复索引和 support.zip。预检包保留 P 末步和真实的跨进程续跑练习，8 个端点保留全部 728 批、逐批权重与优化器、检查点签收、失败站及评价输出。results 保留评分、调度和子进程日志。父权重、输入摘要、随机站序、末批与 17 个退出状态都已核查。
- support.zip 收录复核脚本、日志、收据、可读结果、交互页及图表。归档恢复仅做签收重建、独立解包、读取参数与优化器状态、对照摘要，不声称用 N 盘副本重新训练过。启动新任务还需同一教师、归一化、父链、物理环境、换行设置和资源授权。详见[归档恢复索引](N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-succession-67abc5fd/recovery.json)。
- [D11 归档](N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-canopy-7fac24de/README.md)继续供给 111 个数据文件（29,392,974,718 字节）、控制材料及 F1。沿用 D10 的 J 端点和原归一化。未再上传或打包这些数据。原预训练和开发划分继续保护。

## 服务器保留与候选

[现场快照](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/succession_67abc5fd/logs/storage-final.log)为服务器 2026-12-29 02:31:10 UTC。仅计本次三个专属根目录，路径均相对 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime`。按设备与 inode 去重，分配字节使用 512 × st_blocks，含目录。表内无嵌套重复。未把 D11、镜像、共享依赖和其他线程的材料算入。

| 相对位置 | inode | 分配字节 | 处理 |
|---|---:|---:|---|
| worktrees/hybrid-succession-67abc5fd | 3,730 | 114,155,520 | 登记执行树。保留 Git alternates、attributes 及当前执行版本 |
| transfer/hybrid-succession-67abc5fd | 29 | 33,439,744 | 登记、启动、依赖和历史备份，继续保护 |
| outputs/research/hybrid-succession-67abc5fd 目录自身 | 1 | 4,096 | 当前根目录 |
| 同上 run-01 | 4,216 | 2,150,879,232 | 正式结果、有效检查点与失败记录，继续在线 |
| 同上 check-01 和 check-01.log | 109 | 22,233,088 | 已核归档。将来仅在不再依赖原路径、保留签收和复原条件后可评估 |
| 同上 jit | 19 | 16,584,704 | 冷编译缓存，后续确认无用户和依赖时可先评估 |
| 合计 | 8,104 | 2,337,296,384 | 本轮实际释放 0 |

本次没有清退任何服务器材料。原路径的预检签收仍由启动器引用，不能将其按已无依赖计算。可优先讨论的缓存上限为 19 个 inode、16,584,704 字节。若将来调整收尾方式，优先保留每轮末步、可恢复游标、完整签收链和失败现场。已完成阶段的中间状态按批封包并独立恢复核对后，需另行决定是否迁出。禁止从这次归档推断所有上游材料均可离线删除。
