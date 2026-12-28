# D11 · Hybrid 存储核查与实验收尾

2026-12-28。**只做核查，实际释放 0 个 inode、0 字节。** 按[维护清单](E:/ORCHIDEE-MAN-JAX/outputs/maintenance/explore1000-inodes-20261228/README.md)限定 Hybrid。[现场清单](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de/receipts/hybrid-inodes.json)取自 ibtest03 的 09:36 UTC 快照。下文路径均相对服务器项目的 `runtime/`。分配字节按设备和 inode 去重后累计 `512 × st_blocks`，包括目录。共享环境、镜像、输入和其他项目不计入拟释放量。

| 分组 | 现场范围 | inode | 分配字节 | 这一轮的处理 |
|---|---|---:|---:|---|
| 仍需在线 | D11 两个新执行目录及当时的演练输出 | 7,512 | 258,953,216 | 快照后新增，单独保护。另保留传输目录、执行环境、Git 镜像与输入 |
| 已可复现待确认 | D9 以前五个纯代码目录 | 15,262 | 487,780,352 | Git 源文件、换行和启动脚本已核，仍待独立恢复、依赖复核和批准 |
| 缺备份或有依赖 | D9 执行目录与 D9 输出 | 18,325 | 1,402,142,720 | 年度运行补丁、未决和失败记录、各级输入及恢复链全部保留 |

原快照 33,587 个 inode 共 1,889,923,072 分配字节。五个代码目录将来若能整目录移出且仅在已有索引中记录恢复方法，预计**净上限为 15,262 个 inode、487,780,352 字节**，约 465 MiB。若另留五个空目录和五份说明，还要扣 10 个 inode 和实测占用。代码回收主要减少小文件，对数百 GiB 的软配额超额帮助很小。其余两组拟释放量均为零。

## 五个目录的证据

[历史版本复核](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de/receipts/hybrid-historic-proof.json)列有完整 SHA、启动脚本、原始 bundle 和换行文件的摘要。已将现场 HEAD 与[旧部署登记](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/atlas_f5e254c1/remote/registry.d9-7.json)、Git 对象和实际文件逐项比对。六个历史执行提交均可追溯到 N 盘 D11 第一份完整历史包的祖先。离线包已通过 Git 校验，未在服务器另建检出或重跑旧实验。

| `worktrees/` 下的目录 | 实跑提交 | CRLF 文件数 | inode | 分配字节 | 复现时需保留的关系 |
|---|---|---:|---:|---:|---|
| `hybrid-batch-581e58bf` | `7df74b0b` | 2 | 2,101 | 57,683,968 | `batch_probe_cnall.sh` 在 transfer 内，字节与后续 `2810f5d2` 一致 |
| `hybrid-scale-e7c3f2b3` | `a9421809` | 5 | 3,069 | 104,095,744 | `scale_fit_cnall.sh` 和旧训练输入 |
| `hybrid-growth-a9103e80` | `f0e7e89f` | 5 | 3,326 | 108,261,376 | 本提交内的 `growth_node.sh`，保留 transfer 的 inputs |
| `hybrid-growth-3537f9ec` | `3537f9ec` | 5 | 3,331 | 108,314,624 | 使用这一版 `growth_node.sh`，复用前一版的 inputs |
| `hybrid-multisoil-a7917665` | `a7917665` | 2 | 3,435 | 109,424,640 | 单独核过 `multisoil_node.sh` 和 bundle |

- 旧六个检出均使用 `deployment/repository.git/objects`，登记中未见其他检出借用这六个目录的对象。逐文件比对没有发现未提交的内容或执行位变化、缺件、额外文件、共享文件 inode 或符号链接。两份换行差异为 `archive_panel.py` 和 `compact_audit.py`。五份时另加 `leaf_tail.py`、`leaf_tail_check.py`、`panel_domain.py`。用 Git blob 恢复 CRLF 后 SHA 全部匹配。batch 现场没有本地 attributes，恢复时仍需匹配这两份文件的字节。
- 这些路径出现在各自旧实验的启动器中。重现历史命令时须先恢复原路径和工作文件字节。[Growth](GROWTH_CLUSTER_RESULTS.md) 有 703 步断开、704 步恢复的既有实测，没有从独立归档重放这五个目录。Slurm 队列检查和 test03 的同账号进程快照未发现旧执行目录在用，仅看见一条 transfer 路径引用。未遍查全系统、未登记的间接调用或所有其他库的 Git 依赖。上述证据不足以批准清退。
- D11 的训练、恢复、评价与汇总都使用 `worktrees/hybrid-canopy-7fac24de-r2`、本轮 evidence 与输出。它仍依赖 `transfer/hybrid-batch-581e58bf/{optax028,modules,psutil-only}`、C108 兼容启动器及其 site 和 lib、基础 CPU 环境。**请保护这些运行依赖，即使同名的旧代码目录将来获准归档。** 首版和 r2 两个检出各 3,701 个 inode，分配 113,774,592 和 113,778,688 字节。早期演练输出 110 个 inode，31,399,936 字节。正在增长的输入与正式运行输出另记。

## D9 不动

`worktrees/hybrid-atlas-f5e254c1` 的 HEAD 为 `9c49397c`，3,590 个 inode，112,750,592 字节。首四个索引用 `atlas-0-3.sh`，与原提交的 `atlas.sh` 匹配。4–39 使用 `52bf9ce8682f1bbedd67ad1ef1ff895de82428d3` 的 `atlas_unit.py` 和 `atlas_unit.sh`，两者与 transfer、E 盘和 Git 字节一致。现场 `atlas.sh` 对应后者。保留两种启动方式、`unit.sha256`、年度衔接和[恢复说明](ATLAS_REPLAY.md)。

`outputs/research/hybrid-atlas-f5e254c1` 有 12,895 文件和 1,840 目录，1,289,392,128 分配字节。三个事实限制了回收判断。原 [39 份归档](ATLAS_ARCHIVE.tsv)包含本地材料，不能证明远端逐件已备份。02 和 03 各有 13 份失败文件，17 和 33 的超时目录分别有 109、116 个文件。还需保留 115 个 JIT 文件及原始日志、核查、未决记录。这里未读取模型目标或移动这些材料。

## D11 正式收尾新增项

训练前快照中的 D11 数字由下表更新。口径为服务器本项目的 D11 专属目录。两份代码目录计自[作业结束后](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de/logs/usage-final.log)，传输和输出目录来自[登记后回读](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de/logs/after-registration.log)。这些目录全部归入“仍需在线”。不把早期快照或下级目录再加一次。

| 对象 | 条目 | 分配字节 |
|---|---:|---:|
| 初版和 r2 两个检出 | 7,402 | 227,553,280 |
| transfer，含共享只读分片和控制文件 | 862 | 29,887,799,296 |
| outputs，含演练、正式结果与缓存 | 1,537 | 586,371,072 |
| 合计 | 9,801 | 30,701,723,648 |

正式 `epoch-01` 占 1,422 项和 548,798,464 分配字节，JIT 占 21 项和 22,745,088 分配字节，两者均已计入 outputs。本轮在 108 个训练与开发分包之外复用了两份单独的 133 站文件。相同输入供两个进程读取，下一轮宜先核摘要再按差异补传。收尾快照时共享账户已超软配额约 826 GiB，宽限剩约 2 天 19 小时，条目余量约 97 万。这些为当时读数，下次部署须重查。该账户超额远大于五个旧目录的潜在回收量。

正式归档另见 [N 盘索引](N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-canopy-7fac24de/README.md)。未重复拷贝旧输入或改动旧服务器材料。新输出包保留 182 个批次的检查点、失败批、两种入口的开发结果和原始日志，不必在共享盘新建中间副本。N 盘的独立恢复核验限于检查点和元数据，未用恢复件重算轨迹。

## 每轮收尾清单

1. 登记实跑 SHA、来源树、换行和覆盖代码、环境及其依赖、运行路径、命令、作业号、资源上限和输入散列。相同提交与相同工作文件可复用同一只读检出。数据按摘要复用，输出按批次和尝试号隔离。
2. 对账每站的角色、年份、参数、窗口、批次、更新机会与实际更新。保留完整分母、原始失败、父权重、Adam、归一化、排序种子及顺序、下一批位置和跨段状态。明确何处必须从上一签收点重放。
3. 长期存储按批收拢日志、表格、历史检查点和输入索引。下一轮宜在每个网络保留最近可恢复检查点和前一个有效版本，已核历史状态按批装入不可变分包。避免按站、变量或时间步反复写小文件。失败现场保留。D11 现有按批检查点布局不变。
4. 冷数据可直接流到本地后分包入 N，避免在共享盘另建大副本。核对成员、长度、SHA、目录和链接，保留恢复索引。D11 的 [transport](N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-canopy-7fac24de/transport/transport.json) 已回读 114 个文件共 29,638,803,873 字节，未重复归档。另有 [preflight](N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-canopy-7fac24de/preflight/preflight.json) 四个文件共 39,801,975 字节。已从 N 独立取回两份真实检查点，核权重、矩、步数与下一批位置。原 test03 演练还核过新进程恢复和真实更新。两类检查各自留证，未从 N 重启训练。
5. 任何清退都须另查活跃、排队、续训、验证、汇总和镜像依赖，在隔离位置实测恢复、训练读取和续跑。列明净收益、恢复入口及尚缺证据，待确认具体范围后再处理。保留输入、环境及一切无法重建或有未决依赖的材料。
