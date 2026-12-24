# D5 分批转存和按需恢复

每个批次是一个新目录，保留 `sites/<site>/<stage>-01/...` 原有结构和字节。已有 NPZ、NPY、PKL 直接流式复制，存取过程不反序列化数值文件。只选择上游已核验并封存的阶段。站、阶段可分别重复指定，取笛卡尔积。各站进度不同时分批，后到的 native-01 独立成批。同一站、阶段只规划一次，生产台账需在批次间去重。

## 操作

在研究工作树中运行。示例仅展示命令，需按实际成功阶段、新路径和空间预算取值。每批仅一个写入进程，写入和校验期间保持上游、路径及目录树静止。

```powershell
$src = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/multisoil_631620da/sites'
$batch = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-multisoil-631620da/batch-001'
$cli = 'research.monthly_coarse_graining.multisoil_archive'
conda run -n ORCJAX python -B -m $cli pack --sites-root $src --batch $batch --site 221.0-087.0 --stage input-01 --stage physical-01 --reserve-gib 20
$pin = '<复制 pack 成功输出的 pin 并独立登记>'
conda run -n ORCJAX python -B -m $cli verify --batch $batch --pin $pin
$dest = 'E:/ORCHIDEE-MAN-JAX/tmp/d5-restore-001'
conda run -n ORCJAX python -B -m $cli restore --batch $batch --pin $pin --site 221.0-087.0 --stage input-01 --output $dest --reserve-gib 40
```

清单 `index.json` 保存每阶段子目录、每文件长度和 SHA256。批次 `complete.json` 在目标完整回读后一并封存清单摘要。将输出中的 pin、批次路径、来源版本和站阶段名单登记在另一位置。校验使用独立保存的 pin。verify 默认复查整批，指定子集时检查全批目录、文件名和长度，仅对选中阶段复算所有内容摘要。restore 先校验来源，再写新目录并回读该子集，复核恢复目录时使用其新 pin。回读覆盖空目录、原始 complete.json 的 report 对 run.json 的摘要及运行站和阶段。应另行执行上游科学检查和依赖版本检查。单阶段归档只保证其目录内文件完整，外部依赖需另行登记。

新建目录和文件均排他写入，拒绝源目标重叠、重复选择、目录穿越、链接、特殊文件和异常成员。运行前检查路径，不支持目录在操作中被其他进程替换。中断后仅在本批次缺少顶层 complete.json、index.json 与源清单一致且所有已有文件大小正确时按原命令增加 `--resume`。只补缺件，全量复核成功后才封存。若半写文件、篡改、清单损坏或状态不明，保留现场并换新目录。程序不清理、不改原件、不访问历史备份。

## 容量

输出 bytes 和 stage_bytes 是成员逻辑字节，含阶段收据。files 和 directories 含阶段目录及 sites 层，不含批次上层两份清单文件或批次根目录。首次校验应记录两盘实际空闲量变化、耗时和成功恢复的体量，另计并发任务与文件系统分配差异。

用同类站实测上界估算每站本地新增峰值 E（含生产临时文件和缓存）、每站归档增量 N（含目录开销）。各盘空闲量 F、必须保留量 R、并发及波动余量 H 均用字节。批次上限取 max(0, min(floor((F_E − R_E − H_E) / E), floor((F_N − R_N − H_N) / N)))。若所有本地原件持续保留，每批按最新空闲量重算。归档程序按写入盘当前可用空间预检，默认预留 20 GiB，逐件重新核对；共享盘配额和并发写入仍需单独核对。
