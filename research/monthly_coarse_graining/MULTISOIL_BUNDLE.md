# D5 顺序归档

用于跨盘大量小文件。每批独占一个全新目录，成功批次仅含三件。按站和阶段键、相对文件名的 ASCII 升序将原始字节连续写入 payload.bin，文件之间无分隔、填充或压缩。index.json 保存格式版本、子目录和每件长度及 SHA256，按上述次序累加长度即为偏移量。complete.json 记录索引 SHA256。另行登记 pack 输出中的 pin、批路径、研究版本和阶段名单，校验时从独立台账读取 pin。同一站、阶段跨批次去重由台账负责。

## 运行示例

在研究工作树执行。按实际封存进度选择阶段，重复站、阶段取笛卡尔积。批次和恢复目标都必须用新路径。中断、盘满或校验失败后保留现场，另选目录重试。

```powershell
$src = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/multisoil_631620da/sites'
$batch = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-multisoil-631620da/bundle-001'
$cli = 'research.monthly_coarse_graining.multisoil_bundle'
conda run -n ORCJAX python -B -m $cli pack --sites-root $src --batch $batch --site 221.0-087.0 --stage input-01 --stage physical-01 --reserve-gib 20
$pin = '<独立登记的 pack 输出 pin>'
conda run -n ORCJAX python -B -m $cli verify --batch $batch --pin $pin
$dest = 'E:/ORCHIDEE-MAN-JAX/tmp/d5-bundle-restore-001'
conda run -n ORCJAX python -B -m $cli restore --batch $batch --pin $pin --site 221.0-087.0 --stage input-01 --output $dest --reserve-gib 40
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.multisoil_archive verify --batch $dest --pin '<恢复输出的新 pin>'
```

pack 在写入前扫描全部源件，检查阶段收据、所属站和阶段，逐文件算 SHA256。写入时再次逐件核对，刷新并关闭容器后顺序读回全批，逐件重算摘要，最后才签发完成标记。verify 默认覆盖全批。带筛选的 verify 与 restore 校验完整索引、成员路径和整包长度，只读取选定成员并比对摘要。恢复目录保留 sites/ 层级、全部空目录和原始字节，通过逐件回读与阶段收据检查后写顶层完成标记。使用原目录格式工具独立复验恢复目录。若阶段依赖其他批次，需按台账同时准备相应依赖。

输出 bytes、files、directories 和 stage_bytes 与文件级工具使用相同的逻辑容量、数量口径。归档盘实际新增量还包括索引、标记和文件系统开销。容量预检在目标写入前执行，另保留 reserve-gib，索引上限 128 MiB。批次上限沿用 [容量估算](MULTISOIL_ARCHIVE.md#容量)，每批随实际空闲量更新。拒绝现存目标、链接、越界路径、截断或附加字节。操作期间保持目录树和源件静止，每批仅一个写入进程。
