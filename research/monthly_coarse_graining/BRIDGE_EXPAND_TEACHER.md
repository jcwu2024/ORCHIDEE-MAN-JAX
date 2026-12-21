# B15a 长期教师入口与证据

入口沿用 [B15 登记方案](BRIDGE_EXPAND_PROTOCOL.md) 的天气排序和十二个固定名额。研究树中的模块是 `bridge_expand_reference`，标签子进程是 `bridge_expand_labels`。二者调用原 `scale2_teacher`、`scale2_long` 的物理门限与训练读回函数。

每个站使用对应原六年收据查明的日期、初态和分区。入口先在两个旧模块中分别绑定该站原资料目录与分区摘要，检查完毕即恢复进程内绑定。原 48 年气象、全长物理原参控制及其六年前缀通过后单独封存 `physical.json`。标签从同一初态运行原五臂、8,760 天，止钟为 455520。各臂保留原档六年前缀比较，原参臂另核对 48 年控制的前 24 年，最后沿用原训练入口读回六年和 24 年样本。物理控制终钟为 876000。

首次先导固定为全排序第 5 名，之后逐站执行第 6 至 16 名。每个站独立锁、独立尝试目录。仅技术失败可按同一输入重试一次，物理失败保留，所有尝试及费用封存。局部标签日志只提供证据，五臂全部通过才产生可供训练的索引。若标签失败，已通过完整物理检查的原参控制仍保留为长期比较资料，包括在后次尝试之前获得的有效控制。失败站仍为原六年训练成员。

## 命令与读回

在已验证的 research checkout 中，使用 ORCJAX 单逻辑核。实跑前填入该次登记的完整 Git SHA、冻结选择 SHA 和输出路径，第一站之后由执行者核查证据与费用。调用示意如下。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_expand_reference `
  --phase pilot --root E:/ORCHIDEE-MAN-JAX `
  --output <B15-teacher-output> --cache <local-cache-directory> `
  --registration <registered-git-sha> --selection <selection-sha256> --cpu <cpu>
```

后续的 `continue --site <registered-site>` 每次处理一个已登记余站。十二站均有终态后用 `finalize` 生成 `expand-reference.json` 及其完成标识，再用 `verify` 独立逐站校验收据、哈希和文件清单。各阶段使用同样的选择与登记参数。

每项记录包括终态、理由、各臂状态、全部尝试、核秒、墙钟秒、峰值内存、文件数及字节数。有物理控制的记录另含 `physical_attempt`（相对路径）、`physical_receipt`、`physical_case`、`control` 和原物理门限检查。只有标签获准的站提供 `attempt`、`input`、`training`（原训练索引，含站号、case、report 和五臂摘要）。最终汇总涵盖全部十二名额。

本入口开发时的本地测试为合成收据和进程命令检查。实际运行及其物理证据需由登记的执行阶段产生。
