# D3 续训的离线执行与复核

## 数据与版本

使用研究工作树的 D3 联合训练目标、完整 1961 起点轨迹、原始归一化和原 Adam 状态。导出只读取冻结 P3 名册和原有训练窗，长站为 1961–1995，短站为 1961–1966。源模型、P3 教师发布、准备收据和训练次序都由已登记的摘要核对。

教师目录按站保存两份数字 NPZ。天气、初态和建群输入按站共享，臂的四参数和监督目标按成员单独压缩。训练一次只读一个臂。模型目录只保存可逐项校验的网络、归一化和 Adam 状态，与教师目录分开。多个网络共用一个教师目录。远端执行不需要教师原目录、50 年气象、验证资料或任何磁盘镜像。

完整续训有 702 次更新，78 站和 470 个唯一训练臂。按两份 35 年样本估算，完整教师包约 29 GB，并有 156 个 NPZ 文件和两份清单。体积取决于气候、目标数据和压缩效果。当前只导出并核对了首两项。完整导出需要显式指定 `--all` 和一个完整档案路径。

## 导出与执行

在研究工作树用现有 ORCJAX 导出真实小样本。以下是实际的 M96 小测条件。若重做，设置新输出目录。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$out = "$root/outputs/research/monthly_coarse_graining/growth_a9103e80/port"
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.growth_port_export `
  --root $root --bundle-output "$out/smoke-teacher" --model-output "$out/smoke-m96" `
  --job "$out/smoke-m96.json" --model m96 --updates 2 --capture-gradients --cpu 14
```

将教师目录、模型目录和作业 JSON 一次性传至集群已有可写项目路径。运行端的物理代码包和 D3 原训练模块必须通过模型清单的源码摘要检查。免费 CPU 检查在项目规则指定的测试节点执行。相同包也可在已验证的 GPU 环境用 `--backend gpu` 运行；此入口使用双精度 CUDA，执行前需核对可见设备。

```bash
python -B -m research.monthly_coarse_graining.growth_port_run \
  --bundle "$DATA/smoke-teacher" --model "$DATA/smoke-m96" --job "$DATA/smoke-m96.json" \
  --output "$RESULT/smoke-m96" --backend cpu --max-updates 1
python -B -m research.monthly_coarse_graining.growth_port_run \
  --bundle "$DATA/smoke-teacher" --model "$DATA/smoke-m96" --job "$DATA/smoke-m96.json" \
  --output "$RESULT/smoke-m96" --backend cpu
```

`--max-updates` 为作业内累计上限。普通执行在第一步、每 24 步和每轮末写入状态。小测捕获梯度时每步写入。调度时间用作业标准输出和状态文件中的独立进程计时。发生中断时，同路径重启会校验最近耐久检查点及其日志前缀，重放其后的未提交更新。每个任务独享其输出目录。两个免费 CPU 作业同时运行时，先按节点实际空闲核让两个进程使用不同的 CPU 亲和集，再运行本命令。Slurm 上使用调度器分配的核。单任务用多核时，资源、实际亲和性和 `--threads` 应一致。

两边复制回各自的状态、历史和检查点后数值复核。

```bash
python -B -m research.monthly_coarse_graining.growth_port_compare \
  --left "$RESULT/local-resume" --right "$RESULT/cluster-resume" --output "$RESULT/cpu-parity.json"
```

复核输入摘要和步序、全部原损失项、轨迹汇总、完整梯度、网络权重及 Adam 状态。计数要求完全一致。连续量同时记录绝差和比较容差。阶段派发、费用审批以及串行或并行的作业取舍见项目部署规则。

## 本机小测

同一份 M96 第 702 步接两项 12,775 天输入。教师 NPZ 合计约 199.76 MB。单核打包共 14.10 秒，峰值 RSS 730 MiB。首个进程停在第 703 步，第二个进程用已写入的权重和 Adam 完成第 704 步。第二进程复用持久编译缓存。冷编译临时内存估计 2.85 GB，恢复进程峰值 RSS 3,604 MiB。训练核查保留原日碳守恒门限。

| D3 累计步 | 训练臂 | 损失 | 梯度范数 | 读取秒 | 完整梯度执行秒 | 该步总耗时秒 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 703 | 329.0-089.0 / alloc_minus | 0.043218749210302145 | 0.3147966993372499 | 0.69 | 17.55 | 47.76 |
| 704 | 281.0-103.0 / alloc_minus | 0.5723863802015272 | 3.143741321646481 | 0.72 | 28.50 | 36.65 |

两项离线输入分别与原 `Dataset.sample(...).item("joint")` 比较 158 个数组、30,433,824 个值，数据类型和值逐项相同。保持同一初始 Adam，原数据连续运行两步与离线从第一步检查点接续的损失、梯度、权重、Adam 和轨迹汇总绝对差均为零。原数据进程峰值 RSS 3,632 MiB。比较回执为 `port/local-parity.json`。

## 固定的任务数组

每个模型的模型目录与作业 JSON 用同一文件名前缀。使用不可变的部署名、检出提交、共用教师目录和各任务的输出名生成清单。示例在本机运行，`$out` 指上面的离线包目录，`$sha` 为准备部署的完整提交，`$plans` 为清单目录。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.growth_farm create `
  --tag hybrid-growth-a9103e80 --name pair --commit $sha --partition cnall `
  --threads 1 --minutes 15 --parallel 2 --inputs $out --folder $plans `
  --bundle smoke-teacher --task first=smoke-m96 --task second=smoke-m96
```

将输出的 `pair.json` 传至 `runtime/transfer/hybrid-growth-a9103e80/`，使用打印的清单 SHA-256。此例重复同两步，仅测多进程吞吐及重复性。不同模型用各自前缀。换部署版本时用新 `--tag` 和新提交，并指定原来的 `--input-tag hybrid-growth-a9103e80` 直接读取原数据，保留已登记的只读依赖。新旧部署各自管理输出，不跨版本续用断点。在项目目录下，以下为通用命令。设置 `$WP`、`$TP`、`$RESULT` 为同一部署名的 worktrees、transfer、outputs/research 路径，`$PIN` 为清单摘要。

```bash
module=research.monthly_coarse_graining.growth_farm
python -B -m "$module" preview --plan "$TP/pair.json" --sha256 "$PIN"
python -B -m "$module" status --plan "$TP/pair.json" --sha256 "$PIN" --output "$RESULT"
```

预览只输出命令和全部数组项的费用上界，执行付费提交须另获批准。在登录节点核实空闲、配额和 `SBATCH_*` 环境变量，排除继承的节点限制。每个任务一节点、一进程，`%K` 限同时运行任务数。普通离线 CPU 默认选择 cnall，确需联网可用 cnmix。GPU 用 gnall 单卡并复核含超线程的 CPU 数与计费。CPU 和 GPU 不共用断点。Slurm 发出 USR1 时程序在本次更新末保存检查点。未跑完的批处理返回 75，避免被当作完成。硬中断须以调度状态和目录中最新完整检查点为准。状态文件可能仍显示 running。用 `squeue -j JOBID` 及 `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed,Start,Submit,AllocCPUS,MaxRSS` 核对。进度的 wall_s 是本次进程的用时，总成本还须计入先前的尝试和未提交的重算。

恢复时对相同清单、相同部署用 `preview` 的 `--index 1` 等参数只列出要补的任务。不可向同一目标重复派发。确认原进程已退出和新预算后，从原检查点和历史前缀接续。每个输出目录有互斥锁，记录程序、算力和计划摘要。最后一条检查点会重新校验权重、归一化、Adam 计数和两阶矩。清单与输入包不因续跑而复制。

在免费测试节点执行小样本时只运行 `growth_node.sh` 的 `probe` 入口。工作目录为 `$TP`，先查负载、可用内存和 CPU 亲和性。CPU 用 `taskset -c "$CPU" bash "$WP/research/monthly_coarse_graining/growth_node.sh" hybrid-growth-a9103e80 pair "$PIN" cpu probe 0 1` 截至第一步，去掉最后的 1 继续第二步。相邻任务索引为 1，绑定不同的可用核。GPU 在 gln01 检查 `nvidia-smi` 并另建 gnall 清单，用 `gpu probe`，启动器只选空闲卡。不得在测试节点提交作业。脚本禁用持久编译缓存，分报首步和同一进程中的后续步。
