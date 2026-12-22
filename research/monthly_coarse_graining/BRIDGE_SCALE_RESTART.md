# C1 重启交接　2026-12-22 北京时间 18:46

**此页下文是重启前的历史记录。** 恢复后发现三份更晚的有效检查点。M96×20、M48×35、M96×35 分别从 1,332、612、540 步接续，均已完成 1,450 步。原现场与恢复摘要保存在 `restart/20261222-1945-interrupted`，较早独立备份仍在。恢复时代码提交为 `64afa2f500d62027c0fe5e28d8b9afd4029e7008`。三组均核对历史、归一化、权重、Adam、取样顺序和分段计时。四组数据、评估及成本详见 [C1 结果](BRIDGE_SCALE_RESULTS.md)与[复算说明](BRIDGE_SCALE_REPRODUCE.md)。不要再次恢复或提交。

## 重启时的现场

用户要重启 Codex，当前暂停。下次先检查已有运行。用户要求的停止点仍是**本轮四组规模对照、已提交的探索1000完整训练验证和必要核对**，汇报后等用户明确决定。不开第二个种子、额外轮次、更宽网络、新实验或新的付费作业。独立空间、联合留出和确认资料继续封存。

- 研究工作树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`。主树 `E:/ORCHIDEE-MAN-JAX` 是数据根，不在主树改代码。下文相对输出路径从主树 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/scale` 起算。
- [规模登记](BRIDGE_SCALE_PROTOCOL.md) · [教师验收](BRIDGE_SCALE_TEACHER.md) · [开发参照](BRIDGE_SCALE_DEV_PROTOCOL.md) · [成本登记](BRIDGE_SCALE_COST_PROTOCOL.md) · [上一批收尾](BRIDGE_TRIAL_CLOSEOUT.md)。35 个长站的内部目录名沿用上限 x36。三个新训练的起跑核验都已通过。全套 178 个 bridge 测试文件 872 项通过。四组比较及图表还没有真实完整输入，不能据此选模型。

## 本机先查运行，再决定是否恢复

3 个进程都由本机 Codex 经 PowerShell 和 Conda 启动，重启后可能继续，也可能中断。核实进程命令行、输出绝对路径、开始时间和 `run.json`，不要只认 PID。若还在跑就让它完成。每组最终需要 1450 步。已经封存的末步用 `bridge_scale_fit.verify_fit` 复核，不重复训练。

|模型|CPU|交接时 PID|已单独验证的步数|备份 run.json SHA-256|
|---|---|---|---|---|
|m96x20|8|72112|870|`955bf6eacde798722701c6e1f3471e6734e4f5bfa8a31eda5c33bc5e9966e7fc`|
|m48x36|0|54740|290|`05e1870c8a07bdec706789a89fe9b8afe97c24ed5a50f2d43406b47718375d58`|
|m96x36|2|74424|252|`a2acb9762ce185cae382a7a8cad6a56d5ee5f1f316b4ba466d299e3e37b752a3`|

1. 活动目录 `fit/<模型>/43`。独立副本 `restart/20261222-1844/<模型>/43`，同级 `restart.json` 记录路径、原提交、计时、权重和优化器摘要。3 份共 126 个文件、93,459,250 字节。逐份通过原 `definition`、`batch_fit.check_record`、`batch_parents.restore`，包括 60 组权重和优化器文件摘要、逐步历史、最新权重与归一化有限值、Adam 步数。未执行恢复后的更新。
2. 如果进程已退出且无完成标记，先核对现场有无更晚有效的检查点。保留中断目录及任何故障记录，核准绝对路径后将中断目录归档到本次 scale 目录下全新位置。原程序要求输出路径不存在。只对确认的技术中断恢复，优先用较新且完整、验证通过的现场副本。若现场残缺则用表中独立副本。不得覆写数据、忽略科学失败或重复启动。每次恢复的 CPU 和墙钟按各段分别记，累计更新耗时按逐步历史去重。
3. 原命令在 `run.json`。使用研究树下 ORCJAX 单核双精度，`JAX_ENABLE_X64=1`、`JAX_PLATFORMS=cpu`，`PJRT_NPROC`、`OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 均为 1。入口 `conda run --no-capture-output -n ORCJAX python -B -u -m research.monthly_coarse_graining.bridge_scale_fit`，从保存的 command 原样取 `--root --cache --output --cpu --name --seed 43 --phase fit` 的参数，技术恢复时追加 `--resume <已验证的副本目录>`。不重做 control 或 pilot。

## 本轮还需收尾

- m48x20 复用 B15 种子 43，四份 `review/m48x20/43/{validation,original,extra,dev48}` 已封存。两种入口各 46/50 个长期位置可比较，4 个缺物理参照。6 个开发站前六年预报与存档一致，1987–2010 逐年末 AGB/BGB 的 MAE 6.545/2.556 t/ha，末年 12.251/3.758。七站六年原参误调 1/7，321 站。真实配置改变时选中 12/14，回代后三年 12 改善、2 持平。仅合成三选一试验。
- 其他三组需按 `bridge_scale_eval` 跑 validation、original、extra，再用 `bridge_scale_dev_eval` 跑 dev48。每项用 `bridge_scale_summary` 独立读回，核对技术异常、原分母、严格与有符号入口、六年前缀。最后 `bridge_scale_compare` 汇总到 `comparison/43`。图表入口 `bridge_scale_figure` 待数据完整后渲染和图面检查。按原八、后十二、本轮十五、短四、开发六分列，检查逐年、持续偏差、末年和误调。
- CPU10 同输入 48 年紧凑物理列正向和求导均已封存，热执行中位墙钟 136.937 和 1134.289 秒。还需用 `bridge_scale_runtime` 在 CPU10 分别测 m48x20、m96x20 的 forward 和 vjp，每项独立空缓存，原位置 `runtime/<名称>/<类型>`。不可用单站计时推断生产同化总加速。
- 探索1000 只提交了一次 cnall **17651790**，1 核、10 小时、上限 0.50 元，Slurm 独立运行。到交接时仍运行，禁止重复提交或延时。按最新部署规则和 explore1000-job-script 技能，在 cln01 用 `squeue -j 17651790`、`sacct -j 17651790 -X` 核实。根为 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime`。只读检出、传输和输出分别在其 `worktrees`、`transfer`、`outputs/research` 下同名 `hybrid-scale-e7c3f2b3`。执行提交 `a9421809d163963875181d9705ad7864b2052c10`，现有 uv CPU 环境。回收 `paid-17651790` 和传输目录 `scale-17651790.out/.err` 到本地 `compute` 并计时。完整返回时运行 `bridge_scale_cpu --run-id paid-17651790`，输出 `compute/review-paid-17651790`，对照 B15 的 1450 次更新。如果超时，保留逐步日志和最近完整检查点，按实际步数报告，绝不伪造完成标记。核对后仅更新服务端 registry 的 `hybrid_cpu_scale_e7c3f2b3` 记录。准备包 853.675 秒，传输 406.239 秒，排队 5 秒，短测已通过。运行登记副本为 `compute/registry.running.json`。
