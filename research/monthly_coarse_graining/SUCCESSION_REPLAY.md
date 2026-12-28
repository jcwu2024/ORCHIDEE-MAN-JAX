# D12 · 固定训练对照与归档复核

[预先登记](SUCCESSION_PROTOCOL.md) · [D10](FORGE_MANIFEST.json) · [D11](CANOPY_MANIFEST.json)

## 定位一次运行

本轮执行版本为 `64bab151cfda74de488d7274cdedeb34c8aa968c`。命名中的 `67abc5fd` 标明上一轮交付。结果、图表和复核程序可以在后续提交中更新。复现训练必须取执行版本及登记的两个换行设置。物理实现沿用 D10 与 D11 的 `6219279e75803ed1d36847771e56e18689a55001`。当前 Hybrid 分支的物理树及教师均未换版。

探索1000 项目根为 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime`。以下目录在同一根下。

| 相对位置 | 用途 |
|---|---|
| `worktrees/hybrid-succession-67abc5fd` | 共享只读检出，依赖 `deployment/repository.git/objects`。检出前在本地 Git attributes 中把 `research/monthly_coarse_graining/{archive_panel,compact_audit}.py` 设为 CRLF，核对 D10 源码字节。没有物理补丁 |
| `transfer/hybrid-succession-67abc5fd` | 脚本、身份、完整历史 bundle、P 末步和所选预检收据 |
| `transfer/hybrid-canopy-7fac24de/{data,evidence}` | D11 原分片、D10 归一化、J 权重和开发结果、D9 物理参照。沿用原控制包 `tool/controls.tar` |
| `outputs/research/hybrid-canopy-7fac24de/epoch-01` | 两个 F1 末步、Adam、原始逐批记录和逐站预测 |
| `outputs/research/hybrid-succession-67abc5fd` | `check-01` 仅演练，`run-01` 仅正式结果，`jit` 仅加速缓存 |

运行时复用 CPU 环境、C108 兼容启动器 `outputs/reviews/c108-359-2y/compat-jax0101-v1/python` 和 `transfer/hybrid-batch-581e58bf/{optax028,modules,psutil-only}`。Python 3.11.15，JAX 与 jaxlib 0.10.1，Optax 0.2.8，NumPy 2.2.6，双精度。具体变量与参数见 [启动脚本](succession.sh)，构建、输入和执行 SHA 均在新批次日志中。每进程仅绑一个物理核。启动前读取节点 MemAvailable，每个并行进程预算 6 GiB，另留 8 GiB。进程退出均有返回码，单个实验失败保留已完成项。两网络各自顺序执行 F2、F3、S，第三核顺序执行两个 B。每个端点固化后立即独立评价，所有进程退出后在同一作业内汇总。

ibtest03 上用 `bash succession.sh check check-01 14 18`。F2 按真实顺序做首批 50 年，退出再重启核验权重、Adam、种子、游标和下一批名单。从这同一暂停点分别做下一批两年更新、三站尾批 50 年更新，两次试验均独立存放。S 和 B 各做正式设定下的首批。开发站 089.0-109.0 则重放原 F1，两入口逐年结果对照 D11。10 个进程正常收尾，签收 `39a7996bb9972b0ec02d54dd112b33f1b1072b1d27c2b84d846870cacb966fcf`。载入已有 XLA CPU 编译缓存时出现 prefer-no-gather 与 prefer-no-scatter 特性提示，保留原日志，未改编译或科学门限。两网络 F1 重放两个入口的最大年度绝差均为 0。演练没有走完 91 批或全部 68 站。

作业 17770537 的原命令为 `sbatch --time=12:59:00 succession.sh`，工作目录为上表 D12 transfer 目录。cnall 单节点 3 核共享，无 GPU，无指定节点，无重排。初次上限 1.95 元。仅原作业结束且发生可恢复的中断时，最多另一次 `sbatch --time=03:59:00 succession.sh resume`，上限 0.60 元。历史命令和金额不构成后续提交授权。

## 怎样认定续训正确

- [训练](succession_train.py)把 `state-{批号}-{时间戳}.npz` 写出并逐叶比对后才签收 `fit/batch-NNN.json`。后者包含前批摘要、配置摘要、该站所在分片的摘要、真实窗口、损失和更新记录。分片解码后还必须重现原始 D10 张量指纹。临时文件、进度快照及未签收的状态不能充当恢复点。
- 恢复从首批核对连续链、端点对应的原始父权重、Adam 计数和样本序列。F2 从 F1 实际计数接续，F3 从各自 F2 的实际计数接续，跨轮不重置。S 与 B 从各自指定权重和全零 Adam 开始。拒绝的机会保留状态且记入分母，不重训该批。只有 91 批完成并重新读取的一轮，才有 `fit/release`。
- [开发评价](succession_eval.py)逐站核对冷起、参数、输入摘要、时钟、严格和带符号结果，固定末步对应 `eval/release`。[评分](succession_score.py)只在集群计算节点进行。每个站 50 个年末，五年净增 46 窗，后期净增为 2010 年末减 1995 年末。误差变化为后者减前者，改善为负，单站贡献 `gain` 则以误差降低为正。移除单站的范围是敏感性检查，不表示抽样置信区间。

## 只读重建

本机仅核对已有记录、恢复数组及作图，禁止本地训练和模型重编译。D12 的 N 盘预检包另含完整历史 bundle 和两个 P 末步。复用 D11 的 `transport/data/shards.json` 等已有材料，不再复制整套教师。正式每组独立打包 `fit` 和 `eval`，最终包保留正式入口、调度输出、子进程日志、退出信息和评分。恢复到空目录，先取 preflight 和 F2，再取 F3。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'atlas_f5e254c1'
$env:JAX_PLATFORMS = 'no_local_device'
$env:OPENBLAS_NUM_THREADS = '1'
$package = 'research.monthly_coarse_graining'
$nas = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-succession-67abc5fd'
$copy = Join-Path $env:TEMP ('d12-verify-' + [guid]::NewGuid().ToString('N'))
conda run -n ORCJAX python -B -m "$package.succession_restore" --nas "$nas" --target "$copy/review" preflight m96-F2 intraday-F2 m96-F3 intraday-F3 m96-S intraday-S m96-B intraday-B results
conda run -n ORCJAX python -B -m "$package.succession_release"
```

恢复工具从 N 盘直接核包、成员摘要和训练链，对末步独立解包并读取全部权重、计数和一二阶矩，检查形状和有限值。它不调用优化器。真实跨进程更新由计算节点的演练验证。完整恢复另需同一物理环境、分片、P/J/F1 及签收链。图表按原始评分表中的固定分母生成。已有 Python 绘图工具目录需可导入 `audit_panel_alignment`。

```powershell
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path $copy 'mpl'
$tools = 'C:/Users/admin/.codex/skills/nature-figure/scripts'
$env:PYTHONPATH = $tools
conda run -n ORCJAX python -B -m "$package.succession_figure" --scores "$copy/review/results" --out "$copy/figures"
```
