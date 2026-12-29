# D13 · 如何复核训练来源、恢复状态和重建图表

[预登记](REPLICATE_PROTOCOL.md) · [批量入口](replicate.sh) · [上一轮恢复说明](SUCCESSION_REPLAY.md)

## 哪个版本实际执行

实验名中的 `18ece7ee` 指 [D12 交付](SUCCESSION_MANIFEST.json)。D13 在探索1000 上执行 `91b9c7550e8eeeb20dfc1b5fbaf4e49bba083853`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。收件、报表与复核脚本随后提交。请用本轮交付提交重建报表，复核训练实现时看执行提交。

相对路径从 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime` 起算。

| 位置 | 用途与依赖 |
|---|---|
| `worktrees/hybrid-replicate-18ece7ee` | 固定执行树。通过 alternates 读取 `deployment/repository.git/objects`。检出时在本地 attributes 中为 `research/monthly_coarse_graining/{archive_panel,compact_audit}.py` 指定 CRLF，匹配原 D10 字节 |
| `transfer/hybrid-replicate-18ece7ee` | 提交目录。含启动器、执行身份、完整历史 bundle、选定预检摘要、冠层补充分片与原始作业输出 |
| `transfer/hybrid-canopy-7fac24de` | 沿用 D11 已核的 `data`、`evidence` 与 `tool/controls.tar`，不复制整份输入。D9 参照和 D10 归一化均按来源签收 |
| `outputs/research/hybrid-succession-67abc5fd/run-01` | 43 号 F3 的真实父状态，包括逐批链、权重和 Adam 一二阶矩 |
| `outputs/research/hybrid-replicate-18ece7ee` | `check-01` 为演练。`extend-01` 为 43 号，`seeds-01` 为 17 与 71 号。`jit` 为编译缓存 |

环境复用 `outputs/reviews/c108-359-2y/compat-jax0101-v1/python` 和 `transfer/hybrid-batch-581e58bf/{optax028,modules,psutil-only}`。每条实验线在单一物理核依次训练和评价。启动前根据可用内存检查并发量，P 每进程按 9 GiB、其他进程按 6 GiB 计，另留 8 GiB。实际使用看 Slurm 记录与进程各自峰值，两者不能直接相加。正式提交与限额详见预登记。两份正式作业为 `17777673`、`17777676`。

## 训练输入和续训

- [输入](replicate_inputs.py)只为 P 补充旧分片缺失的 73 站原始 `lai`、`veget`、`vcmax`、`temp_growth` 和 `inundation`。`prescribed.zip` 共 31,080,086 字节，SHA-256 为 `70f11510e6812083cc6d8dcf608cda4627f3d26d631b0657b0e03ff6eaf5e9b8`。P 逐站记录实际输入指纹，17 站对照 D10 前两年。J、F 与评价不读补充分片。
- [初始化](replicate_plan.py)核对原 43 号的函数和参数指纹，再按种子生成新权重。相同种子两架构主干完全相同，注意力额外投影随机数种子为主干种子加 19531，输出矩阵以零起步。共有 78,312 和 80,616 个参数。不同轮次的站序随机数与初始化独立。
- 免费节点 `ibtest03` 的原演练入口为 `bash replicate.sh check check-01 49 52`。17 号 P 首批做完整 50 年，恢复后核第 2 批和末尾 3 站批的第 1 年。43 号 F4 首批做完整 50 年，恢复后第 2 批两年、末批 3 站完整 50 年。两架构还各自用 F3 在 089.0-109.0 重放两种入口。确认摘要 `deabbb7af126d0fd784be7992466dea9ce36c2148dadf79f5cebfe97da403327`。演练不计正式更新。
- [训练](replicate_train.py)先写出 `state-批号-时间戳.npz`，验证后再写 `fit/batch-NNN.json`。恢复时核实前驱摘要、原输入分片、站序和下一批、初态及一二阶矩、更新记录、实际计数和末批。P 年段陆续更新，按站批签收。J/F 每站批只有一次更新机会。43 号 F3 的 M96 和注意力从 272、273 开始计数。前者的 F1 第 34 批曾被拒绝。
- [评价](replicate_eval.py)在远端从原始初态连续到 2010 年，签收单站成功或失败以及评分表。缺气象 229.0-117.0 始终在分母。仅 `s43-m96-F4` 额外汇总已有气象和物理参照的 1995、2010 生物量。半小时降雨量已按步累计，按天求和，无需再次乘以步长。来源为 `diffuco.f90` 的 `diffuco_main` 约 340–377 行、`jax_orchidee/driver/sechiba_boundary.py` 228–230 行及 `compact_driver.py` 111–142 行。
- 43 号 P、J 沿用 D10 Windows 结果，后续长训及另两个种子的全过程在探索1000。跨平台复现核验包括旧 F3 轨迹及实际输入摘要，不能由此推出所有硬件上的训练都逐位相同。

## 从归档只读重建

一次回读揭示了 NumPy 求和顺序的差异。17 号 M96 的 P 汇总包含 18,150 个有效站年。集群 NumPy 2.2.6 原均值为 `0.16739402472337192`，本机 2.4.6 直接求均值为 `0.1673940247233719`，差 1 个浮点间距。原环境逐项重读后确认其 8,192 元素缓冲顺序，按相同顺序求和能精确恢复原值。收件程序据此重建旧版均值，仍要求所有汇总字段逐项完全相等。未改变远端脚本、损失、更新或物理门限。保留原始差异记录和对应回归测试。

以下操作只读已完成评分、表格和状态。不得在本机启动模型或训练。恢复位置必须为空，按先父后子的顺序读。D11 的 `transport/data/shards.json` 和 D12 的 `results` 沿用各自原归档。D13 各包身份及散列以本轮 `REPLICATE_MANIFEST.json` 为准。执行本机命令前使用注册工作树及其 ORCJAX 环境。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'atlas_f5e254c1'
$env:JAX_PLATFORMS = 'no_local_device'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = (Get-Location).Path
$package = 'research.monthly_coarse_graining'
$nas = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-replicate-18ece7ee'
$d12 = Join-Path (Split-Path $nas) 'hybrid-succession-67abc5fd'
$copy = Join-Path $env:TEMP ('d13-verify-' + [guid]::NewGuid().ToString('N'))
$groups = @('preflight')
foreach ($s in @(43, 17, 71)) {
    $stages = if ($s -eq 43) { @('F4','F5') } else { @('P','J','F1','F2','F3') }
    foreach ($k in $stages) {
        foreach ($a in @('m96','intraday')) { $groups += "s$s-$a-$k" }
    }
}
$groups += 'results'
conda run -n ORCJAX python -B -m "$package.succession_restore" --nas "$d12" --target "$copy/prior" results
conda run -n ORCJAX python -B -m "$package.replicate_restore" --nas "$nas" --target "$copy/review" @groups
conda run -n ORCJAX python -B -m "$package.replicate_tables" --old "$copy/prior/results" --review "$copy/review" --dest "$copy/summary"
conda run -n ORCJAX python -B -m "$package.replicate_ecology" --summary "$copy/summary" --review "$copy/review" --dest "$copy/ecology"
conda run -n ORCJAX python -B -m "$package.replicate_viewer" --summary "$copy/summary" --out "$copy/compare.html"
```

恢复程序从外部归档读取状态，按签收链检查参数、Adam 和评价来源。它不做新的梯度更新。用 support.zip 的费用收据和 `replicate_release` 可重建 Git 主表。作图沿用已有 Matplotlib 环境及本机审图脚本。

```powershell
New-Item -ItemType Directory -Path "$copy/tables","$copy/receipts"
$zip = [IO.Compression.ZipFile]::OpenRead("$nas/support.zip")
try {
    $row = $zip.GetEntry("evidence/receipts/slurm-final.json")
    [IO.Compression.ZipFileExtensions]::ExtractToFile($row, "$copy/receipts/slurm-final.json", $false)
} finally {
    $zip.Dispose()
}
conda run -n ORCJAX python -B -m "$package.replicate_release" --home "$copy" --summary "$copy/summary" --dest "$copy/tables"
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path $copy 'mpl'
$env:PYTHONPATH = (Get-Location).Path + ';C:/Users/admin/.codex/skills/nature-figure/scripts'
conda run -n ORCJAX python -B -m "$package.replicate_figure" --summary "$copy/summary" --out "$copy/figures"
```

## 读表约定

- `long43` 固定 43 号两架构 F1–F5 的十个端点共同站。`initF3` 固定三种初始化的六个 F3 共同站，`initCurve` 固定十八个 F1–F3 共同站。`pair` 为每对端点自己的交集，`own` 为单一端点。`both=1` 时另限两参照重叠站。每种入口和参照分别配对。
- `success` 始终以 68 站为分母。`paired` 计有对应参照且成功的站，`n` 计比较范围内的共同站。`delta` 为后者减前者，负数表示绝对误差减小。`gain` 为绝对误差的减少量，方向相反。`drop_min_delta` 至 `drop_max_delta` 为每次去掉一站后差值的范围。
- `REPLICATE_COVERAGE.tsv` 列出每站批号和实际更新次数，P 最多 50 次，J 和每轮 F 各 1 次。`REPLICATE_METRICS.tsv` 和 `REPLICATE_CHANGES.tsv` 收录主要对照，完整表格与逐站看板在外部证据包。`REPLICATE_FAILURES.tsv` 保留失败。`REPLICATE_LOSSES.tsv` 仅记录两个端点间运行失败与恢复的站点，训练损失见 `REPLICATE_TRAINING.tsv`。

## 补充核对训练损失

[分项工具](replicate_parts.py)只读 D11、D12 和 D13 已签收 F 批次的 JSON 日志。它从每组训练收据反查到 91 批完整链，核对更新前的损失、站数、梯度裁剪记录及已更新站的活体碳闭合。用它解释训练曲线，保持预登记的判断规则不变。

```powershell
$campaigns = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
conda run -n ORCJAX python -B -m "$package.replicate_parts" --root "$campaigns" --summary "$copy/summary" --dest "$copy/tables/REPLICATE_TERMS.tsv"
```

需要各活动目录下的原 `archive` 包。日志字段顺序来自 [daily_joint.carbon_terms](daily_joint.py)、[rooted_boundary.losses](rooted_boundary.py)、[projection_fit.original](projection_fit.py)、[forge_method.joint](forge_method.py) 与 [forge_steps.accumulate](forge_steps.py)。先按成功站数加权，五个碳项的算术平均加十个水热与根系项的算术平均等于联合损失。损失项使用各自既有尺度，不能将其数值当作有物理单位的误差或各项的梯度贡献。此表为补充诊断，与主表分开重建。
