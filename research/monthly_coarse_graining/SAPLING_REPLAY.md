# D14 · 核验原始更新和恢复评估表

[最初小样](SAPLING_PROTOCOL.md) · [正式对照](SAPLING_OVERNIGHT.md) · [D13 对照来源](REPLICATE_REPLAY.md)

## 执行记录

- 正式训练和同入口演练固定在 `b95c57ea90cfd3a25f1c911770b70e5c7f540c06`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。签收与统计代码随交付另存。沿用 D11 的 108 份输入分片、参照和 D10 归一化。43 号来自 D11 的 F1，17 和 71 号来自 D13 的四份 F1。17 号注意力与 43 号 M96 从 Adam 90 起，其余从 91 起。
- 服务器根为 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime`，实验名 `hybrid-sapling-8b333478`。检出、启动和结果目录分别为根下 `worktrees`、`transfer`、`outputs/research` 加实验名。登记项 `hybrid_sapling_8b333478` 仅用于免费小样，`hybrid_sapling_8b333478_overnight` 单列正式工作。导入使用独立的 `refs/experiments/hybrid-sapling-8b333478/v01` 到 `v04`，不改在用的 D13 分支路由。运行树依赖 `deployment/repository.git/objects`，沿用 D13 的两项 CRLF 处理。
- 免费测试节点用 `bash overnight-cpu.sh check check-01 16 18`，演练独立保存在 `check-01`。正式入口 `sbatch overnight-cpu.sh`，作业 `17784394`，`cpu-01` 是正式输出。每个模型依次 G2 训练、G2 评价、G3 训练、G3 评价。调度日志的 F2/F3 是复用原站序的内部标记，`outcome-*.json` 的 `keys` 将其映射到 G2/G3。用退出码和签收摘要一起判断完成。
- 当批状态文件写入并回读后才签收 `fit/batch-NNN.json`。恢复时从第一批查链并核站序、标签、有效时钟及 Adam 计数。下一批接上最后一次已签收的权重和矩。每条线的 G3 都以本线已签收 G2 为父。已完成的评价按模型和站的摘要复用，不能把演练末步并入。恢复计算仍需按原作业终态、资源与剩余额度单独核清。

## 本机只读复核

归档位置 `N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-sapling-8b333478`。先核对本轮恢复索引和各组清单。对照组用 D13 已核的 `summary`，若离线则从 D13 支持包按 [恢复说明](REPLICATE_REPLAY.md) 取回。下列命令仅核对摘要、已存数组与已评分表，不训练或模拟。使用本分支的交付版本和新的独立临时目录。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'atlas_f5e254c1'
$env:PYTHONPATH = (Get-Location).Path
$env:JAX_PLATFORMS = 'no_local_device'
$env:OPENBLAS_NUM_THREADS = '1'
$pkg = 'research.monthly_coarse_graining'
$nas = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-sapling-8b333478'
$old = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/replicate_18ece7ee/summary'
$copy = Join-Path $env:TEMP ("sapling-" + [guid]::NewGuid())
$groups = @('preflight')
foreach ($e in @(2,3)) {
    foreach ($s in @(43,17,71)) {
        foreach ($arm in @('m96','intraday')) { $groups += "s$s-$arm-G$e" }
    }
}
$groups += 'results'
conda run -n ORCJAX python -B -m "$pkg.sapling_restore" --nas "$nas" --target "$copy/review" @groups
conda run -n ORCJAX python -B -m "$pkg.sapling_tables" --old "$old" --review "$copy/review" --dest "$copy/summary"
```

`sapling_restore` 从独立包读取每条 91 批记录、最终权重和一二阶矩、所有站的评价凭据。它用保存的年末值复算每五年的增量和 Huber 项并查日历，只核对已接受的批次。所有被拒批保留原因。D11 的 `transport/data/shards.json` 用于核查各站输入来源。

若需重建小样计时及小型交付表，将经 `inventory.json` 核验的 `support.zip` 内 `remote`、`logs`、`receipts` 和 `tools/production-time.py` 放进上述独立目录。支持包的 `tools/v01.bundle` 含完整执行历史起点，`v02` 和 `v03` 为增量，`v04.bundle` 另在 preflight 包旁。保留 `age-50-01` 的布尔差分检查错误及修复后 `age-50-02`，不把失败重记成通过。

```powershell
New-Item -ItemType Directory -Path "$copy/tables"
conda run -n ORCJAX python -B -m "$pkg.sapling_timing" "$copy" "$copy/performance"
conda run -n ORCJAX python -B -m "$pkg.sapling_release" --home "$copy" --dest "$copy/tables"
```

`fixed` 为同一轮两种损失、两架构、三个起点共 12 个端点的共同站。各轮分别求交。`pair` 只对同架构、同初始化、同轮数的两个端点求交。`both=1` 再限有两种物理参照的站。成功率始终以 68 为分母。`delta` 为 G 减 F 的平均绝对误差差，负值表示改善。站点成功和失败按两个入口分别看。训练损失定义变了，不把其数值直接横比。末年、滚动五年和后 15 年指标含义沿用 D13，训练期的十个不重叠窗口与评价时的滚动窗口分开。

## 三个初始化的一次并行更新

[补充小样](SAPLING_TRIO.md)的三核 CPU 入口为 `cd0ca7715ec3c6eef7879b7a0f62996b51b4c06f`，分开登记在 `hybrid_sapling_8b333478_trio`，目录后缀 `-trio`。两张免费卡持续占满，单卡在授权内用 `sbatch overnight-gpu.sh`，作业 `17794570`。登记项 `hybrid_sapling_8b333478_gn`，目录后缀 `-gn`，入口 `7178c99ab3cdbd5ef310dd4d2667e0e0c50f8b7e`。增加 Slurm 资源检查与排队截止时间，两个入口都调用 `b95c57ea` 的同一个冻结训练函数，原作业不变。

输入和三组原始状态取自正式 G2 的第一批。输出仅用于计时和数值检查。保留 `tools/v05.bundle` 至 `v07.bundle`、每个进程的 `logs`、`remote` 原始向量及 `receipts/trio-*.json`。Slurm 把物理卡 6 映射为可见卡 0，首个按物理编号的 pmon 未看到设备。在同一分配下核对 UUID 后，作业步 1 对可见卡 0 只读采样，记录在 `logs/trio-gpu-all-90-pmon.log`。只统计指定 PID 的已编译计算区间，采样峰值与 JAX 分配器峰值分开。原始 Slurm CPU 账目对应六路训练，另见 `receipts/gpu-actual.json` 和交付索引 `accounting`。单卡的两个宿主 CPU 计入 GPU 分账。复核时传入含三个 G2 归档的根目录，程序按签名读取原状态，无需重新推演。

```powershell
New-Item -ItemType Directory -Path "$copy/trio"
conda run -n ORCJAX python -B "$copy/tools/production-time.py" "$copy" "$nas" "$copy/trio/production-time.json"
conda run -n ORCJAX python -B -m "$pkg.sapling_trio_check" "$copy" "$nas" "$copy/trio/trio-cpu.json"
if (Test-Path -LiteralPath "$copy/receipts/trio-paired.json") {
    $keys = (Get-Content "$copy/receipts/trio-paired.json" -Raw | ConvertFrom-Json).reports.PSObject.Properties.Name
    $gpu = $keys | Where-Object { $_ -match '^trio-gpu-all-\d{2}$' }
    conda run -n ORCJAX python -B -m "$pkg.sapling_trio_check" "$copy" "$nas" "$copy/trio/trio-paired.json" --gpu $gpu
}
```

检查一个模型的 400 个年末存量、50 段损失、10 个净增窗、碳闭合、更新范数和保存的全部权重及 Adam 状态。同版 CPU 与 GPU 另查完整累计梯度和最终物理状态。离散量须相同，连续量逐项最大绝对差不超过 1e−8。三核耗时取最早启动到最晚完成，每批净计算取最慢一路。估算每轮按 90 整批和尾批折一整批计，再计一次尾批形状编译。预取和计算重叠，传输等待只计一次。估算未含开发评价、作业排队、其他站的差异和每批落盘时间。正式 CPU 的实际整轮用时单列。

### 计时复核结果

每次都是注意力网络的 43、17、71 三个模型，各 4 站、50 年、1 次 Adam。计为 600 模型站年。各自从 F1 的 91、90、91 次已接受更新接到 92、91、92。未改变每个模型的批量和更新频率。三核 CPU 与单卡同用双精度 JAX 0.4.38。正式 CPU 用 0.10.1，节点负载、编译缓存和版本都可能影响速度。

| 环境 | 三模型净计算，秒 | 含读数的热批，秒 | 冷起至更新，秒 | 一轮训练，小时 |
|---|---:|---:|---:|---:|
| 免费 CPU 三核并发 | 184.42 | 201.89 | 291.69 | 5.14 估算 |
| V100 一卡三模型 | 125.94 | 145.91 | 349.23 | 3.78 估算 |
| 正式 CPU 三核并发 | 110.92–112.24 | 121.46–122.91 | 见逐批记录 | 3.11–3.12 实测 |

前两行是一批真实更新。热批从同一次测量中扣除构图与编译，保留读入和预取等待。第三行是三条同期 G2 训练各自第 2–90 批中位数的范围，热批含签收前的整批工作。逐模型评价另用 22.7–23.1 分钟，没有对应的 50 年单卡开发集实测。

- 单卡净吞吐 4.76 模型站年/秒，同版三核 3.25。比同版单核依次完成三份工作的净时间快 4.38 倍，比三核并行快 1.46 倍。正式三核的 89 个整批中位耗时比单卡第一批还短。单卡年段中位 2.517 秒，正式 CPU 同期约 2.218–2.244 秒。换卡未显示能缩短当前训练等待时间。不能据此判断更宽模型、更多模型同时更新或其他硬件的结果。
- 单卡初始化 78.36 秒，父状态核对 4.28 秒，读数 16.30 秒，构图及编译 119.48 秒。50 段约 1.40 GB 输入，打包累计 0.89 秒，传入及同步 1.08 秒，流水重叠后等候 0.038 秒。热段采样 47 次，SM 利用率均值 95.4%，只看到本任务，采样最高显存 3,624 MiB，JAX 分配器记录峰值 1.50 GiB。启动到落盘回读 349.90 秒，Slurm 等待 15 秒、分配 362 秒。1 卡和 2 个计费 CPU 合计约 0.2313 元。整轮估价若占用相同资源约 8.69 元，正式三核单轮训练合计约 0.47 元。未申请整轮 GPU。
- 三对同版比较，离散量均一致。最大绝对差分别为末态 2.37e−11、累计梯度 6.26e−14、权重 7.24e−15、Adam 1.26e−16、年度存量 7.11e−13。累计梯度最大相对二范数误差 2.19e−14。和正式 CPU 三份签收的逐年诊断及更新后检查点另有六次比较，全部通过。只证明这一批更新，没有验证多轮优化轨迹或生态参数梯度一致。
