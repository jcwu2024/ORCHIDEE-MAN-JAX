# D7 原参联合训练复核手册

[登记与判据](JOINT_PROTOCOL.md) · [实验结果](JOINT_RESULTS.md) · [D6 交接](EXPAND_RESULTS.md) · [D5 物理对照](MULTISOIL_PROTOCOL.md)

本批只研究固定原参数下能否逼近同版本的完整 ORCHIDEE-MAN-JAX。设计登记在 `aeb9c8ac`，早于所有 D7 拟合和新增站运行。D6 起点 `ac0e292d41ab4c4c5424bfd4c186a03def877c90`。研究工作树为 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`。独立检验仍封存。没有使用服务端算力。

## 证据和版本

- 固定 `jax_orchidee` Git 树 `6219279e75803ed1d36847771e56e18689a55001`，物理包源摘要 `b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`。Windows AMD64，ORCJAX，Python 3.11.15，JAX 与 jaxlib 0.10.1，NumPy 2.4.6，CPU float64。每步产物的 `run.json` 保留 Git 起始版本、包身份、入口源码和硬件。阶段索引见 [JOINT_RUNS.tsv](JOINT_RUNS.tsv)。D7 保留 D6 的物理与模型内核，只增加有明确批次开关的调度、用途复核、联合训练与结果处理。
- 1961 年第一步从零活碳库起，以原驱动、逐站生效的四个参数与 ARJV 启动。完整物理从自身原生检查点接续，每年 365 天、每天 48 步，终钟 876000。冷起、建群与跨年规则沿用 [D6 复算记录](EXPAND_METHOD.md)。紧凑列带标签与不带标签的控制试验须逐位相同。二者和完整模型各自推进，不用外部状态纠偏。
- 不把严格误差超限等同于标签完全不可用。先原样保留 `pairs.passed`，再按[登记预算](JOINT_PROTOCOL.md)逐站独立判断这一次训练用途。`joint_use` 重开 D5 和 D6 旧版本收据，核驱动、配置、初态、时钟、参数和原始标签。每年重算第一日末与年末可比状态、完整原生日量及碳账，也检查逐日 AGB/BGB、年末与各窗口变化、逐日 GPP 符号和各年累计绝差。最后从紧凑标签和缓存分别重建实际训练张量，核数据类型、形状及每一个值。
- 完整物理的十列日量不包含逐半小时的所有土温、水分和供水场。水热监督来自紧凑列，其对应的完整物理状态只在存档时刻抽检。逐日碳水能量检查和[独立带符号碳账](EXPAND_SIGNED_METHOD.md)保留负半小时、负日 GPP、负根分配和库回补各自的身份。站点获得方法用途资格不代表过程、扰动或参数梯度已正式验收。
- [用途表](JOINT_USE.tsv)中 `original_pass` 为原严格判定，`stock_pass` 和 `process_pass` 对应两套原参预算，`signed_pass` 为原参标签的带符号账，`fit_allowed` 另含站点角色限制。`same_block_other_*` 是同一历史 10° 块内除本站外的站数，区分 D4 预训练、旧池、扩训池和内部诊断组。静态名册只用于身份和覆盖核对。
- 249.0-113.0 的暖土分支限制、221.0-087.0 砂土的长期偏离、281.0-089.0 的 4 类异常均留在原记录，本批不调用修订中的 Compact。请区分 221.0-089.0 和 281.0-087.0 两个可用站。后续物理如改变输入、状态、原参行为或监督量，应先重比相应站点，再决定需重制的缓存、标签与需要重训的模型。

## 训练与计分

`M96` 取 [D4 运行包](GROWTH_RUNTIME_MANIFEST.json) 的 `m96-18` 第 1404 步，包摘要 `1e23928ab60962e59e6b761f33f82e22be319684d2ca0109c24855d1f144e5ed`。它在 78 个旧训练站上预训练，包括本批 021.0-111.0、101.0-117.0 和 319.0-073.0，截至 1995 年。预训练与本次拟合身份在逐站表分列。

1. 保留 75,504 个参数的 M96。`daily_boundary.encode` 处理每天 48 个气象时次，滞后卷积式残差和注意力汇总形成日内表示，96 维门控记忆跨日递推，解码水热、根系和供水量。光合与植被碳过程继续通过 `large_model` 调用。`multisoil_net` 增加导水率、持水曲线、水分上下界、田间持水量、萎蔫点、石英比例和干土热容等 9 个固定属性，以 2 类为零点。线性投影给三个循环门和日内解码器加偏置，初值为零，新增 9 × 312 = 2,808 个权重，共 78,312 个。零投影须还原原权重，2 类的输入及投影梯度须为零。
2. `joint_fit` 各臂起点的网络与归一化相同。每次更新用一个站完整连续的 18,250 天，含建群，从末端反传并重计算中间量。前后两段各 140 次更新，种子 20261226 和 20261227，段内成轮洗牌，无放回，末轮到预算即止。重置 Adam，学习率 0.0001，梯度全局范数裁剪为 1。A 与 B 同序，B 在裁剪前将土壤梯度清零。S 只用原严格组。C 恢复 A 第 140 步权重和 Adam 后改用扩训池，核对权重、优化器与前段历史摘要。每个方案只评价末步。C 的 280 次历史含 140 次复用。
3. `large_loss.objective` 使用有符号入口。`projection_fit.original` 取五项碳损失的平均与十项水热根系损失的平均之和。`daily_joint.carbon_terms` 约束日、月、年通量与逐日、年末库存。`rooted_boundary.losses` 同时约束湿润和供水开关、连续水热场、土壤水分和根系。没有直接训练五年增长量。`joint_fit.directional` 只对一个非 2 类站的土壤权重子空间做完整 50 年正、反向方向导数一致性检查。
4. `joint_eval` 逐站取固定权重、原参数与同一起点独立模拟 50 年。严格入口和允许负日 GPP 的入口独立调用与核验。前向检查失败保留分母、原因和首个异常时钟，不把失败的数组带入分数。完整 JAX 的日量按年末库存和年累计碳通量聚合。`JOINT_ANNUAL.tsv` 的 `jax_*` 来自完整物理，`network_*` 来自混合模型。另列的四组水热误差是相对紧凑监督场的诊断。
5. `joint_scores` 各组、各入口取五模型共同成功站。先逐站算误差，再站点等权。误差方向为混合模型减完整 JAX，低估数按严格负值计。每站有 50 个年末、50 个逐年净变化、46 个滚动五年变化。1961 的年初库存取零。后期增长偏差为 2010 年末偏差减 1995 年末偏差。五年窗口重叠，不能当作独立重复。`JOINT_CHANGES.tsv` 中新方案误差减对照误差，负数表示改善，`omit_one_*` 为逐次去掉一个站后差值均值的范围。它只衡量样本敏感性。
6. 323 的叶面积跟踪为事后诊断。`joint_canopy` 重放有符号入口，只额外记录日初 LAI，六个日输出要求与原结果的逐值绝差不超过 1e-8。紧凑日初值取 `bridge_origin_labels.first` 和 `daily_labels` 的 `old.plant.lai`。叶层边界取该站 `laitab`，按正 LAI 达到层下界计数。依据 `fortran_source/ORCHIDEE/src_sechiba/diffuco.f90` 的 `diffuco_trans_co2` 2214–2234、2524、2821–2827 和 `jax_orchidee/sechiba/diffuco.py` 2424–2454、2903。层数只表示叶面积足够进入光合积分的层数，还需半小时活动条件。没有改 LAI、供水或呼吸做因果干预。

复查早期水热误差时，用相同的 1961–1964 年分段逐站平均相对紧凑监督的逐时次绝差，地表比湿从 kg/kg 换算至 g/kg。该误差衡量网络的半小时末输出，实际光合使用前一时次值，见 `daily_boundary.inlet`。气象一定时，比湿通过饱和水汽压差及气孔响应进入计算。对应 `diffuco.f90::diffuco_trans_co2` 2267–2276、2486–2497、2621–2622，`diffuco.py` 2470–2532 和 `daily_canopy.py` 116–155。分段比较用于找后续诊断对象，不作归因。

## 重建顺序

以下命令概括本批调用。仅在空的 D7 目标和已有 D5、D6、D4 依赖的资料副本复跑。`$root` 为资料根，`$scratch` 为独立的编译缓存，`$archive` 为新归档目标，末级须为 `ORCHIDEE-MAN-JAX/hybrid-joint-ac0e292d`。不在冻结目录重跑。输入、数值过程、参考和对照的完整子命令另保存在日志首行。CPU 号为本机亲和性，重建时按可用资源调整。

```powershell
$env:ORCHIDEE_REPO_ROOT = $root
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$m = 'research.monthly_coarse_graining'
$key = 'joint_ac0e292d'
$env:ORCHIDEE_HYBRID_CAMPAIGN = $key
$out = "$root/outputs/research/monthly_coarse_graining/$key"
$cfg = @('--root',$root,'--cache',$scratch)
$a = @('167.0-097.0','259.0-101.0','307.0-087.0','219.0-087.0')
$b = @('103.0-095.0','283.0-103.0','329.0-085.0','143.0-079.0')
$sites = foreach ($i in 0..3) { $a[$i]; $b[$i] }
conda run -n ORCJAX python -B -u -m "$m.expand_batch" @cfg --cpu 4 --lane native --site @a
conda run -n ORCJAX python -B -u -m "$m.expand_batch" @cfg --cpu 6 --lane native --site @b
conda run -n ORCJAX python -B -u -m "$m.expand_batch" @cfg --cpu 12 --lane compact --site @sites
conda run -n ORCJAX python -B -u -m "$m.expand_batch" @cfg --cpu 8 --lane compare --site @sites
```

实跑两列完整 JAX 与紧凑列并行，每两站核对。`compare` 返回非零时逐站检查 `pairs-01`，区分已有正式收据的科学超限和技术失败。已有 D5、D6 只读。用与每站来源匹配的批次变量运行 `joint_use`，D5 为空，D6 为 `expand_837c9fb5`，八个新站为 `joint_ac0e292d`。`$site` 与 `$provider` 对应[用途表](JOINT_USE.tsv)的 `site`、`provider`。之后恢复 D7 变量。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = if ($provider -eq 'multisoil_631620da') { '' } else { $provider }
conda run -n ORCJAX python -B -u -m "$m.joint_use" @cfg --cpu 8 --site $site
$env:ORCHIDEE_HYBRID_CAMPAIGN = $key
foreach ($site in $sites) {
    foreach ($part in 'data','reference') {
        conda run -n ORCJAX python -B -u -m "$m.joint_archive" @cfg --cpu 8 --site $site --part $part --archive $archive
    }
}
foreach ($arm in 'A','B','S','C') {
    conda run -n ORCJAX python -B -u -m "$m.joint_fit" @cfg --cpu 10 --arm $arm
}
foreach ($panel in 'prior','new') {
    foreach ($model in 'M96','S','B','A','C') {
        conda run -n ORCJAX python -B -u -m "$m.joint_eval" @cfg --cpu 8 --panel $panel --model $model
    }
}
conda run -n ORCJAX python -B -u -m "$m.joint_canopy" @cfg --cpu 8 --models M96 A
conda run -n ORCJAX python -B -u -m "$m.joint_canopy" @cfg --cpu 8 --models S B C --attempt 2
conda run -n ORCJAX python -B -u -m "$m.joint_results" @cfg --cpu 8 --archive $archive
```

实际各组数据就绪即分别训练或评价。扩训前不等待四个内部诊断站。021.0-111.0 和 141.0-075.0 的用途核验用 CPU 10，S 的旧站评价用 CPU 12。新站按 M96、A、C、S、B 顺序评估，所有权重已固定。绘图需在 `PYTHONPATH` 中加入 nature-figure 技能的 `scripts` 目录。`$fig` 是新的输出目录，通过版面、文字和碰撞检查后放到 `$out/figure-01`。所有写入结束后封存研究包。

```powershell
conda run -n py312 python -B research/monthly_coarse_graining/joint_draw.py --study $out --canopy "$out/canopy-01" "$out/canopy-02" --output $fig
conda run -n ORCJAX python -B -u -m "$m.joint_bundle" --root $root --archive $archive --cpu 8
```

## 已交付数据的只读核对与按需恢复

先用 Git 中的 [JOINT_MANIFEST.json](JOINT_MANIFEST.json) 核对汇总和收据。下列例子只取一个 D7 新站。`$view` 是本机不存在的新目录，`$last` 只能为 1995 或 2010。保留 80 GiB。也可单独用 `multisoil_bundle verify` 全读对应包。恢复的视图用 `multisoil_stage_cache.load` 和本次返回的视图摘要读取。磁盘上能读取一个站不赋予训练资格。

```powershell
$m = 'research.monthly_coarse_graining'
$d = 'research/monthly_coarse_graining'
$archive = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-joint-ac0e292d'
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'joint_ac0e292d'
$site = '167.0-097.0'
$last = 2010
$release = Get-Content "$d/JOINT_MANIFEST.json" -Raw | ConvertFrom-Json
foreach ($table in 'USE','STORAGE') {
    $file = "$d/JOINT_$table.tsv"
    if ((Get-FileHash -LiteralPath $file).Hash -ne $release.tables.$table.sha256) { throw '表摘要不符' }
}
$u = Import-Csv "$d/JOINT_USE.tsv" -Delimiter "`t" | Where-Object { $_.site -eq $site }
$b = Import-Csv "$d/JOINT_STORAGE.tsv" -Delimiter "`t" | Where-Object { $_.site -eq $site -and $_.part -eq 'data' }
if (!$u -or !$b -or $u.provider -ne $env:ORCHIDEE_HYBRID_CAMPAIGN) { throw '重新核对批次与站号' }
conda run -n ORCJAX python -B -m "$m.multisoil_stage_cache" --batch "$archive/$($b.batch)" --index $b.index --site $site --receipt $u.cache --arms base --last $last --output $view --reserve 80
```

- 每站 `data-…-01` 归档 `input/physical/labels/control/cache`，`reference-…-01` 归档 `native/pairs`，二者独立封包并重读校验。即使严格超限也保留双方证据。数据包分别在独立目录恢复 1961–1995 和 1961–2010，前者不能含后段文件，逐数组核实驱动和真实训练张量。D5、D6 的原始站仍从各自旧包按[历史索引](/N:/jcwu/ORCHIDEE-MAN-JAX/workspace-20261226/README.md)恢复，仅需原参数。旧的 `EXPAND_READY.tsv` 不包含 D7 单列的近似监督站，不改写旧表。
- `study-01` 独立保存 D4 权重、D7 的用途收据、完整物理十列日量、网络预测、训练历史、权重与 Adam、汇总、诊断图和日志。`joint_bundle.verify_zip` 逐项校验成员与内容。`joint_bundle.restore_models` 从恢复目录重新打开 M96 与各组模型及优化器，核步骤、历史、四组权重和训练名单，并重验汇总表。恢复和依赖见[本批归档说明](/N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-joint-ac0e292d/README.md)。
- 现有用途复核使用后 15 年的信息。本批 1996–2010 年只做分段描述。35+15 检验必须重新按 1961–1995 选择样本、拟合归一化并从头训练，用后 15 年检验。正式空间留出也不在本批中。扰动标签、物理参数响应与回代需另作对照。
