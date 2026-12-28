# D11 · 复核与恢复

[结果](CANOPY_RESULTS.md) · [训练合同](CANOPY_PROTOCOL.md) · [本轮索引](CANOPY_MANIFEST.json) · [D10 冻结索引](FORGE_MANIFEST.json) · [Hybrid 存储交接](CANOPY_STORAGE.md)

## 版本与输入

- 研发起点为 `7fac24dec3682a3d3ef307a4b083e0b06e14b052`。两臂分别使用 D10 的 `m96-J` 和 `intraday-J`。只取末步权重，F 阶段的 Adam 从零开始。D10 索引中两个 F 项只支持首批核对。协议、损失、排序、物理树与门限见训练合同。
- 探索1000 的实际执行提交为 `29820e2319362a2ade24f3135ec59ca387b7c654`，工作树 `runtime/worktrees/hybrid-canopy-7fac24de-r2`。站点目标和输入均来自历史冻结证据，保持来源和版本。日期标签对应不含闰日的 1961–2010，每站 18,250 天和 876,000 个半小时时步。未来独立时间外推必须另做 35 年筛选、归一化与从头训练。
- `runtime/transfer/hybrid-canopy-7fac24de/` 为执行目录。`data/` 含 91 个训练、17 个开发 ZIP、133 站的两份原始数据和一份索引。每批仅一份共享输入。四站或三站由 `shards.json` 锁定，开发驱动只覆盖有合格输入的 67 站。评价分母仍含 229.0-117.0。每站从原始碳库和气象时钟开始。加载器按站核对 1961 初态、土类、气象相位、张量类型、形状和字节。
- `tool/controls.tar` 是从 [D9](ATLAS_REPLAY.md) 和 [D10](FORGE_REPLAY.md) 提取的 557 个文件。包含历史签收、归一化、两个 J 端点及其 68 站结果、两次四站试跑、D9 评分与物理参照。解开后用 `evidence/` 作根目录。`tool/shards.json` 与数据索引相同。不能混用其他教师或把控制文件当新结果。

## 运行和演练

[启动器](canopy.sh) 从同一目录运行，核验版本、Git 状态、兼容加载器和脚本 SHA。基础环境为项目的 `.venvs/orcjax_cpu`，叠加 C108 兼容目录和早期 Hybrid 的三个依赖目录。Python 3.11.15，JAX 与 jaxlib 0.10.1，NumPy 2.2.6，Optax 0.2.8，全程 float64。每臂单独绑定一个不同的物理核，BLAS 和 OpenMP 各限一线程。两臂独立训练、冻结和评价，最后汇总。正式与演练的路径隔离。

1. 初版 `8d94f338` 的 `check-01` 在读取训练输入前拒绝了与 Windows 来源不同的换行。只对本轮检出的 `archive_panel.py`、`compact_audit.py` 指定 CRLF。重建时按 `tool/source.attributes` 和 `tool/source.sha256` 复原并验证，两个脚本的 Git 内容没有改动。
2. `check-02` 的两次首批更新已落盘，生成暂停记录时因间接导入失效而退出。r2 改用显式摘要函数并补测试。重导控制包的全部字节与原包相同。
3. ibtest03 上 `bash canopy.sh check check-03 14 18` 完成四站首批 50 年更新。两臂相对 D10 的权重最大绝差分别为 1.46×10⁻¹⁴ 和 5.07×10⁻¹⁵。年度诊断最大绝差不超过 3.19×10⁻¹²，离散计数一致，碳闭合绝差不超过 4.20×10⁻¹²。首批两臂梯度范数约 0.704、0.833，实际步长约 0.02670、0.02687。测试机曾提示编译缓存中的 CPU 特性差异，性能和数值以真实演练和正式计算记录为准。
4. 双臂分别结束进程，再启动核对权重、Adam 第一步、种子、下一批 4 站和游标。另走三站尾批两年更新，时钟 35,040，单独写回。原 J 权重在 089.0-109.0 重放两个入口 50 年，年表最大绝差 1.60×10⁻¹² 以内。演练未把两年当作正式尾批。签收文件 `check-03/ready.json` 的 SHA 为 `4d7a504d257ec851fd9c313100e40882482be3a884ad158952d1915df3cbfde5`。
5. 本轮单次授权命令为 `sbatch --time=07:59:00 canopy.sh`，覆盖脚本内默认时限。cnall 单节点两核共享，一个任务，无 GPU，不重排。费用上限 0.80 元。记录历史命令不授权再次提交。

## 签收、恢复和计分

正式输出位于 `runtime/outputs/research/hybrid-canopy-7fac24de/epoch-01/`。每个 `{m96,intraday}/fit/batch-NNN/` 的 `complete.json` 指向 `run.json`。后者含 `state.npz` 的 SHA、上一批引用、配置、实际更新、起止时钟和失败信息。只有完整连续的已签收批可用。中断目录原样保留，恢复时先核版本、设备、种子、父权重、每批成员和 Adam 步数。同配置从下一批开始；未签收的批从头重算。拒绝批保留原状态，记录全部受影响站，不能重复补入。任何新付费运行另行确认。

只有正式第 91 批结束且全轮签收的权重可进入 `eval/`。严格和带符号入口都独立从 1961 冷起，不能读取教师状态。`scores-m96-intraday/` 内 `metrics.tsv` 的 `m96`、`intraday`、`F`、`history` 分别使用同网络前后、两 F 和五个端点各自的共同站。`run.json` 同时保留各自成功、各自配对和共同站均值。`changes.tsv` 比较同一站的误差变化，`cases.tsv` 记录两个指定站，`failures.tsv` 记录失败和缺输入。按参照、入口和共同集合匹配表格；不能把不同分母的均值直接相减。

## 本机只读复核

从 C 盘已登记的 Hybrid 工作树运行。以下命令只读清单和归档，不调用模型、重编译或重新计算评分。运行时用已签收的正式作业号作 `--job`。独立恢复时先在新目录复原小型清单，避免覆盖原件。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'atlas_f5e254c1'
$env:JAX_PLATFORMS = 'no_local_device'
$env:OPENBLAS_NUM_THREADS = '1'
$mod = 'research.monthly_coarse_graining.canopy_closeout'
$homeD11 = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de'
$nas = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-canopy-7fac24de'
conda run -n ORCJAX python -B -m $mod --home $homeD11 --nas $nas complete
conda run -n ORCJAX python -B -m $mod --home $homeD11 --nas $nas preflight
$jobId = (Get-Content -Raw "$nas/epoch/epoch.members.json" | ConvertFrom-Json -AsHashtable).job
conda run -n ORCJAX python -B -m $mod --home $homeD11 --nas $nas epoch --job $jobId
```

`complete` 对比初次五份文件与后续分批的远端散列回执和 N 盘 transport 清单。两个结果包分别核成员摘要、签收链、初始和末步权重来源、更新账、评价端点及现有表格。大包只从服务器流式取回一次，按组独立回读。演练与正式包内的 `outputs/research/` 和 `transfer/` 相对服务器 runtime。XLA 编译缓存不作为恢复输入。

## 复查正式交付

已在隔离目录只用 N 盘归档、研究树交付代码和现有环境重新生成六张表及索引，七个文件的 SHA-256 全部吻合。详见[重建记录](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de/receipts/nas-only-rebuild.json)和[两套末步的数组、Adam 与步数](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de/receipts/restore-epoch.json)。正式包 1,099 个成员，摘要为 `d2425d3700040f462ec80cbe95dd6405d9984fd357febc4bd9ebf2fa63eff79c`。这次核对没有调用模型或重做评分。

正式作业为 `17763511`，仅一次。交付脚本位于实跑提交之后，运行模型时以实跑提交和环境为准。仅核对 Git 内的六张表时执行下列第一条命令即可。其余命令供从 N 盘隔离恢复及核对原件时使用。目录 `$copy` 需为空且未创建。N 盘三组清单的 SHA-256 存在 [CANOPY_MANIFEST.json](CANOPY_MANIFEST.json) 的 `inventory`。先用 `Get-FileHash` 与已提交清单核对。

```powershell
$package = 'research.monthly_coarse_graining'
conda run -n ORCJAX python -B -m "$package.canopy_release" check
$reference = Get-Content 'research/monthly_coarse_graining/CANOPY_MANIFEST.json' -Raw | ConvertFrom-Json -AsHashtable
$copy = Join-Path $env:TEMP ('canopy-review-' + [guid]::NewGuid().ToString('N'))
conda run -n ORCJAX python -B -m "$package.canopy_release" extract --base "$nas/epoch" --out "$copy/review" --pin $reference.run.archive
```

`extract` 只读取两个网络的训练与评价签收、评分签收和 5 张原表。它逐项比对成员 SHA 和实跑评分摘要。全量开发明细 `scores-m96-intraday/stations.tsv` 中的 `common` 专指含 D9 的五端点交集。其他比较的逐站名单见索引 `common` 中的对应键。各模型在所有自身可配对站的均值见 `CANOPY_OWN.tsv`，每行代表一个端点、一种参照和一个入口。耗时列 `median_s` 按该端点在相应入口的全部成功站计算，与参照是否齐备无关。

需要从原始包复建全部便携表时，在隔离的 `$copy` 内保留上述 review。将 `transport/data/shards.json` 置于 `transfer/data/`。从 `epoch/support.zip` 取 `receipts/slurm-final.json` 和 `tools/restore_probe.py` 至相应相对路径，保留 `receipts/`。脚本用 NumPy 读取权重和 Adam，核对各数组的类型、形状、计数、有限性和摘要。每次在新目录操作，成功后再执行下一条命令。

```powershell
conda run --no-capture-output -n ORCJAX python -B -m $mod --home $copy --nas $nas epoch --job 17763511 |
    Set-Content -Encoding utf8NoBOM "$copy/receipts/nas-epoch.checked.json"
conda run --no-capture-output -n ORCJAX python -B "$copy/tools/restore_probe.py" $nas epoch $copy |
    Set-Content -Encoding utf8NoBOM "$copy/receipts/restore-epoch.json"
conda run -n ORCJAX python -B -m "$package.canopy_release" publish --home $copy --nas $nas --out "$copy/release"
```

从早期回读的六个文件作图，正式归档到达后逐一比对。复图可直接用隔离恢复后的正式评分。Windows 上使用微软雅黑、已有 ORCJAX 和 nature-figure 的脚本目录，不需要启动 JAX 设备。绘图命令生成单独的新目录，后续可逐一检查严格与带符号的 PDF。

```powershell
$tools = 'C:/Users/admin/.codex/skills/nature-figure/scripts'
$env:PYTHONPATH = $tools
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path $copy 'mpl'
conda run -n ORCJAX python -B -m "$package.canopy_figure" --scores "$copy/review/scores-m96-intraday" --pin $reference.run.scores --out "$copy/figures"
foreach ($gate in 'strict','signed') {
    conda run -n ORCJAX python -B "$tools/audit_pdf_text.py" "$copy/figures/$gate.pdf" --json
    conda run -n py312 python -B "$tools/audit_figure_collisions.py" "$copy/figures/$gate.pdf" --json-out "$copy/figures/$gate.check.json"
}
```

复核只需比较数据和文字。图形文件可能含不同生成时间。最终版及检查报告在 [figure-02](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/canopy_7fac24de/figure-02) 和 N 盘 `epoch/support.zip`。历史输入不在本轮重复打包，工作树恢复、合规计算节点与重新申请资源的条件见[存储交接](CANOPY_STORAGE.md)。
