# D9 数据、训练和复核入口

本页记录 [D9 空间训练](ATLAS_PROTOCOL.md) 的读取方法。入池规则见 [分层抽查](ATLAS_REVIEW.md)，参数诊断见 [独立登记](ATLAS_RESPONSE.md)。这三项及 [站点分组](ATLAS_SPLIT.tsv) 保留原稿。

## 本机只读检查

在 C 盘 `research/efficient-differentiable-hybrid` 工作树根目录运行。E 盘仅提供共享输入、历史证据和本批次工作目录。运行中查看各年目录是否已出现 `link.json`，避免长时间占用正在原子替换的进度文件。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'atlas_f5e254c1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$project = 'E:/ORCHIDEE-MAN-JAX'
$atlas = "$project/outputs/research/monthly_coarse_graining/atlas_f5e254c1"
$mod = 'research.monthly_coarse_graining'
conda run -n ORCJAX python -B -c "import sys,jax_orchidee; print(sys.executable, jax_orchidee.__file__)"
conda run -n ORCJAX python -B -m "$mod.atlas_plan"
conda run -n ORCJAX python -B -m "$mod.atlas_batches" --root $project
conda run -n ORCJAX python -B -m "$mod.atlas_consumption" --root $project --third 17733188
conda run -n ORCJAX python -B -m "$mod.atlas_inventory" --root $project
```

`atlas_plan` 复核静态名册、分组和历史暴露记录。外部物理作业的资源表只计父任务一次，包含失败，不把运行时定价估计当作财务结算。`atlas_inventory` 默认核对归档成员路径、大小及清单一致性，收尾时另用 `--close` 对原件和已回读压缩包逐个重算 SHA256。

## 从站点到训练样本

1. D2/D3 旧缓存与 D5–D7 逐站结果走 `atlas_data`。先核原件、有效参数、年界、2010 末段、独立碳账、旧 2 类实现回归与最终 18,250 日张量。D9 使用的旧资料仍留在各自目录。独立的 `index-01` 记录来源、摘要及适用范围。
2. `atlas_batches` 和 `atlas_fleet` 将新增训练、开发及代表站分开。训练走 input → physical → labels → control → cache → index。新站按一整条原参轨迹核对 54 项诊断和 15 项监督。检查失败的站保留首个失败原因。开发站只产出输入和紧凑物理参照。历史单站命令及控制台输出分别在 `logs/` 和 `lanes/`。
3. 1、4 类另经本机 `multisoil_restart`、`multisoil_pairs` 和 `atlas_assess`。每年使用验证过的上一年末完整状态。287 站的 `native-01` 在写 2006 年进度时遇到 Windows 拒绝替换，年度结果及链接已落盘。对照 `2006/year.json`、`link.json`、`failure.json` 和 `progress.tmp`，确认最后一年的摘要为 `2a9a7b606fb371cc6a14799c2c2e35d87d461b5fa83547ffeef8c09b897b3b05`。`native-02` 用该摘要核验并保留 1961–2006 全链，续算自 2007 年开始。两个目录都保留。CPU 求和按各次实际子进程累计，不重复计算复制过的年段。
4. 远端代码基于 `9c49397c`。末批按 `52bf9ce8` 的年度进程方式执行。Linux 完整物理十列只用于对照。每次返回须匹配 `remote/slurm/` 日志、压缩包、来源、输入、年界和碳账。用 `atlas_audit` 得到 `checks/`，用 `atlas_exceptions` 读取可配对的差异日或失败日，用 `atlas_domain` 核本机植被入口。拒绝当日的临时值只能定位问题。首次差异和开关时间均不能单独确定原因。

## 从样本到评价

- `atlas_panel.freeze` 在每轮开始前写入只含已允许训练站的固定快照，排除 `atlas_audit.pending` 标记的样本。首轮由 `atlas_fit.initial_panel` 固定。以后若要复现实验，直接使用保存的各轮快照及摘要。用生产结束后的目录重新推导早期快照将混入当时尚未就绪的站。
- `fit/epoch-NNN-AA` 按轮次和尝试号隔离。每站一个更新机会，每次都从 1961 原初态出发。检查 `binding.json` 的顺序、归一化、训练张量摘要、父权重与 Adam，及 `complete.json` 对 `run.json` 的摘要。首个、每 20 个和最后一个站后保存检查点。更新计数从实际历史提取。运行失败时，不把仅有输入或中间状态的站计作更新。
- `ledger/final/training.tsv` 对账 451 个候选。`dataset/epoch-NNN-01/members.tsv` 列出从原始目录读入该轮样本真正需要的文件、字节及摘要，保留旧资料的相对路径。该表不包含全部物理核查证据、起点权重和归一化。见 `atlas_dataset.replay` 按每种来源在隔离目录只用表内文件重建一个完整训练样本。
- `atlas_eval` 对 D4、D7 C 和 D9 末步从同一初态做 68 站自主推演。预测与参照在 `atlas_score` 才合并。分开保留严格和有符号入口、Windows 紧凑列和 Linux 完整 JAX，以及各模型自身成功站和三者共同成功站。`atlas_strata` 另算按块等权和逐块移除结果。`atlas_figure` 使用相同的评分、训练账本和末步摘要。
- `atlas_eco`、`atlas_response` 的输入只来自冻结网络和规定诊断站。`atlas_sensitivity` 另存自检、物理对照及开关证据。D7 C 首年短窗直接读取。参数导数、实际扰动、反向一致性和返回原物理模型是否有效是四项不同问题。

## 归档恢复

N 盘 `N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-atlas-f5e254c1/` 内每个 ZIP 与同名 JSON 配套。JSON 中的路径相对于本批次根目录。恢复到未占用的独立目录，核验后再决定用途。以下示例恢复已验证的一个训练站，不运行模型。

```powershell
$archive = 'N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-atlas-f5e254c1'
$dest = Join-Path $env:TEMP ('orchid-d9-' + [guid]::NewGuid())
conda run -n ORCJAX python -B -m "$mod.atlas_archive" restore --receipt "$archive/b01.json" --pin be90673d6191a88b28ec47436f392db243e96262dd5f87aa5fd7d07040f007d9 --prefix sites/301.0-089.0/index-01 sites/301.0-089.0/cache-01 --output $dest
```

要调用 `atlas_data.read`，将恢复目录置于新根目录下的 `outputs/research/monthly_coarse_graining/atlas_f5e254c1/`。读取旧来源还要把清单列明的旧文件放在原相对位置。D4 归一化和起始权重沿用 `joint_fit.frozen`，D7 C 的冻结包由 `atlas_eval.endpoint` 核验。历史目录及开发站和最终测试的用途不得由恢复操作改变。
