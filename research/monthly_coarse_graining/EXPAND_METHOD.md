# D6 首批扩样 · 复算和只读取数

本批范围以 [八站登记](EXPAND_PROTOCOL.md) 为准。原始交接为 `837c9fb5bfc92a37c9be872335cc1dad9e52e53b`。研究树的物理包固定为 Git 树 `6219279e75803ed1d36847771e56e18689a55001`，文件清单摘要为 `b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`。登记与首站运行使用 `2ab2b35d`。随后 `034804d8` 加入碳账、复用和打包，`9d266320` 增加低温诊断与失败证据打包，`06b54fa0` 增加独立的完整 JAX 直比入口。后续提交仅作读表、核查与汇报。本批完整物理、紧凑列和教师数值内核未随这些提交改变。逐项代码、时间和产物摘要见 [运行表](EXPAND_RUNS.tsv)，以各阶段的签名记录为准。物理程序、驱动、论文参数、初态和各段连接按 [D5 对照规则](MULTISOIL_PROTOCOL.md) 核对。D6 新代码保留了原有数值门槛。

## 数据和版本

- 本机 Windows，ORCJAX，Python 3.11.15、JAX / jaxlib 0.10.1、NumPy 2.4.6，CPU float64。研究工作树运行代码。从项目资料根目录取论文输入和驱动，运行端对 `jax_orchidee.__file__`、物理源码和环境做检查。首年原论文的 `run.def`、`used_run.def`、四个参数、ARJV 和生效配置摘要逐站记录在 `input-01/run.json`。全模型每年记录气象 SHA-256、首驱动、CO₂、参数、年首和年末时钟、全年输出及前一年摘要。
- 1961 第一个半小时冷启动，每年 365 天，不计闰日，每日 48 步。完整 JAX 用原始首日入口和逐年重启入口。新进程仅接续同一路径上一年末的原生检查点，不接收紧凑列或网络状态。紧凑物理、有标签版本、各扰动及冻结网络分别推进自己的状态。扰动方向取 D5 的 `params-final/core_plan.tsv`，相对每站实际参数独立变动，ARJV 固定。四项分别为 VCMAX25（10%）、MAINT_RESP_SLOPE_C（15%）、ALLOC_MIN（10%）、RESIDENCE_TIME（10%），每站每项只取表中指定的一个方向。
- 保留日量十列绝差不超过 1e−8 和 GPP 零值日相同、首半小时、首日、每年第一日末和年末浮点状态容差 1e−8 + 1e−10 × 参照绝对值、离散项相同，以及原始碳水能量检查。逐日负值及回补按[独立碳账](EXPAND_SIGNED_METHOD.md)复算。核对年末状态时，紧凑列的裸地蒸发 `AE` 按日初裸地面积换算到整格，仅用于比较。完整物理的十列日量包含总活碳，不含每日分库。原生年界植被分库单独检查，紧凑教师逐日分库另用 NumPy 对账。
- [参数表](EXPAND_ARMS.tsv) 的 `paired_base` 表示严格对照通过的原参，`compact_only` 表示所在站原参通过且该扰动的紧凑轨迹通过自检。后者没有对应的完整物理扰动验证。`hold` 只保留证据。旧 2 类站的历史标签仅在版本可追溯且全部匹配字段逐位相同时标记 `reuse_exact=1`，可复用性与完整物理准入分开。

## 命令与复核

在研究工作树运行。下列 PowerShell 片段为本批命令的可移植写法。`$root` 指项目资料根目录，`$scratch` 为本次独立的编译缓存目录，`$archive` 是 N 盘新目录 `hybrid-expand-837c9fb5`，不指向历史归档。已有产物只读，不能就地重放。实际运行的 CPU 编号见运行表。用相同版本、环境和分支重建时，仅可在另备的资料副本中写入空的试验目录。

```powershell
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$m = 'research.monthly_coarse_graining'
$out = "$root/outputs/research/monthly_coarse_graining/expand_837c9fb5"
$site = '297.0-089.0'
$work = "$out/sites/$site"
$cfg = @('--root', $root, '--cache', $scratch)
```

逐站复算时，原参完整 JAX 和紧凑列可分路运行。脚本接受本批指定站号，不接受其他站点。首站 input 和 native 单独调用相同的子程序，前九年另做过一次只读预检，未作为最终判据。

```powershell
conda run -n ORCJAX python -B -u -m "$m.expand_batch" @cfg --lane compact --cpu 12 --site $site
conda run -n ORCJAX python -B -u -m "$m.expand_batch" @cfg --lane native --cpu 4 --site $site
conda run -n ORCJAX python -B -u -m "$m.expand_ledger" @cfg --cpu 18 --site $site --output "$work/ledger-01"
conda run -n ORCJAX python -B -u -m "$m.expand_batch" @cfg --lane compare --cpu 18 --site $site
```

`compare` 若有超限会非零退出，完整的失败报告仍须保留。写入新 N 盘分片时按每个站分开保存，不把“已归档”当作物理合格。初次打包写入、全量校验一次，再按索引独立回读一次。训练缓存从 N 盘分别恢复 35 年和 50 年，核查每一个参数组合的原驱动、时钟、条件训练和自主联合训练数组。前 35 年视图不拷贝后 15 年数据块，但保留全程元数据用于溯源，不能将其作为网络输入。完整物理和配对报告另存。249 在这部分只归档完整物理，另有下述紧凑列失败证据。

```powershell
$dest = @('--root', $root, '--archive', $archive, '--cpu', 18, '--site', $site)
conda run -n ORCJAX python -B -u -m "$m.expand_store" @dest --stage input-01 physical-01 labels-01 control-01 cache-01 ledger-01
conda run -n ORCJAX python -B -u -m "$m.expand_store" @dest --stage native-01 pairs-01
```

### 按需恢复单个样本

[可复用原参清单](EXPAND_READY.tsv) 仅含完整配对和逐日碳账通过的 1961–2010 原参。网络成绩不影响此表。每行关联一个站的实际参数、数据包、缓存、输入、完整物理、配对和碳账摘要。每个 N 盘包中可能还有其他参数的记录，恢复时必须指定 `--arms base`。该清单既不改变正式划分，也不授予其他参数或站的训练资格。

`$report` 是本次汇总目录名，`$view` 指新的本地工作目录。先将 `$pin` 设为已发布的汇总摘要，对照摘要核查清单。以下只取清单中第一个站的原参。调用 `multisoil_stage_cache.load` 时传入本次恢复命令新返回的视图摘要。

```powershell
$doc = "$out/$report/run.json"
$file = "$out/$report/EXPAND_READY.tsv"
if ((Get-FileHash -LiteralPath $doc).Hash -ne $pin) { throw '汇总摘要不符' }
$tab = (Get-Content $doc -Raw | ConvertFrom-Json).tables.READY
if ((Get-FileHash -LiteralPath $file).Hash -ne $tab.sha256) { throw '清单摘要不符' }
$line = Import-Csv $file -Delimiter "`t" | Select-Object -First 1
if (!$line -or $line.arm -ne 'base' -or $line.last -ne '2010') { throw '缺少配对原参' }
conda run -n ORCJAX python -B -m "$m.multisoil_stage_cache" --batch "$archive/$($line.batch)" --index $line.index --site $line.site --receipt $line.cache_pin --arms base --last 2010 --output $view --reserve 80
```

35 年前缀用另一个空目录和 `--last 1995` 恢复。程序核查视图时钟和数据块，拒绝跨窗口加载。本次 50 年清单已使用后 15 年的物理对照，不能直接作为严格时间外推的选站名单。时间方案需单独按前 35 年信息冻结站和归一化，再从头训练，后 15 年的技术失败另计。

### 少雨站诊断

249.0-113.0 的原参紧凑列在 1962 年被暖土检查拒绝，原始失败文件 SHA-256 为 `dd9613cfc6c0f5f3cf32644d2d4ed2bd9f0c22935d6790e7cbeb98eda53e7e3a`。在 `9d266320` 用 `expand_cold` 从该列自身 1961 年末已校验快照重放。复核通过前 20 天的 33 项逐日输出和守恒，再只取首次失败当日的半小时剖面。没有把失败后的任何数值用作结果或续算入口。原参数和驱动不变。原失败、快照和独立复现存入 `evidence-` 分片，不含标签。原失败摘要仅适用于该次实测，另一次失败不得冒用。

- 1962-01-21 第 2 个半小时，源时钟 18482。最低土温由 274.223474 K 变为 273.966026 K。第一、二层均越过下限，PFT 1 和 14 均被捕获。气温 282.347600 K，地表 273.608046 K。这里的“越界”指模型温度区间，不表示现场土壤实际结冰。
- 该站论文配置共 3,266 键，展开后的摘要为 `79d0623168a93a012c276d19e926453ccab53af7a9f409ae1ee32c997b5af200`。其中 OK_FREEZE_THERMIX、OK_FREEZE_CWRR 均为真，FR_DT 为 2 K。研究树 `jax_orchidee/sechiba/thermosoil.py` 34、53、2373–2381 和 `compact_heat.py` 170–186 对应 274.15 K 的暖土下限。`fortran_source/ORCHIDEE/src_sechiba/thermosoil.f90` 的 `thermosoil_getdiff` 2719–2750 在过渡区处理未冻比例及潜热。若要解除该限制，应先在 Compact 核对过渡区的热容、潜热和水热联动，再复验相同日及原参数长期轨迹。本批未改动热过程。
- 年界植被结构阻力是后续截留蒸发的输入。见 `src_sechiba/diffuco.f90` 中 `diffuco_main` 657–671、`diffuco_inter` 1446、1496–1498、`diffuco_trans_co2` 2921–2931 及 `compact_model.py` 90、181。年末状态与全年碳量分开核验。

```powershell
$site = '249.0-113.0'
conda run -n ORCJAX python -B -u -m "$m.expand_cold" @cfg --cpu 12 --site $site --output "$out/sites/$site/cold-01"
conda run -n ORCJAX python -B -u -m "$m.expand_store" --root $root --archive $archive --cpu 18 --site $site --stage input-01 cold-01
```

## 冻结网络与评价

使用 D4 的 `m96-18/runtime-01`，包摘要 `1e23928ab60962e59e6b761f33f82e22be319684d2ca0109c24855d1f144e5ed`，第 1404 步的 75,504 个参数及原归一化。对 9 个土壤属性新增的 9 × 312 投影全为零，核过条件化后的原权重不变。2 类另用原入口逐值核对成功轨迹，失败时核对首个错误和有效前缀。这里只检验在相同物理参数、气象和初态下旧网络的迁移，不能推断重新训练后的精度上限。

[主表](EXPAND_SCORES.tsv) 限完整配对和原参碳账都通过的站。[直比](EXPAND_DIRECT.tsv) 按 [补充登记](EXPAND_DIRECT.md) 单列。看到两站物理结果后、任何网络运行前才加入直比。两张表中网络均以完整 JAX 年末值计分。直比在配对报告中检查资格，仅读取原始输入和完整物理序列，不使用未通过准入的标签。两表各自覆盖所有登记站，`not_admitted` 和 `outside_supplement` 不计尝试次数，`failed` 计入尝试但不计算误差。只有成功的整段轨迹参与统计，无成绩时留空。严格入口和允许有符号日 GPP 的入口分别记录，不相互替代。

- [年表](EXPAND_ANNUAL.tsv) 按站列出 50 个年末。AGB、BGB 单位为吨干物质/公顷，GPP、NPP、维持呼吸和生长呼吸为逐日通量的年合计（g C/m² PFT）。`native` 为完整 JAX，`compact` 为紧凑列，`strict`、`signed` 为主表两种入口，`direct_` 前缀专属直比。每年保留站级判据相关的超限明细，单年通过不代表该站获准。
- `full` 为 1961–2010，`early` 为 1961–1995，`late` 为 1996–2010。各自在窗口内先按年取绝差均值（MAE），再按站等权。正偏差表示网络偏高。累计净变化取期末库存减窗口开始前的库存。1960 年末为零，故全程净变化误差与 2010 年末误差相同。后 15 年从各自 1995 年末库存起算，能区分已有库存偏差和新增增长偏差。
- 本批全 50 年轨迹用于扩样和诊断。拟议的主方案是全 50 年训练后按空间块留出。时间外推另用 1961–1995 重新拟合及归一化，1996–2010 无纠偏续推。本批没有启动这两项训练，没有打开封存轨迹，也没有把同块新站当作独立空间检验。关于一次历史文本检索的限制见[空间审阅](EXPAND_BLOCKS.md)。

下面给出直比首组及汇总命令。通过物理准入的站在独立 `baseline-XX` 目录运行，去掉 `--direct`。所有目录仅首次创建，已完成的结果不可写回。重新核查已有结果只需运行汇总，`$newReport` 为新的空路径名，`$groups` 从本次已签名运行清单读取。

```powershell
conda run -n ORCJAX python -B -u -m "$m.expand_baseline" @cfg --cpu 12 --direct --output "$out/direct-01" --site 297.0-089.0 177.0-095.0
$groups = (Get-Content "$out/$report/run.json" -Raw | ConvertFrom-Json).baseline
conda run -n ORCJAX python -B -u -m "$m.expand_results" --root $root --archive $archive --output "$out/$newReport" --baseline @groups
```

[运行表](EXPAND_RUNS.tsv) 的 `cpu_s` 含完整物理逐年子进程。加上[归档表](EXPAND_STORAGE.tsv) 的 `cpu_s` 才是本次已记录的任务 CPU 时间。不含开发、环境启动、单测及出表绘图。两条物理队列同时运行，时长不能按站简单相加。网络的 `call_s` 只包括编译后的同步执行，`wall_s` 记录该次调用的准备、编译或缓存复用、执行和返回检查。完整 JAX 含每年进程重启、全部物理状态落盘和校验，不能直接据此计算推演加速比。

## 本批交付复核

取数命令用 `$report = 'report-01'`。原始 `run.json` 使用 Windows 换行，`$pin` 为 `eb2acbd013b1759cd608f2b0d977a0ce59e1d6971f8ee0a5dcf75af95f230d72`。研究树 [EXPAND_MANIFEST.json](EXPAND_MANIFEST.json) 按项目约定使用 LF，SHA-256 为 `008c3a729328cab75dd540e7c7a46098890534b01ef333a06e41450a6da2023f`。除换行外两者逐字节一致。十张 TSV 均保留原文件名和字节。正式配对组依次为 141、101，直比组依次为 297 和 177、319、281、323。249 不进入任一组。

以该汇总摘要读取 `EXPAND_READY.tsv` 的两行，逐行只取 `base` 的 2010 年末视图。下列视图已验证并在临时目录自动释放，原始 N 盘包保持可读。文件大小为七个被抽取成员之和，不计新生成的 `view.json`。

|站号|字节|仅原参视图的 SHA-256|
|---|---:|---|
|141.0-075.0|69,727,246|`d67a089d2c9b3c2ae68ed62561675c114d12dbf4fca263caa5d7256be7c3734c`|
|101.0-117.0|78,130,548|`0f08ae71288a3b53144a07497368fdbb0c5a8fd7b0304cf8658372762f900bc2`|

复核时先由 `multisoil_stage_cache.load` 读入，再将原始气象、每日观测和参数与 `multisoil_cache.load` 结果对比，最后用 `multisoil_cache.compare_batch` 同时比较两种训练输入的每个数组。不同取数范围有不同的视图摘要，不能混用五组参数的视图摘要。

[绘图程序](expand_plot.py) 只读汇总表，核对逐站 2010 库存偏差和后 15 年净增长偏差。环境的 `PYTHONPATH` 需包含提供 `audit_panel_alignment` 的 nature-figure 技能 scripts 目录，使用微软雅黑。`$figure` 为新的出图目录。

```powershell
conda run -n ORCJAX python -B research/monthly_coarse_graining/expand_plot.py --tables "$out/report-01" --output $figure
```

出图为 `figure-01/stocks.pdf`、SVG、PNG 和 TIFF，183 × 232 mm，PDF SHA-256 为 `a465d49502c9da871d3cdad733e4c7d234f85e9b2f06715dbb1d6526d15b0804`。源文件检查 21 项通过，10 组面板对齐检查通过，最小文字 6.5 pt。最终 PDF 文字及碰撞检查无警告，已核对渲染预览。

测试使用新的 PowerShell 进程，保留 `ORCHIDEE_REPO_ROOT`，默认不设 `ORCHIDEE_HYBRID_CAMPAIGN`。测试自行隔离 D5 与 D6。

```powershell
conda run -n ORCJAX python -B -m pytest -q tests/test_expand_signed.py tests/test_expand_baseline.py tests/test_expand_blocks.py tests/test_expand_plan.py tests/test_expand_batch.py tests/test_expand_storage.py tests/test_monthly_multisoil_d5.py tests/test_multisoil_stage_cache.py tests/test_multisoil_bundle.py tests/test_multisoil_archive.py tests/test_expand_results.py tests/test_monthly_negative_gpp.py tests/test_expand_direct.py
```
