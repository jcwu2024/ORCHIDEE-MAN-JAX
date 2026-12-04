# 四站数值复查工具快照

本快照保存了 085、185、225、305 在生产版 `6a006d79`（C108）上使用的 254 份 Python 源码、14 份 Fortran 源码、23 份 JSON 配置及核对结果、47 份复验说明、13 份原封存清单和 1 份单位修订补丁。各成员保留原仓库相对路径和字节。处理新批次时先用通用年度筛查入口，再按现象选用下列工具。[多点超限复查](../pft14_exceedance_review.md) · [工具包](case-tools.zip) · [352 项成员散列](members.sha256)

| 目的 | 包内可查的工具 | 使用条件 |
| --- | --- | --- |
| 定位第一个超限年、核对参考文件与前驱 | `cross-site-first-divergence/annual-index/index_first_exceedances.py`、`index-config.json`、`verify_forcing_window.py` | 索引使用原两批配置。气象核对须绑定本站、年份和运行方式。085 的 2006 年末以机器记录 `k805920` 为准。 |
| 核对微正根权的跨年影响 | 185 的 `restore_root.py`、`continue_1969.py`、`independent-check.py`。305 的 `305-2000-root-source/replay.py`、`305-2000-root-attribution/run.py`、`continuation/compare.py` | 先核实际读取的根层、时间和供体。站点、层号与恢复的微正值均为各实例专用。 |
| 分析换水后的年初和后继状态 | 085 的 `restart-column-control/experiment.py`、`reverse.py`、`verify_085_initial_column.py`、`085-225-annual-followup/verify_085_independent.py` | 正反两臂使用同一入口各自续跑，核对下一步实际输入和剩余年差。 |
| 核对一次换读推迟光合的反馈 | 225 的 `compare_lpj_days.py`、`humrel_continuation.py`、`humrel-adjacent-window/capture.py`、`native-late-comparison/replay_layer2.py` 和 `pair_recovered.py` | 区分离线日账、自由运行、HYDROL 当前写出与 DIFFUCO 下步读取。原生记录的作业与列定义随同各自解析器使用。 |
| 区分前驱内容和文件启动方式 | 085 的 `085-2008-self-file-control/write_start.py`、`read_input.py`、`run_file.py` 与 `compare_2008.py` | 同站同钟，用正式写者把自产末态写成三件，与原生三件走同一入口。核实际年初读取、模板继承字段和全年结果。 |
| 核对写入处替换、晚季冠层与水分反馈 | 225 的 `225-1999-residual-v2-science/compare_native.py`、`replay_root_writer.py` 与 `085-225-native-followup/225-gpp-by-water-factor.py` | 用具名作业、原始归档与同钟半小时记录对照实际供水。分别计算当天复现程度及随后自由续跑的年度余差。运行命令随包保存于 `085-225-native-followup/REPRODUCE.md`。 |
| 复原半小时光合，追溯土柱供水和冠层层数 | `085-225-source-and-runner/` 下的 `085-native-assimilation/read_native.py`、`085/paired_2003.py`、`085/closure.py`、`225/replay_c3.py`、`225/trace_lai.py` 和 `225-annual-budget.py` | 085 的解析器按原日志的 PFT 顺序逐半小时重建，并核对直接记录和日总量。225 先按实读供水分组，再单换叶面积，核对前日叶碳和年度有符号余差。 |
| 验证一次水分差异在年内或跨年的影响 | `085-225-native-causal-windows/` 下的 `085-initial-water-continuation/`、`085-continuation-control/`、`225-d330-continuation/` 与 `REPRODUCE.md` | 固定起步状态、源步、编译模式和原门，核对水文实读后逐年接续，分别记录恢复项、仍超限项及年均差超过门限的量。 |
| 原生土柱、日末碳与联合换值 | `085-225-native-causal-v2-execution/` 中的 `085-rhs-budget.py`、`085/d86-control/`、`225/attribute.py`、`225/replay_c3.py`、`225-d321-control/` | 将实际水量右端项分到相应节点，核对下一步光合和根抽水。回读日末分配、叶碳与次日叶面积。对照两个单次干预及其联合干预，每年复核原门。 |
| 检查关键日变化能否解释后续年份 | `085/root_control.py`、`085/continue_2009.py`、`225/replay_day336.py`、`225/continue_225.py`、`225/scan_2001.py` | 在同一入口区分 JAX 对照供体与原生实测供体。逐项列出恢复、持续、新增超限，保留最终检查点及下一年的实际读口。 |
| 比较实际根权与同输入重放、追单步供水至后九年 | `audit_085_root_precision.py`、`085-late-phase/compare_late.py`、`225/exchange_2001.py`、`225/score_continuation.py` | 在各自保存的年初状态起跑。记录实测双方和重放各自的精度、供体来源、实际读口、年末状态及下一年的原始门限。 |
| 核对叶面积跨层与跨年水碳前史 | `085-canopy/replay_canopy.py`、`propagate_canopy.py`、`085-history/audit_history.py`、`225/compare_native_2001.py`、`score_annual_225.py`、`score_file_lineage_2004_2010.py` | 用原生日表和实参检验四日光合，再核年末和次年。对多年续跑用年度原始判据逐项查出恢复和持续超限的年份，保留原日输出的存储精度。 |
| 比较同一前驱的土柱水、验证求解系数的舍入 | `085/continue_2008.py`、`085/early-writers/compare.py`、`225/initial_water.py`、`225-coefficients/setup_replay.f90`、`independent/audit_225.py` | 用保存的操作数位型比较每一步构带，再用同前驱的年度对照量出对 GPP、NPP 的实际影响。 |
| 从一个半小时的状态置换跟到后续年，并核对累计站数 | `225/replay_d261.py`、`225/continue_d261.py`、`225/verify_d261_continuation.py`、`explore-004/verify-ledger.py` | 同前驱对照要读回年末和下年实际入口，累计表按真实协议回执去重。使用本轮续跑读者时先应用随包的单位修订。 |
| 从上一步水量写出追到根区实读并核跨年前态 | `085/trace_writer.py`、`225/predecessors.py`、`units/verify_units_only.py`、`explore-005/verify-ledger.py` | 对照必须绑定本站本臂的前驱和源步。单位读者检查两臂两年的 16 项指标，累计台账按正式回执重建。 |
| 复算湿量网格舍入与年度响应 | `225-followup/check_water_grid_rounding.py`、`table_native.f90`、`persistent_table.py` 和 `225-table-inheritance/score.py` | 先按实际上下界重算两侧的三个系数，再对照单步换值、全年用表和次年恢复常规表三种轨迹。包内附第 9 节点第 12 档的实测输入及预期结果。 |
| 按同一前驱追溯供水和次年 NPP | `085-followup/budget.py`、`d77-local/restore_reader.py`、`d77-local/score_restore.py` 和 `2009/continue_2009.py` | 每条前驱独立核对日收支及真实读口。选窗使用该轨迹的 GPP、维持与生长呼吸有符号差。 |
| 复算 225 主求解 RHS，追踪日末碳和续年结果 | `085-225-annual-roll007/` 内的 `225-rhs-years/match_rhs.py`、`225-rhs-followup/rhs_replay.py`、`225-rhs-d317/observe.py`、`225-rhs-d317/score.py` 和 `225-rhs-years/score_years.py` | RHS 同输入复算按本站、土块、源步和五个求解相位确认实参。第 317–319 日的 LPJ 固定输入替换是离线复算，年度响应取自同图控制和随后自由续跑的实测年表。 |
| 核对 085 的根层湿量、实际根权写读与续年 | `085-225-root-rhs-roll008/085-water-origin/water_origin.py`、`integrate_layers.f90` 和 `085-225-annual-roll007/085-root-origin/` | 矿质土分层积分使用 GNU Fortran 和冻结 JAX 的相同节点液水。旧原生 `ROOT_STEP` 只提供分层实测值。宽观察用于查水量，年度效果使用逐值复现的窄控制。 |
| 回读原生主解、根水和日末碳 | `085-225-native-writer-windows/085/verify_native.py`、`replay_d81.py` 及 `085-225-native-writer-windows/225/verify_return.py`、`recovered_anchor.py` | 085 从实采液水重建 RHS，经原主解与平滑复算，液水节点为 m³/m³，根层湿量为 mm。225 用具名操作数对齐根系写出和下一步冠层读入，半小时 GPP 为 gC/m²，日通量为 gC/m²/日。 |
| 换站核对同钟液水、总水及下步供水 | `085-225-water-flux-frontiers/shared/read_phase.py`、`085.json`、`225.json` 和 `verify_examples.py` | 配置绑定站点、土块、时钟、输入散列、变量与单位。选择三方对照时还需同相位的 Fortran 重放操作数和求解器身份。 |

## 用同一命令复算不同站点

在仓库根目录使用下列命令，`--output` 指向新文件。将 `305.json` 换成 `185.json` 或 `225.json` 可复算另一个案例。站点配置使用冻结模型、参考年史和同一时钟的实测资料，按各自的原始路径读取。 [配置字段、原值与限制](../../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006/water-audit/README.md)

```powershell
$reader = "outputs/reviews/main-physics-20261204/085-225-native-return-roll006/water-audit"
$out = "outputs/reviews/water-audit-305-" + [guid]::NewGuid().ToString("N") + ".json"
conda run -n ORCJAX python -B "$reader/audit_water.py" --config "$reader/305.json" --output $out
```

从下节的快照恢复后，可令 `$reader` 指向 `$dest` 下的同一子目录，工作目录仍取仓库根。 [从快照实际复算](../../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006-acceptance/case-tools-verification.json)

另有一个只需快照内文件的 225 舍入示例。按下节解包后运行下列命令，脚本会用实际两端导水率、层深和含水量重算第 12 档的三个系数。生成的 JSON 应与包内原件具有相同的 SHA-256。该例核对的是同一格表值的舍入，年度效应见三年对照。 [解包实测及散列](../../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006-acceptance/annual-case-tools-verification.json) · [年度复算](../../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006-acceptance/controlled-annual-readback.json)

```powershell
$coeff = Join-Path $dest 'outputs/reviews/main-physics-20261204/085-225-native-return-roll006/225-followup'
$expectedGrid = (Get-FileHash -LiteralPath "$coeff/water-grid-rounding.json").Hash
conda run -n ORCJAX python -B "$coeff/check_water_grid_rounding.py"
if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath "$coeff/water-grid-rounding.json").Hash -ne $expectedGrid) {
    throw '水力表重放结果与封存值不符'
}
```

225 的主求解 RHS 可以从独立解包目录零积分复算。下列命令使用仓库中的原生五相位 JSON，原输入 SHA-256 为 `8cf3faaa9b2fbab536784efe486b05909ce1079039fa347ca47c6f714cc95ec2`。执行后 11 个坐标应全部逐值相同，偏差为零。换站时应提供该站实测 JSON 和对应的站点、源步、土块、节点数及步长。已实测以原 225 JSON 指定 085 会退出 2，不生成结果。[原输入结构与续年命令](../../../outputs/reviews/main-physics-20261204/085-225-annual-roll007/225-rhs-years/README.md) · [独立解包复验](../../../outputs/reviews/main-physics-20261204/085-225-root-rhs-roll008-acceptance/case-tools-verification.json)

```powershell
$base = 'outputs/reviews/main-physics-20261204'
$rhs = Join-Path $dest "$base/085-225-annual-roll007/225-rhs-years"
$native = Join-Path $repo "$base/085-225-native-return-roll006/225/early-boundaries.json"
conda run -n ORCJAX python -B "$rhs/match_rhs.py" $native "$dest/rhs-225.json" --site '225.0-069.0' --step 665761 --tile 4 --nodes 11 --dt 1800
```

重放 085 分层积分、225 冠层及日末碳，或延续任一受控年份时，按各脚本的相对路径挂接冻结 checkout、原生日志、参考年史和同臂检查点。085 分层积分还需要 GNU Fortran，`water_origin.py` 使用原机器的编译器路径，并在脚本目录写出可执行文件和结果。把依赖复制或链接到独立的复验树，以便保全原档。原封存清单保留其完整范围，未随工具包复制的原件由各清单定位并校验。[085 分层积分和原件覆盖](../../../outputs/reviews/main-physics-20261204/085-225-root-rhs-roll008/085-water-origin/README.md) · [225 日末对照](../../../outputs/reviews/main-physics-20261204/085-225-annual-roll007/225-rhs-d317/README.md)

原生写读的两条复验入口已在独立解包目录读取真实 gzip。085 的 `sanitized_records()` 按实际提交的 schema 复现五个半小时的各相位和 81 条日值，原样核对受 `CHECK_CWRR2` 控制的五个未定义槽。225 的 `checked_archive()` 核对 40 项原生归档、365 条原生日碳及旧 B 的具名根系、冠层与 LPJ 锚。解包时保留目录结构，将 `LOCAL_NATIVE` 指向原 B 目录，原始 gzip 和参考日表沿各案例说明读取。085 的 RHS 单换和平滑数值复跑另需保存的两套 JAX 捕获、冻结 checkout 及 GNU 求解和平滑可执行文件。[085 原件与复验命令](../../../outputs/reviews/main-physics-20261204/085-225-native-writer-windows/085/README.md) · [225 原件与复验命令](../../../outputs/reviews/main-physics-20261204/085-225-native-writer-windows/225/README.md) · [解包核验](../../../outputs/reviews/main-physics-20261204/085-225-native-writer-windows-acceptance/case-tools-verification.json)

土柱同钟读者可按下节解包，在仓库根从两个配置任选一例。用 `verify_examples.py` 从同一解包目录执行两例及八个错误条件。两站实测分别复现八个和七个相位，生成文件与原回执逐字节相同。085 的三方对照覆盖 11 个节点，225 的读回使用带早期 RHS 干预的轨迹。配置中的路径和散列指向原仓库已有的观测、NetCDF 及重放文件。[配置与原值](../../../outputs/reviews/main-physics-20261204/085-225-water-flux-frontiers/shared/README.md) · [解包核验](../../../outputs/reviews/main-physics-20261204/085-225-water-flux-frontiers-acceptance/case-tools-verification.json)

```powershell
$phase = Join-Path $dest 'outputs/reviews/main-physics-20261204/085-225-water-flux-frontiers/shared'
conda run -n ORCJAX python -B "$phase/read_phase.py" --case "$phase/085.json" --repo-root $repo --output "$dest/readback-085.json"
conda run -n ORCJAX python -B "$phase/verify_examples.py"
```

## 从 Git 中的快照恢复

在仓库根目录运行下列 PowerShell 命令。每次解包到新目录，历史科学结果仍从各自原位置读取。

```powershell
$repo = (Resolve-Path .).Path
$kit = Join-Path $repo 'docs/source_audits/pft14_case_tools'
$zip = Join-Path $kit 'case-tools.zip'
$expected = git rev-parse 'HEAD:docs/source_audits/pft14_case_tools/case-tools.zip'
if ($LASTEXITCODE -ne 0) { throw '无法读取当前提交的工具包标识' }
$actual = git hash-object --no-filters -- "$zip"
if ($LASTEXITCODE -ne 0 -or $actual -ne $expected) { throw '工具包与当前 Git 提交不符' }
$dest = Join-Path $repo ('outputs/kit-' + [guid]::NewGuid().ToString('N').Substring(0,8))
Expand-Archive -LiteralPath $zip -DestinationPath $dest
foreach ($row in (Get-Content -LiteralPath (Join-Path $kit 'members.sha256'))) {
    $hash, $path = $row -split '  ', 2
    if ((Get-FileHash -LiteralPath (Join-Path $dest $path) -Algorithm SHA256).Hash -ne $hash) { throw $path }
}
```

已有历史数据时，以四站年度索引作零积分复验。ORCJAX 环境、原论文年史、冻结版 `outputs/e8-source-6a006d79`、各批次年表和检查点的位置由快照内 `index-config.json` 逐项指定。`--output` 指向新解包目录。

```powershell
$index = Join-Path $dest 'outputs/reviews/main-physics-20261201/cross-site-first-divergence/annual-index'
conda run -n ORCJAX python -B "$index/index_first_exceedances.py" --repo-root $repo --config "$index/index-config.json" --output "$dest/replay-index.json"
```

从新目录实测得到的 085、185、225、305 首个论文超限年分别为 2007、1969、1999、2000。除脚本与配置的解包路径外，复算 JSON 全部字段与原索引相同。另用快照中的 305 原生读回器及解析器，读取已有 129813635 记录与同钟参考，重建的结果文件与原件逐字节一致。四类半小时记录各 292 行，日末两类各 365 行。[原索引](../../../outputs/reviews/main-physics-20261201/cross-site-first-divergence/annual-index/first-exceedance-index.json) · [305 原生读回](../../../outputs/reviews/main-physics-20261202/305-2000-first-and-late-windows/native-job-readback.json)

上一版独立解包测试核对了当时的 63 个文件与本机原件的 SHA-256，并检查了全部 Python 成员的语法。单站的干预脚本含当时使用的固定站点、路径、运行环境和输出位置，移用前应在独立结果目录绑定新站输入。大体积的年史、气象、重启和原生记录仍在原科学档案中。只持有 Git 仓库时可以恢复、检查并改编工具源码。复算历史数值时还需按配置找回数据。上一版扩充时从包中另取 225 的两个读者，在已有原始资料旁的新目录重建了作业 129853104 的根区对照和 14 日分组，两份 JSON 均与原档逐字节相同。[扩充后的工具校验](../../../outputs/reviews/main-physics-20261202/case-kit-native-2eaf07ff/verification.json)

12 月 3 日补入 13 个源文件，逐件核对全部 76 个成员与各自实跑代码，并解析全部 67 份 Python 源码。直接执行归档中的 `225-annual-budget.py`，用原数据向独立目录写出第 336–340 日贡献和全年余差，所得 JSON 与原实测报告逐字节相同。[本次快照及复算校验](../../../outputs/reviews/main-physics-20261202/085-225-source-and-runner-acceptance/case-kit-check.json)

同日追加 085 的两类年初状态对照、225 的第 330 日换水及后续碳收支，共 8 份 Python 源码和一份复验说明。核对全部 85 个成员与各自归档原件，使用快照中 085 的年度比较函数，在现有年表上重现 2004–2009 年的 24 个门限与判定。案例脚本的起始文件、真实运行环境和独立输出位置见随包的 `085-225-native-causal-windows/REPRODUCE.md`。[本轮快照及零积分复算](../../../outputs/reviews/main-physics-20261203/085-225-native-causal-windows-acceptance/controller-acceptance.json)

原生补采后保留旧版 85 个成员的原始字节，并归档本轮 22 个文件，其中包括核对探索分片、实际断点及原始科学判定的读者。全部 107 件已复核，93 份 Python 成员通过语法解析。直接读取压缩包中的土柱右端分解函数，使用科学归档的同钟输入复算八个半小时，三条轨迹的全部分项与原表一致。单站脚本中的站点、实际步号和依赖数据由各自实跑目录提供。[复验步骤](../../../outputs/reviews/main-physics-20261203/085-225-native-causal-v2-execution/REPRODUCE.md) · [工具包核验](../../../outputs/reviews/main-physics-20261203/085-225-native-causal-v2-execution-acceptance/case-tools-verification.json)

上午复核追加 3 个只读脚本。`085/compare_2008.py` 配对年界状态和日差，`225/review_budget.py` 按日核 GPP、呼吸与 NPP 收支，`independent.py` 从已封存日表复算。旧 107 件字节均已校验，从新包直接运行独立读者的计算函数，重现两站完整独审表及 6 个输入散列。[逐站复验说明](../../../outputs/reviews/main-physics-20261203/085-225-morning-review/README.md) · [快照验收](../../../outputs/reviews/main-physics-20261203/085-225-morning-review-acceptance/controller-acceptance.json)

本次新增 22 件复验工具及说明。085 的根权替换和次年承接、225 的冠层叶面积替换和至 2010 年的逐项比较均可按原时钟复查。主控从新快照直接读取 225 的年度复算函数，重现独立记录中的完整年度响应，原 110 个成员的字节均经散列复核。[实跑与复算命令](../../../outputs/reviews/main-physics-20261203/085-225-frontiers-and-roll001-resume/README.md) · [快照验收](../../../outputs/reviews/main-physics-20261203/085-225-frontiers-and-roll001-resume-acceptance/controller-acceptance.json)

滚动 001 完成后新增 27 件，覆盖 085 的实测根权与同输入重放、冠层选层，以及 225 的日末叶碳和一次供水干预至 2010 年的自由续跑。实际解包核对全部 159 件及 134 份 Python 源码的语法，再用解出的 085 脚本读取原始三份记录，逐字节重建第 827309 步的根权报告。恢复命令按当前 Git 提交取得工具包标识。 [本轮工具与复验](../../../outputs/reviews/main-physics-20261203/085-225-native-frontiers-and-roll001-a03-acceptance/case-tools-verification.json) · [原始输入与命令](../../../outputs/reviews/main-physics-20261203/085-225-native-frontiers-and-roll001-a03/README.md)

滚动 002 完成后追加两站的 19 份 Python 脚本及三个复验说明。181 件全部解包，与成员散列及原档逐件相符。直接调用解出的 225 日史读者，读回曙光作业 129968173 两路各 365 日的四项日碳，1,460 对值逐值相等。用同包函数对照原生日末记录，四项年内最大差、累计差和 NPP 差最大的 12 日与已封存结果一致。 [解包复验](../../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002-acceptance/case-tools-verification.json) · [085 冠层原件及命令](../../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/085-canopy/README.md) · [225 日史和正式年末文件](../../../outputs/reviews/main-physics-20261203/085-canopy-225-native-roll002/225/README.md)

滚动 003 追加 16 件实跑源码和说明。全部 197 件已解出并核对原件散列，164 份 Python 源码通过语法解析。用解出的 `independent/audit_225.py` 读取原始系数位型和两条年度运行回执，调用 `coefficient_audit()`、`annual_audit()`，两份结果逐字段复现独审。复用时将模块的 `COEFF` 指向原包 `225-coefficients/verified.json`，`RUN` 指向原包 `225/`。 [原取证数据及运行说明](../../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003/README.md) · [解包复验](../../../outputs/reviews/main-physics-20261203/085-225-first-divergence-roll003-acceptance/case-tools-verification.json)

滚动 004 追加 17 件。214 件全部解包并比对散列，177 份 Python 源码通过语法解析。用解出的 `explore-004/verify-ledger.py` 读取八个已封存的来源文件，重建的 48 站台账与原件逐字节一致。对解出的 `225/verify_d261_continuation.py` 应用随包 `225-continuation-modelout-units.patch` 后，用其单位表达式重建两臂两年的 16 行论文指标记录。八处生物量单位更正，其余所有字段逐值相同。 [工具复验](../../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004-acceptance/case-tools-verification.json) · [单位补丁](../../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004-acceptance/225-continuation-modelout-units.patch) · [样例年表](../../../outputs/reviews/main-physics-20261204/085-225-native-early-roll004-acceptance/225-continuation-with-correct-paper-units.json)

滚动 005 收入 5 份脚本和 3 份说明。222 件均从压缩包解出并核对实跑原件。从包中运行 `explore-005/verify-ledger.py`，读取九个来源，重建的 56 站台账与原档逐字节一致。解出的 `units/verify_units_only.py` 核对 16 个论文行，只有八处生物量单位标签改变。 [工具复验](../../../outputs/reviews/main-physics-20261204/085-225-predecessors-roll005-acceptance/case-tools-verification.json) · [再生成的年表与差异](../../../outputs/reviews/main-physics-20261204/085-225-predecessors-roll005/units/README.md)

滚动 006 追加 26 件，包括换站读者、三个站点配置、可对照的结果，以及两站的同输入观测脚本。248 个成员均已解出并核对原件。直接从新快照复算 185 的 200 项年值，输出与原记录逐字节相同。305 和 225 从独立输出目录复算也逐字节一致。三站共 412 对年度值，错站、错钟和原件散列不符的三个用例均如期拒绝。 [快照及三例复验](../../../outputs/reviews/main-physics-20261204/085-225-native-return-roll006-acceptance/case-tools-verification.json)
