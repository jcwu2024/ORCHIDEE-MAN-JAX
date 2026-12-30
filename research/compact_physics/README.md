# Compact 统一物理研究与整站回退

**[最新 669 站原参复验和版本建议](physical/RESULTS.md)** · 物理执行 `df0319fd`。显式记录源行为告警的 669 站均独立完成 1961–2010。599 站通过原论文 200 个年均值和四条序列，658 站通过严格水账，两项兼过 594 站。保留 11 站 87 次水警及其严格失败记录。独立年链、论文一致性、完整 JAX 对照和半小时监督分别核验。本批没有新增教师、梯度或同化资格。

**独立物理研究入口**见 [统一接口、支持条件与过程精简边界](physical/METHOD.md)。在论文配置下用 `research.compact_physics.physical.independent.prepare(context, forcing)` 和 `independent.simulate(empty_dir, *args)`。站号只用于外层材料定位或输出标识，物理计算不查教师白名单。默认严格模式，源行为研究另留全部告警。半小时训练、梯度和同化均须另验。

## 本分支研发与验收规范

统一红树林物理入口以忠实复现论文实际运行的 ORCHIDEE-MAN 科学行为为目标。核对每项源方程、有效配置、时钟与写入顺序。源码、配置文本和实际执行不一致时，保留分歧并注明采用的运行证据。

1. 科学行为、严格数值检查、正式教师资格分别判定。分清局部同输入复现、独立全期积分、论文年均与序列、完整 JAX 同条件配对、半小时监督和可恢复性。梯度与同化另验。
2. 默认严格模式、阈值和历史失败永久保留。对源流程允许继续的有限水量残差，另用有记录的源行为对照检查。只有核实配置、状态和求解有效且其余检查全过，才可保留每次超限和原样状态继续积分。附加水账失败本身不能推出原模型无法模拟。禁止消去残差、截零、增减水、平滑、调阈值、整类关闭检查或拼接其他轨迹。
3. 源模型致命条件、非有限量、求解失败、无效状态及其他安全检查仍须阻断。对照单列原严格首败、时钟、带符号及绝对累计、同前态与重启结果。发现共性实现错误时按源依据小步修复，保留两版实测。源方程本身的变更须另行讨论和验证。对照结果不能自动替换冻结候选或登记为教师。

**[九站水量退出复验与源行为规则](source_water/README.md)** 单独验证下述九处退出。原配置下保留有限残差和原状态，九站都完成了独立的 1961–2010 年链。五站通过论文年均和序列，原严格水账仍为 0/9。72 次极薄雪清除和 13 次排水修正均有同输入原式复现。保留默认严格模式，研究对照禁用标签。221.0-107.0 和 329.0-053.0 的半小时超差另案，仍未获准制数。

**前一轮前向研究基线**见 [95 站结果和逐站清单入口](renewal/README.md)与[物理依据和复核方法](renewal/METHOD.md)。`d56b3695` 用统一入口处理显式雪、冻融和失叶后的库存。原来中断的 95 站中，86 站跑完 50 年，72 站通过论文年均和序列。原首因、物理退出、独立完整 JAX 对照与半小时监督分别判定。没有新增正式教师，原登记与整站分流不变。

**历史实验**包括[越冬过程](winter/README.md)、[越冬复算方法](winter/METHOD.md)、[95 站原首因](global_validation/DOMAIN.md)和[补全前的检验设计](global_validation/DOMAIN_TESTS.md)。249.0-113.0 的构造天气结论限于单站。上一轮的轨迹与新版 95 站不能合并计数。

**冻结候选的 669 站原参全期验证**见[逐层判定和科学风险](global_validation/RESULTS.md) · [完整 JAX 配对与跨平台限制](global_validation/PAIRING.md) · [冻结版本与复算](global_validation/METHOD.md) · [资源和归档](global_validation/RESOURCES.md)。统一候选 `587ed91e` 在 574 站跑完 1961–2010 双程，其中 524 站复现论文年均。在有十列且逐年首日驱动相符的 51 站中，25 站通过严格日量和状态检查，另 19 站只过 D7 原参研究判据。全期独立半小时监督认证为 0，未改下述历史登记和训练划分。

本机查看器位于 `E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261228-compact-669/review/final/stations.html`，同目录有中文表 `overview-669.tsv` 和 `map/coverage.pdf`。

**原参教师候选核验**见[用途和限制](READINESS.md)、[451 站交接表](READINESS_SITES.tsv)、[复算与只读示例](READINESS_METHOD.md)和[实验回执](READINESS_RUNS.tsv)。统一物理候选固定为 `587ed91e`。7 站可读取研究标签，其中 283.0-089.0 为单独试制，未加入常规入口。没有重制、注册或替换旧教师。

**原登记分流入口仍为 `python -m research.compact_physics`。** 历史路径在同一套支持无雪土壤冻融及负日碳账的实现上，按站号和原判据选择整站序列。18 个已登记站中，6 站通过原参、原驱动、1961–2010 的严格日碳量和年界核验。另 12 站全程使用各自独立的完整 JAX。未登记站拒绝。

原入口见[判据和证据](ATLAS.md)、[18 站读取清单](ATLAS_STATIONS.tsv)与[复算和读回方法](ATLAS_METHOD.md)。[31 个旧版首事件](ATLAS_FAILURES.tsv)对应 2026-12-27 08:00 UTC 的 D9 早期训练快照。研究标签可读不授予替换、训练或同化资格。此前的[统一版结论](UNIFIED.md)、[逐站路径](UNIFIED_STATIONS.tsv)与[历史复算方法](UNIFIED_METHOD.md)保留作独立基线。

## Hybrid 保留的开关

两站冻结 D7C 的[湿度、根系、光合与碳账事件](HYBRID_EVENTS.md)及[局部复算方法](SWITCH_METHOD.md)单独归档。[案例清单](SWITCH_CASES.json)固定 141、319 的训练输入与导数口径。仅供诊断，未改动任何前向或训练入口。

## 生态参数与 D7 交接

按 [D7 真实原参池与逐站读取](ECO_HANDOFF.md) 区分原有 14 站、统一版分流和可读标签。141、249 的 [共用梯度案例](ECO_CASES.json)、[失配定位](ECO_GRADIENTS.md) 与 [复算方法](ECO_METHOD.md) 单独归档。原参前向的使用范围维持不变。完整 JAX 回退仍需独立核验参数导数。

## 历史基线

以下保留 D5/D6 原暖区及首次回退实验的调用与解释。249 低温中断和标签缺口指当时路径及既有年包。上一轮的[无雪冻融、冷启动配对与训练读取](FREEZE.md)同时保留原始物理来源和旧的双入口建议。当前分流以本页上方的统一版为准。

[D5/D6 逐站结论、短窗诊断与回读方法](RESULTS.md)

本目录服务于论文原参下活体 AGB、BGB 的长期正向计算。基线为 D6 `ac0e292d41ab4c4c5424bfd4c186a03def877c90`。从 D5 `837c9fb5bfc92a37c9be872335cc1dad9e52e53b` 到 D6，已有模块只改了批次选择与凭据、内存余量、缓存定位。D6 新增扩样驱动和审计。两版的 Compact 数值实现未变，与核查时 main `539c8051` 共用 `jax_orchidee` 树 `6219279e75803ed1d36847771e56e18689a55001`。

## 给扩样调用方

判定单位是站点、参数组、驱动及区间、物理代码版本的组合。通过一个站不代表该土类已通过，原参结果不授予扰动、梯度、同化或时间外推资格。新站先核准实验范围和输入来源。只在符合原研究协议时使用完整时段配对信息。

1. [domain.py](domain.py) 的 `context_events` 检查实际生效的开关和初始水文状态。静态候选为满覆盖 PFT14、土块 4、2 m 矿质土、USDA 1/2/3/4/5/7、自由排水、无强制水位、无活动泥炭水文或潮汐水文。读潮位和盐度仍影响通气和光合。必须继续执行 `bridge_cold_column.admit`、`multisoil_physics.audit_deck`、`multisoil_physical.check_texture` 等原检验。USDA 2 保留原标量绑定。
2. 在转换成 `Days` 前，用 `forcing_events(istp, temp_air, precip_snow)` 检查完整申请时段的原半小时数组。气温 ≤273.15 K 或非零降雪超出支持范围。气象筛查不能判定土壤冻结。积雪、地表温度 ≤273.15 K、新旧 32 层任一保留槽温度 ≤274.15 K、非零雪或洪水蒸发均不可沿暖区路径继续。温度阈值沿用 `compact_driver.validate`、`compact_heat.compact_heat_step`、`compact_model.half_hour`。
3. 原计算保留全部 checkify 检查。[probe.py](probe.py) 的 `checked_block` 用于从已验证的本版边界复查可疑短段。只有已知的检查错误和对应状态证据吻合才抛出 `OutOfDomain`。诊断不返回可接续的状态。非有限值、损坏、错站、时钟错误、守恒失败和未识别异常直接报错。
4. 用 `domain.route(identity, compact, native, preflight)` 选择完整轨迹。两个无参回调各自绑定同一原始申请。`compact()` 返回候选 `Series` 和核验过的完整配对报告，后者补入已核对的 `input_identity`，缺配对传 `None`。构造方式见 [evidence.py](evidence.py) 的 `Frozen.paired`。十项日量绝差 ≤1e−8，GPP 零值日一致。首步、首日、每年首日末和年末连续量须通过 1e−8 + 1e−10 × |参照|，离散量相同，带标签与无标签对照通过。原报告提供状态超限明细，回读复算日量、碳账和组合判定。
5. 有超域事件、缺配对或配对未通过时，`native()` 提供从源步 1 开始、同站同参的完整 JAX `Series`。只接受独立的原生年度接续。无合格完整 JAX 结果时停止出数，后续由有权限的生产端按 `multisoil_native.simulate` 从冷启动补算。若完整 JAX 自身不支持该条件，则保留未决。禁止越过异常、拼接前缀、混用两版标签或替换参数组。

本轮 [replay.py](replay.py) 是 D5/D6 冻结证据的本机读取器，只认原登记的训练试点。它复用已完成的独立全模型，核实每年驱动、参数、时钟、快照散列、前后链接和碳收支。它不会替扩样端提交新模拟或改变准入清单。D6 的 249 中断和 141 暖区对照另复放 1962 年前 21 天。后续批次应接入同一分流接口和各自的证据读取器，不能借用本轮名单。

## 产物和训练边界

每批的 `routes.tsv` 连到站点的 `run.json`、`complete.json`、`days.npy`。整体回读以批次完成标志和站级摘要为准。每日 10 列按 `hybrid_run.FIELDS` 排列，前 6 列组成 `obs`。AGB/BGB 是日末 Mg 干物质/ha，其余为 GPP、NPP、维持与生长呼吸、总活碳、建群碳、死亡转入凋落物及周转，碳量以 g C/m² 计，通量按日累计。

所有导出的十列产品均为 `training_ready=false`。原配对通过站的完整 Compact 缓存仍按各自协议管理。完整 JAX 的年度快照与日量缺少以下连续标签，见 `multisoil_cache.TARGETS` 和 `daily_labels.simulate`。

| 相位 | 缺少的标签 |
|---|---|
| 半小时入口 | humrel、qsurf |
| 半小时过程或出口 | growth、shumdiag、stempdiag |
| 日初及年度初始化后 | lai、veget、vcmax、temp_growth、inundation |
| 日末 | next_humrel、next_qsurf、moisture、roots |

完整 JAX 需在同一轨迹内采集上述量，先过无观测对照、相位和重启检查，再核验缓存消费者。分层凋落物、SOC、DOC、异养呼吸、水位和泥炭过程的研究继续以经审核的完整实现为基础。Compact 的活体碳输出不能替代这些状态。

## 本机复算

在独立工作树根运行。复用 ORCJAX 和本机可信 D5/D6 年包，保留原 `native-01` 与 `native-02` 绝对路径及年链。先核查主机负载、CPU 编号与可提交内存。命令按次串行运行，重放完整 JAX 时预留至少 16 GiB 物理内存和 18 GiB 可提交额度。只向空的新实验目录写结果。首次 JIT 编译可花数分钟。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
Set-Location -LiteralPath "$root/runtime/worktrees/compact-physics"
$m = 'research.compact_physics'
$id = [guid]::NewGuid().ToString('N')
$dest = "$root/outputs/research/compact-physics/replay-$id"
$scratch = "$env:TEMP/compact-$id"
New-Item -ItemType Directory -Path $scratch
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_DATA_ROOT = "$root/data"
$env:ORCHIDEE_OUTPUT_ROOT = "$scratch/outputs"
$env:JAX_COMPILATION_CACHE_DIR = "$scratch/compile"
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$cfg = @('--root', $root, '--cache', "$scratch/compile", '--cpu', '20')
conda run -n ORCJAX python -B -c "import sys,jax_orchidee;print(sys.executable,jax_orchidee.__file__)"
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
conda run -n ORCJAX python -B -u -m "$m.replay" @cfg --output "$dest/d6" --sites 249.0-113.0 141.0-075.0 101.0-117.0 297.0-089.0 177.0-095.0 281.0-087.0 323.0-083.0 319.0-073.0
conda run -n ORCJAX python -B -u -m "$m.cold_native" @cfg --output "$dest/cold-native"
$env:ORCHIDEE_HYBRID_CAMPAIGN = ''
conda run -n ORCJAX python -B -u -m "$m.replay" @cfg --output "$dest/d5" --sites 221.0-087.0 021.0-111.0 221.0-089.0 281.0-089.0 101.0-091.0 285.0-089.0
foreach ($case in 'compact','1961','1974') {
    conda run -n ORCJAX python -B -u -m "$m.sand" @cfg --case $case --output "$dest/sand-$case"
}
conda run -n ORCJAX python -B -u -m "$m.sensitivity" @cfg --output "$dest/sand-slope"
conda run -n ORCJAX python -B -u -m "$m.sand_review" @cfg --output "$dest/sand-review" --traces sand-compact sand-1961 sand-1974 sand-slope
conda run -n ORCJAX python -B -m pytest -q -o "cache_dir=$scratch/pytest" tests/test_compact_physics.py
```

独立进程内的观测只在 JAX 跟踪时安装，原模型保持不变。调试回调用完即撤销，不能把这些进程用于训练或并发驱动。复查时以原日量及原相位标签作零改动对照。读取时先核对完成标志与 SHA-256，数组使用 `allow_pickle=False`。原生恢复只允许可信本机、逐件散列核实过的快照。结束后按本机约定清理本次专用临时目录。
