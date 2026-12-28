# 统一 Compact 原参 669 站核验方法

本批只考查论文 PFT14 各自原参、单格点冷启动的长期前向。下文的“通过”必须带比较对象和统计分母。整站运行、论文年值、完整 JAX 的日量与状态、半小时监督、参数响应各有独立证据。首日驱动有异时须先核对输入。这里没有发布教师、调参、改门限或做导数试验。

## 冻结输入

本机项目根为 `E:/ORCHIDEE-MAN-JAX`。下文批次根 `B` 为 `outputs/research/compact-physics/20261228-compact-669`。代码在 `runtime/worktrees/compact-physics` 的 `research/compact-physics`。作业使用各自的检出，不能用复查时的 Git HEAD 替代。

| 对象 | 版本或 SHA-256 |
|---|---|
| 统一候选 | `587ed91e1e3888084a01248ade731e8d891fc49c` |
| 研究起点 | `9c9fbbb79c11de958db6a09ec8c50b99e4684fcd` |
| `jax_orchidee` 树 | `6219279e75803ed1d36847771e56e18689a55001` |
| `research/monthly_coarse_graining` 树 | `ccbc734ca4a3db133e661319df600a8e60f1081a` |
| `configs/orchidee_man_250919.yaml` | `3e3ec5c4518ebf4d470c60eda3e9bd6ddfd22e5c6dee473694f2409f17e619af` |
| `manifests/landpoints_669.json` | `d49e2c5e016e6c72fba3ec252fd4bb87b865e9bb9ee856945a28938ea54e2d9a` |
| D9 隔离角色 | `37ee1cc1bf07ee5c2ed04c6855cdd6c237641406` 的 `ATLAS_SPLIT.tsv`，文件摘要 `ae7700a79342ed311a32c71c27fafbcc5fd15dbc2e5b863c5ddac68636160aed` |
| `B/deploy/kit-01/population.json` | `9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4` |
| 同目录 `decks.zip` | `c495936bb2a7f13311e424a4b0311fdb7e258f1e6a18690985dc8a05950226c4` |
| 50 年原始列回执、入口筛查 | `db6a767ffec72f08039c933132ad35811fac2950bb5f419b9478cd256496f60b`、`10978bbd4c9ecb8a1d8a41f664081c7bae658d60858679cea54ee68441a71224` |

[inventory.roster / proof](inventory.py) 只取论文名册 ID，逐一核对 `reference/OUT/orc_calibrate_250919_sen/arg2_1.0` 的原目录和 D9 站号、土类、经纬度、角色。451 训练、68 开发、150 独立只分存储和访问范围。所有站都从独立原始物理材料核验，未取 Hybrid 的独立留出目标。150 站不查历史封存检查点、既有训练记录或同树日参照，不能将物理筛查用于选样、调参或改分组。

[drivers.prepare](drivers.py) 使用本站 `run.def` 和 `z1/used_run.def`，保留实际 `VCMAX25`、`MAINT_RESP_SLOPE_C`、`ALLOC_MIN`、`RESIDENCE_TIME` 和 `ARJV`，无倍率扰动。每站将 3,266 个实际键与部署配置核对，单独记录远端植被文件路径。`IMPOSE_VEG=y`、`TIME_SKIP=0`，驱动、SECHIBA、STOMATE 三路重启为 `NONE`。三份各站原始 `*_start.nc` 仅满足读入模板要求，初始化为源钟零、活碳零的 136 项冷柱，随后由源过程建群。原始六小时气象、年度 CO₂、遮罩、时间轴、原始文件及每站列摘要、半小时插值身份保留在清单与 `run.json`。50 年 365 日历，每步 1800 s，时钟从 1 到 876000。1995 年末为 613200，1996 年首日末为 613248。年值、日末和半小时量不串用。

[dispatch.preflight](dispatch.py) 在 ibtest03 实查 669 份配置和 33,450 个站年原始列，见 `17767748-records.tar` 中 `pilot-96a4607c791a/preflight.json`，摘要与 `gate-01.json.inputs` 相同。固定 2 m USDA 土、`SLOPE=0`，`OK_FREEZE`、`OK_FREEZE_CWRR`、`OK_FREEZE_THERMIX`、`OK_THERMODYNAMICAL_FREEZING`、`OK_LEAK`、`dyn_nroot_larix`、`use_refSOC` 和 `USE_SOILC_TEMPDIFF` 开启，`use_refSOC_hydrol`、`NEW_WATSTRESS`、`OK_PC`、`CHECK_CWRR` 关闭。`FR_DT=2`、`FROZ_FRAC_CORR=1`、`MAX_FROZ_HYDRO=1`、`SMTOT_CORR=2`。原配置开启 `OK_EXPLICITSNOW`。Compact 只在无需该雪过程的范围内运行，保持原强迫和超域拒绝。

[入口](routes.py)逐站筛查所有年。46 站出现正降雪，其中 21 站也有气温 ≤273.15 K，5 站先遇气温限制。仅能断言强迫超域。筛查本身不能证明已有雪层或土壤冻结。623 站可入，逐站复核 [READINESS](../READINESS.md) 的 13 站与 [EIGHT](../supply/EIGHT.md) 的 8 站、版本、原参、时钟、开关与全链回执，去重后复用 21 站。余 602 站独立安排新双程。旧暖版、仅年量和仅训练读回均不抵扣。

## 物理与检查

[scan.run](scan.py) 调用 [phase_long.produce](../phase_long.py)。每站独立初态，按 `1+364+49×365` 日扫描。无标签链在内存连续，开标签链每年落盘读回。两路共享同一组物理函数，按土类、段长和采集方式缓存编译，不共享状态。开关控制核 103 份公共对象和 10 个五年标签块中的 33 项公共日量，合计 3,275,529 个值，要求逐位不变。54 项块在新批次短存核验，封存只留日量、年界、派生统计和证明，无法由此恢复全部半小时标签。`101.0-117.0` 旧完整对照没有单独的带符号审计回执，原严格结论仍为未过。

| 过程与原依据，路径相对 `fortran_source/ORCHIDEE` | 本轮可见的证据和限制 |
|---|---|
| `src_sechiba/thermosoil.f90::thermosoil_main` 893–913、995–1032，`thermosoil_getdiff` 2719–2765 | [统一相变](../transition.py)保留热容、导热与跨步系数。记录日最低温和过渡步，温度进入 274.15 K 以下或等于它不表示水文已结冰。保留层土温 ≤273.15 K 触及当前运行边界，记录当日 48 步区间，不推算触发半小时。 |
| `src_sechiba/hydrol.f90::hydrol_soil_froz` 8332–8460、`hydrol_calculate_temp_hydro` 9597–9662、`hydrol_soil` 6316–6328、6584–6662、6734–6739、6884–6897 | 区分水文冰、地表过零、热过渡，核液水、土温、动态根系与下一步供水。若整天没有一个半小时同时满足入口 `humrel>1e−8` 和 `swdown>1e−8`，`dry_days` 加一。这个指标不能当作实际取水或气候干旱。日末活跃根层计数不能给出层通量。 |
| `src_sechiba/sechiba.f90::sechiba_main` 1048–1062、1093–1118、1186–1187，`explicitsnow.f90::explicitsnow_main` 251–336、512–516 | 保留蒸腾、供水与生长的相位。雪层过程仍需完整 JAX 独立整站。319.0-057.0、329.0-053.0 有三日雪层对照，见[雪量核对](../ATLAS_METHOD.md)。未据此外推 46 站。 |
| `src_stomate/stomate_npp.f90::npp_calc` 383–386、499–530、551–588，`lpj_gap.f90::gap` 231–240，`stomate_turnover.f90::turn` 577–655 | 保留非正 GPP 的储备扣款、真实负日和负库补记。正叶碳从 >1e−8 降到 (0,1e−8] 为本版退出条件。不能把它补成零、等同于负库或宣布全站死亡。日碳转移在第 48 步，水热日峰只给日区间。 |

更详细的来源及不支持过程见 [FREEZE](../FREEZE.md)、[ATLAS_METHOD](../ATLAS_METHOD.md)、[READINESS_METHOD](../READINESS_METHOD.md)。[scan.diagnose](scan.py) 仅记录已观测首事件。土壤、冠层与蒸发残差各 <1e−8，能量 <1e−7，活碳与 NPP 残差各 <1e−8，保留源代码各自单位。非有限、时钟错误、未识别异常和账不平均不能越过。`signed_negative_root` 计 [expand_signed.audit](../../monthly_coarse_graining/expand_signed.py) 重建的负根分配日，不等同于根库存为负。前缀只作诊断，不接续另一版本。

## 检验的四个问题

1. **能否运行。** 必须双程全期、开关不变、日量和重启核验通过。入口拒绝、物理退出、计算故障与未决分列。`review/entry-669.tsv` 是入口台账，`review/final/stations-669.tsv` 是分析台账，`routes-669.tsv` 的 `action` 为研究建议，绝不写入准入或训练注册表。
2. **能否复现论文。** [oracle.original_score](oracle.py) 比较每站 50 年 AGB、BGB、GPP、NPP 的 200 项年均，逐点允许差 `1e−5 + 1e−3 × |F|`。每条序列还要求 `|Σ(C−F)|/Σ|F|` 及 `√mean((C−F)²)/√mean(F²)` 均 ≤0.001，分母下限 1e−30。两类检查都要全过。
3. **能否复现同树完整 JAX。** 固定 [主线目录](secondary.py) 中的 65 站 67 条年度链，优先 `secondary=0`。255、277 另有 Windows 七日块，仅诊断。63 个 28 日块参照有十项日量和全状态协议，另 2 个七日块仅按共同六项与可比年末状态核，不升级。先核源驱动、CO₂、原参、生效配置、时钟和每年首日 14 项×48 步摘要，再分别列输入与输出。首日一致无法证明 876000 步全部同字节。十项日量绝差 ≤1e−8 且 GPP 零日完全一致，连续状态 ≤1e−8 + 1e−10 × |参照|，离散量相同。首步、首日、50 个年首日末与年末和 101 组液冰相检查见 [compare](compare.py)、[paired_audit](paired_audit.py)、[identity](identity.py)。
4. **哪些用途有实际证据。** `full_strict` 仅表示输出，`simultaneous_strict` 同时要求输入身份，`simultaneous_d7` 应用同样的身份条件和既有 [D7 原参用途预算](../eco_handoff.py)。后者要求 GPP 符号相同，日、年、年增、五年和后十五年两器官差 ≤0.001，日十列绝差峰 ≤0.001，四通量各年日绝差和 ≤0.05，年界最大标准化差 ≤1e4。另核温度 ≤1e−3、水分、根权、us、下一步 humrel 各 ≤1e−5、qsurf ≤1e−7 的绝差。D7 通过不改严格结论。独立 50 年半小时监督、扰动响应、可微性和同化均不由本试验授予。

差一律按 Compact 减参照。库存单位为 Mg 干物质/ha，碳通量为 g C/m²/d，年和与累计量为 g C/m²。年末取 365 日末，年增按 1962–2010 的 49 对相邻年末，1961 的首年建立量另计。`net15` 为 2010 末减 1995 末，`net49` 为 2010 末减 1961 末。年均变化另起字段，绝不顶替净增。论文原重启仅 2009、2010 末，另列 [anchors](anchors.py) 在 20 个非封存站用主线验证的 305 个 Fortran 重建站年，逐个核对历史同钟值，只对两端俱全的区间做净增。它们不等于找回旧的二进制重启。历史 C108 源树 `551ac6878b271fa4df1863bf7274e0a889b303d1` 的原年量验收为 598/669，历史年末交叉限 519 个训练、开发站。

[fallback](fallback.py) 对退出后完整年份检查论文年均 GPP，不推断逐日符号。用等权站点均值把“只保留完成站”的构成影响与同站模型偏差拆开。构成影响为论文完成站子集均值减论文全站均值，同站偏差为完成站的 Compact 减论文。二者之和才是不同样本直接比较的差。没有面积权重，不报告区域总碳。1、5、10 Mg/ha 等幅度和正负变化只方便查阅，均不改判。

## 独立参照路径

全期物理索引为 `outputs/reviews/main-physics-20261228/unresolved-68-and-reference/reference/current-full.csv`，SHA-256 为 `41eafb3a6de8c5bb032318896e2dc2a963dbdbee75d7c9616b6a479f687b3bcd`。年量与重启原值由 `outputs/reviews/main-physics-20261224/risk-69-and-teacher/census` 中的已核物理读数及原回执取得，再用 `outputs/reviews/main-physics-20261228/teacher-release-readiness` 的 65 站重验 13,000 个年值、130 个端点。诊断主线重建年末的 `verified-rebuilt-endpoints.csv` 见 [anchors.SCREEN](anchors.py)，SHA-256 为 `c591ea39dda081ebc5449a69655e4787bd55628bb82066dc12efb71f0cd7dbd0`。覆盖范围和模型身份分别核对，不用不同平台或新旧版本的结果补另一条年度链。

## 作业与复算

探索1000 仅在 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime` 的具名目录工作。任务名 `compact-669-9c68b146f250` 与后缀 `-r1` 分别对应 `worktrees/`、`transfer/` 和 `outputs/research/` 中的检出、登记和结果。沿用 `outputs/reviews/c108-359-2y/compat-jax0101-v1/python`、`.venvs/orcjax_cpu` 和原只读依赖，Linux x86-64、Python 3.11.15、CPU FP64、JAX/jaxlib 0.10.1、NumPy 2.2.6、netCDF4 1.7.2、xarray 2025.1.2、Optax 0.2.8、psutil 7.2.2。每个 rank 绑定单个 CPU。下表记录的是已执行的研究作业，不能向原目录重交。

| Slurm | 执行提交与资源 | 本机原件 |
|---|---|---|
| `17767748` | `96a4607c791ab600ef01242273b155d3d3a8c83d`，`cnall` 1 节点 ×20，时限 4.5 小时 | `B/site/submit-01.command.txt`、`B/site/close-01.log`、`B/review/gate-01.json` |
| `17769158` | `d5cc91a518643071db7ac99af69e2d2ca0df9768`，`cnall` 4 节点各 6，实际提交用 `--time=06:30:00` 覆盖脚本缺省值 | `B/site/submit-02.command.txt`、`B/review/gate-02.json`、`B/seals/17769158-records.tar` |

免费预检先后发现三份模板缺失、两年带符号回执键名不符。补齐输入模板、改为读取 `closed` 后复查原封包。恢复预检用 103.0-095.0 的 1961–62，两个执行器比较 78,699 个值，采集开关比较 131,865 个值，均零位差。只修读入、缓存、调度和凭据，物理与原门限不变。原有 141.0-075.0 跨平台 `READY=false` 继续保留。

首作业出现读盘等待、可用内存下降、一条进程终止，缺少单独证明 OOM 的证据。满足用户授权条件后正常取消。40 个已领站中完成双程 14、物理退出 7、未封存 19。已封存的 21 个新站与此前复用的 21 个历史站是两个集合。[recovery.partition](recovery.py) 仅纳入 19 个中断和 562 个未领站，都从头独立冷启。[recovery.sh](recovery.sh) 固定 24 个 rank、同一个 `srun`、`--wait=23400`、无自动重排。复用时钟轴、及时释放上下文、降低单节点并发。每站单独落 `start.json` 和日志，`evidence.zip` 校验后才封存 `terminal.json`。只按有完整摘要的终态计数。首作业和恢复作业的明细都保存，十进制计费按主分配 elapsed × 核数 ÷ 3600 × 0.05 元，步骤和子进程不重复收费。账户横幅不能作为实付账单。

实际限额按容量和条目各自的已用、软限、硬限、有效宽限、文件系统可用量和现场写入检查。硬限为 0 沿用未设置语义。每 rank 保留 `capacity-*.json` 与 `quota-*.txt`。执行时按整项最坏开销 8.651 元和已批准 9 元核对，参照估算不含在这笔分配内。

### 只读样例与恢复

在注册研究树运行下方命令。`restore` 依据 `readback` 的包名重验取回 SHA、站点身份、执行版本、物理清单和文件成员，在临时目录恢复一站的完整封包、起始与终态回执和日志，再读日表、年末 47 项状态、次年首日 7 项投影。退出站只返回退出证据。进程结束前移除临时副本，不做积分。它只接受本批新运算的训练或开发站。旧 21 站沿用 `population.json` 的 `reuse` 及原实验归档。实际复核见 `B/review/restore-01.json`。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$B = "$root/outputs/research/compact-physics/20261228-compact-669"
$G = 'research.compact_physics.global_validation'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_DATA_ROOT = "$root/data"
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
conda run -n ORCJAX python -B -c "import sys,jax_orchidee; print(sys.executable,jax_orchidee.__file__)"
conda run -n ORCJAX python -B -m "$G.restore" "$B" 003.0-077.0 17767748-dev-01
conda run -n ORCJAX python -B -m "$G.restore" "$B" 249.0-115.0 17769158-train-22
conda run -n ORCJAX python -B -m "$G.restore" "$B" 267.0-109.0 17769158-train-22
```

实际读取复核的是封存和重启所需的物理状态，不能由单独的 7 项投影重建整柱。未来若要推进时钟，必须独立核对原版本、实际开关、输入、数组布局、时钟、年初重置和 journal，先做原样重启对照。本轮封包没有可发布的半小时教师序列。

### 重建结果表

[archive](archive.py) 和 [evidence](evidence.py) 各自核对传输、封包、时钟与有效配置，`review/checked` 保留每个包的核验结果。`review/oracles` 有按角色分组的独立年均和论文年末，`review/native` 为当前完整 JAX，`review/history` 只含训练或开发历史。`review/pairs-02` 保存同日和年界明细，`review/driver-match-01` 与 `review/platforms-01` 单独检查驱动与冷态。不可混用中途快照。完整原件及所引用的既有只读资产须沿原目录提供。

以下命令用新目录重建终表，不触发模型。`certify` 还复验全部传输包、主分配、配额回执、24 条结束记录及跨作业站点互斥，需要磁盘读取时间。表中某字段为空表示无该证据。只看数值时可直接查 `review/final/stations.html` 或 UTF-8 制表符表 `overview-669.tsv`。

```powershell
$review = "$B/review/final"
$D = Join-Path $env:TEMP ("compact-review-" + [guid]::NewGuid().ToString("N"))
$watch = (Get-Content -LiteralPath "$review/summary.json" -Raw | ConvertFrom-Json).source
$measurement = 'e0086a0675e01a90615dc0e7e650bdc316953b80a9823fc796c4c9908e54cda3'
conda run -n ORCJAX python -B -m "$G.synthesis" "$root" "$B" "$B/site/$watch" "$D" --final
conda run -n ORCJAX python -B -m "$G.budget" "$root" "$B" "$D" --measure-pin "$measurement"
conda run -n ORCJAX python -B -m "$G.outliers" "$root" "$D" "$D"
conda run -n ORCJAX python -B -m "$G.inspection" "$B" "$D" "$D"
conda run -n ORCJAX python -B -m "$G.fallback" "$D"
conda run -n ORCJAX python -B -m "$G.anchors" "$root" "$D"
conda run -n ORCJAX python -B -m "$G.viewer" "$D" "$D"
conda run -n ORCJAX python -B -m "$G.certify" "$B" "$D" "$B/site/r1-close-01.log"
conda run -n ORCJAX python -B -m "$G.reference_plan" "$B" "$D"
Get-FileHash -LiteralPath "$D/stations-669.tsv","$review/stations-669.tsv"
```

在同一环境可按 `tests/test_compact_global_*.py`、`tests/test_compact_paired.py`、`tests/test_compact_quota.py` 复核边界条件。`B/site` 对应操作留有命令与原始记录，`B/seals` 的同角色 tar 可按 `cost-per-site.tsv` 的 `tar`、`member` 和 `pin` 寻址。不要撤掉原检出、共用数据、依赖和 Git 对象，未验签、唯一或有消费者的材料均需保留。

[reference_plan](reference_plan.py) 用 `verified.json` 的摘要重读终表、估算及缺口，逐站核对集合并拆成互斥组。`reference-scope.tsv` 逐站标组，`reference-options.tsv` 的日量费用只计十列缺口，`review_january` 与 `review_control` 保留已有十列，若需同输入重放另估。独立物理 150 站只作一组，不根据结果拆分。每组的半小时字节数按组内全部站估，与日量缺口采用不同分母。另见 `reference-plan.json` 中已有日量全能复用时的成本情景。均无提交授权或自动化执行入口。

[图件脚本](visuals.py) 取三次独立比较的有效分母，均绘出 669 格点。丙行从全部十列配对中区分年首输入相符和待核两组，分母仅取相符组，和离线查看器一致。底图仅用原始气象网格的陆地标记。用上述环境执行 `conda run -n ORCJAX python -B -m "$G.visuals" "$B" "$D" "$D/figure" "C:/Users/admin/.codex/skills/nature-figure/scripts"`，需 Matplotlib、Microsoft YaHei 和该目录的面板检查工具。
