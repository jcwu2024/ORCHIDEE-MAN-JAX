# D7C 保留开关的复算与交接

[发现和处理顺序](HYBRID_EVENTS.md) · [复算案例](SWITCH_CASES.json) · [运行目录](switches) · [原参准入边界](ECO_HANDOFF.md)

## 证据和适用范围

本次只读其他树固定版本。Compact 研究树从 `7cf94add` 启动，运行时新增诊断尚未提交，运行回执如实记录基线 HEAD、状态及逐文件 SHA-256。前缀运行的三个诊断源文件与 `57d6262f` 完全一致。此后的十次运行使用的各文件与 `457d71ff` 完全一致。前缀之后把单日状态读取扩展为支持多日数组。两版均按原时钟逐项核对。回读和画图脚本固定于 `e92f5e8f`。所有运行沿用 `jax_orchidee` 树 `6219279e75803ed1d36847771e56e18689a55001`。无其他分支的切换或补丁。

**范围固定。** `joint_ac0e292d/fit/C-01` 为 D7C 训练末步 280。只加载其 `network.npz`，由 D4 冻结包恢复归一化并核对。与 D7C 既有梯度包的网络指纹一致。对 D9 仅用 `atlas_f5e254c1/fit/epoch-001-01` 已完成 92/92 更新的元数据核实模型、训练成员、批次和源码。`atlas_f5e254c1/ecology/D7C-01` 是 D7C 在 141 的已存导数。D9 训练权重、训练目标、封存及独立留出数据均不需要。本研究树上的公共路径、D7 冻结审阅 `a57d8bd6`、D9 固定审阅 `304a3968`、实际 D7C `1c0b57ba` 及 D9 首轮 `cad09c78` 的 22 个文件及 2 个读标文件逐项相同。模型为 `m96_soil`，归一化指纹相同。此核对未覆盖 D9 之后的改动或优化器轨迹。

| 站点 | VCMAX25，µmol CO₂/m²/s | MAINT_RESP_SLOPE_C，K⁻¹ | ALLOC_MIN | RESIDENCE_TIME，年 | 固定 ARJV |
|---|---:|---:|---:|---:|---:|
| 141.0-075.0 | 65.811563 | 0.0069761 | 0.3901937 | 6.0595813 | 2.39448981974 |
| 319.0-073.0 | 69.5367798 | 0.0302905 | 0.3977109 | 74.9012075 | 2.31308787648 |

两站各自前 390 天的六列原参日量均与冻结预测逐位一致。原参来自已登记 D7 输入的 `paper`、`effective`、`checks` 与初始包，含论文配置指纹。每站使用自己的 `initial.npz`、首段 `half-1965.npz`、时钟 0、建群前空列、seed 与论文驱动。只在模型自身的轨迹内延续。旧物理标签仅用于观察和单日辅助损失。D7 已有网络输出缺少逐时层状态，故两站各恢复一次原参第 1–390 天，另从第 390 天末局部延续 28 天查周转。未另跑全年扰动、50 年网络或 D9 任务。

## 实际调用和分支分类

相对路径 `M` 指 `research/monthly_coarse_graining`，`J` 指 `jax_orchidee/sechiba`。Fortran 文件来自主树 `fortran_source/ORCHIDEE/src_sechiba` 和 `src_stomate`。表中网络门控是 Hybrid 自己的设计。原物理的式子和诊断的单项输入替换要分别看待。

| 位置与来源 | 实际判据与梯度意义 | 本次观察 |
|---|---|---|
| D7 `joint_fit.py:185–225` 和 D9 `atlas_fit.py:96–103,147–204`、`M/large_check.py:15–19`、`large_loss.py:49–80` | joint 目标进入 `large_loss.unroll`，首日 `large_model.hybrid_first`，随后 `hybrid_continue → scan → advance(signed=True)`。训练对网络参数树 p 求导。四个生态量作为输入另测 | 这里没有使用 conditional 的规定冠层路径。D7C 的局部延续保留原检查，重算的无采集对照关闭 trace 和 remat，另核对已存 signed 日量 |
| `M/multisoil_net.py:12–18,39–76`、`large_boundary.py:69–75,115–119`、`daily_boundary.py:58–85,136–153` | 九种矿质土属性影响网络偏置。USDA 2 为零基准。土类索引、时间编码、天气、盐度为固定输入。气象编码不读生态参数。记忆读旧冠层、根和供水 | 319 的土壤投影不提供梯度信号，公共网络头仍能改变判别。141 使用实际土类特征 |
| `M/rooted_boundary.py:65–96,114–138`、`root_replay.py:15–26`、`hydrol.f90` 的 hydrol_soil 6584–6601、6641–6673 | wet > 0 取 sigmoid 量，否则置零，真跳变。首层无根，旧根为零的层保持零。胁迫为 clip(profile/0.8,0,1)，饱和是折点。旧活层的候选和 T > 0 才归一，全干保留旧根。归一化时旧权重只决定该层有无资格。权重值和存在标记都进入次日解码。有效层最大 logit 还进入分类损失，最大值换层可有折点 | 固定支持时权重对未截断湿度的列导数为 (δᵢⱼ−rᵢ)/(0.8 T)。全干不走此除法。首层和失活层的剖面仍进碳过程。监测供水、支持和剖面三个量 |
| `M/large_model.py:42–75,84–127`、`daily_reduced.py:63–80`、`compact_prepare.py:126–140,208–225`、`daily_boundary.py:175–181`、`hydrol.f90` 的 hydrol_var_init 4101–4136、`diffuco.f90` 的 diffuco_main 470–622 | 每年时钟固定，重设根剖面，按当时生物量重算淹水并置季节首调标记。月、周记忆的首调还检查旧值是否空。上一时次 humrel、qsurf 进入下一时次光合，同步 growth 和土层量进入碳。年度触发日不能由生态参数移动，淹水系数可以 | 首日建群单列。第 366 天两站恢复根层，四方向均观察到跨年淹水切向。状态控制试验见 `roots-01` |
| `M/daily_canopy.py:51–168`、`J/diffuco.py:2374–2394,2515–2524`、`diffuco.f90` 的 diffuco_trans_co2 2341–2377 | LAI > 0.01、覆盖和最大覆盖、短波、入口 humrel、温度窗口联合激活。短波和固定气温史决定的生长温度在本试验不随生态倍率变。供水与植被状态可跨门。非活跃行的安全操作数只用于未选中行 | 319 跨过供水门。生长日最小入口 LAI 大于 0.77。未见 0.01 门被扰动触发。VPD 上下截断和 Vc 水分下限在激活时次未见，气孔水分下限有激活 |
| `J/diffuco.py:2658–2668,2741–2774,2903–2951`、diffuco_trans_co2 2503–2558、2705–2832 | LAI 到达层下界即按整个层宽积分，存在跳变。两候选均有效时选较小同化根，切换一般是连续折点。三次根有效性和回退是单独分支 | 两站均有整层跳变。第 2–390 天实际积分的 74,178、42,293 个时层两候选皆有效，回退数为零。扰动下层数变化会连带改变掩码，不能误当作求根失败 |
| `M/compact_carbon.py:127–173,183–221`、`negative_gpp.py:16–34,114–122`、`carbon_pilot.py:64–87`、`stomate_resp.f90` 的 maint_respiration 213–230、291–320，`stomate_npp.f90` 的 npp_calc 294、332–387、447–530、542–588 | 按源序折叠有符号半小时 GPP。负日分派与日值严格为正才按器官抽取是两个条件。需求对比 0.8 GPP 为折点，负库存补记有阈值。半小时呼吸温度系数是否截断由 maintenance_uncut 指示，不能用它判断 80% 上限 | 两站在 389 个建群后日窗有 75、82 个负半小时，均无负日。80% 上限在正日分别命中 14、31 天。亚日系数未截断。319 有 151 个储备补记日 |
| `M/compact_carbon.py:119–124,198–212`、`carbon_pilot.py:30–48,73–82`、`stomate_alloc.f90` 的 alloc 624–817 | 周水、月温湿、资源最小值、叶分配上下限和正负分配率多为连续折点。LAI 大于 12 的叶转木是离散支路，细根份额保留有符号残差 | 319 叶份额下限命中 180 天，含零可分配碳日，不能等同于 180 次有效碳响应。两站未见 LAI > 12、负细根份额或叶份额上限 |
| `M/carbon_pilot.py:51–61,81–110`、`feedback.py:32–36`、`stomate_vmax.f90` 的 vmax 197–310、320–356，`stomate_turnover.f90` 的 turn 577–655、841–921，`lpj_gap.f90` 的 gap 220–284 | 新叶质量与年龄组存在阈值，龄组份额和迁移量各自与 10⁻⁸ 比较。周转按迁移前叶龄严格大于 365 天启用，联动叶、根和果。日末潜在 Vcmax 的叶龄效率是分段连续式 | 最先触发第 4 组。VCMAX25 的扰动改变过新叶分配是否为正，未见所测倍率移动龄组存在、迁移门或 365 天周转日。其余分支仅按实际观测范围陈述 |

**训练专属部分。** `M/projection_fit.py:87–108`、`daily_joint.py:37–61` 和 `rooted_boundary.losses` 将五项碳和十项边界损失组合。标签的湿度、供水分类掩码及条件损失分母固定。另有优化器范数裁剪和检查失败不更新的控制流。上述分支不会给物理前向增加可学习的生态斜率。训练统计的零日漏报计数亦不等于可导损失。D9 `atlas_data.py:194–237`、`M/multisoil_cache.py:65–77`、`daily_fit.py:64–76` 将供水与比湿标签对齐到步末。偏置试验实际调用十项损失，只报告局部项，不代表 50 年联合目标或更新方向。

## 导数检验和证据分级

参考 Sun、Guo、Dong、Lin 的 [PlaSTiC 预印本 v1，第 4.4 节](https://arxiv.org/html/2612.18269v1#S4.SS4)。[补充 5.2](https://arxiv.org/html/2612.18269v1#S5.SS2) 保留每步重新求交换系数的非线性前向，只在线性化中省去交换系数变化项，仍传播隐式输送。[补充 5.3](https://arxiv.org/html/2612.18269v1#S5.SS3) 针对 Kuo 闭合中小容量导致的导数放大限制特定因子，保留其他方向。这两种手段有各自的方程依据。这里直接出现湿度从零到非零、有效根集合变化、整层积分和扣款对象更换。同一档内冻结某项切向并不能表达换档的有限响应。

沿用[补充 5.5](https://arxiv.org/html/2612.18269v1#S5.SS5) 的分层思路。原文式 (66)–(68) 检查在线物理的 FP64 原始导数，关闭 Kuo 导数限制，针对近海冰阈值的初始扰动有特定掩码。式 (69)–(70) 单独检验业务近似线性化与其伴随，并核对编译执行和检查点重算。这里不移植其掩码和数值容差，所有目标保留原标准，事件单列。

1. 对原始 AD 用 CPU FP64。四个单位方向，原步长 10⁻⁵、10⁻⁶。普通前向为中心。逐日计算左差、右差、中心差，再取窗口平均通量和末日 AGB、BGB。每项目标容差是 10⁻⁶ + 10⁻⁴ max(|JVP|, |FD|)。扩展步长 10⁻⁸ 至 5% 做诊断，不能代替两档原结果。12 个窗口重叠，不能按独立样本算通过率。
2. 对每列逐日向量单独计算 Δ = y(1±h)−y(1) 和 L = ±hJ。Ψ = ‖Δ‖/‖L‖，R = ‖Δ−L‖，E = R/‖L‖。相邻尺度经验阶为 log(R₁/R₂)/log(h₁/h₂)。分母为零或余量不支持取对数时留空。先看事件和左右方向，再解释二阶区间与小步舍入。不同单位不做混合范数。
3. 九个无采集窗，四方向、同一固定种子生成的两个归一化随机输出向量和末日 AGB 投影，对比 ⟨Jv,w⟩ 和 ⟨v,Jᵀw⟩。此处使用同一原始算子，随机数种子为 261218。最大相对差约 1.06×10⁻¹³，按 ‖Jv‖‖w‖ 归一的差小于 2×10⁻¹⁵。内积一致只说明代数转置一致。
4. 本轮无近似导数。若后续确有持续同侧放大，先证明原非线性轨迹、分支和预算不变，再单独构建配对的近似切向与伴随。按相同重放、精度及检查点做内积和重算一致性检查。最后在实际步幅、训练更新方向和独立参数扰动上检验方向、大小、目标下降及长期库存。原始 AD 的差分通过、近似算子的内积通过、实用扰动通过三项独立给结论。

**观察与因果控制。** `readout.observe` 只在独立单进程的 JAX 跟踪作用域读取原函数结果，额外复算碳账以捕获进入年龄迁移的值。两站逐日复算碳向量最大差为零。在 `masks-01` 对两站逐日固定前态的回放中，两站各有一个日量数值与原轨迹不同，最大绝差 1.78×10⁻¹⁵。`bias-01` 的 13 个独立单日对照最大绝差 3.06×10⁻¹⁴。带开关观测的 28 天窗口另对无观测的普通入口，不声称全图逐位相同。`brackets.change_one` 只在指定日对一个 wet 输入，或对层积分收到的单一日初 LAI 做输入替换，另一侧完全保留相同调用但禁用替换。单项替换前的历史、当天预报 wet、amount、记忆、LAI、Vcmax 和淹水相同。四个湿度恢复试验和次日独立试验均检查了禁用替换时的原入口对照，六列日量最大绝差 2.43×10⁻¹⁴ 以内。后续可自行变化。夹逼只报告一个局部变号区间，不假设全程单调。跨档两侧并非同一倍率，单项复放严格保持一侧倍率。未将反事实轨迹输入任何训练或默认入口。

## 验证与资源

- 诊断在本机 ORCJAX、CPU 20 单核、JAX 0.10.1、FP64 下逐批运行。11 批共 338.17 CPU 秒，批内墙钟合计 350.45 秒，其中生成中间表示和编译共 278.08 秒，等待计算完成的调用共 42.07 秒。单进程峰值 718.32 MiB。未新增整段网络评估、D9 作业或训练。
- 物理和网络调用方、诊断与读档的定向测试分三组执行，50、43、5 项通过。三组合计 868.33 CPU 秒，峰值 4,452.50 MiB，另计于模型诊断之外。不含反复读档、较早子集和编辑时间。20 个涉及的 Python 文件均通过 Ruff 检查和格式检查。
- 原始 11 批、图与表共 107 个文件，43,012,664 字节。复制到临时目录后，独立重建 22 张本批结果表，另引用已存的两站预测生成 2 张长期背景表。24 张表共 14,309 行，表和图均与原件逐字节一致。189 个版本与源码路径组合按 Git 文件内容和回执核对。归档顶层另存索引、检验结果与文件清单。完整性检验不增加物理或同化资格。

## 复算

在本工作树根目录运行。表可仅靠 NumPy 与归档中的固定文件重新计算，无须启动 JAX。加 `--context` 才读取原 D7C 两个训练站的既有 signed 预测和已报误差，不读取任何参考目标。图另外需要 Matplotlib 和中文字体。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$work = Join-Path $env:TEMP ("check-switches-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $work | Out-Null
$env:MPLCONFIGDIR = "$work/mpl"
conda run -n ORCJAX python -B -m research.compact_physics.checks.readback_switches_20261227 $root --context --export "$work/tables"
conda run -n ORCJAX python -B -m research.compact_physics.checks.plot_switches_20261227 $root "$work/events.png"
```

[回读程序](checks/readback_switches_20261227.py) 先验每批回执、文件与重启依赖，再重算日序、逐层失活、差分、Taylor、内积和单项复放。输出仅新建。归档目录为 `outputs/research/compact-physics/20261227-hybrid-events`。其中 `tables` 的表与各自原始数组分开，`events.png` 为图，`README.md` 给出表目录和按证据排序的建议。D7C 已有长结果的列序和年末误差取自固定版 `joint_eval.py:65–71,109–129`、`large_eval_core.py:239–246`、`expand_baseline.py:205–224`。只在完整 JAX 参照的已报年末差上引用数字。前 390 天的原训练物理逐日和层权重对照来自 D7 的原 Compact 监督块。日 GPP 对照列直接将原标签的 48 项求和，用于区分零日及通量量级。JVP 和左右有限差分使用模型原序日量。

### 最小单例

`roots-01/dry_root_33.npz` 单独包含自然两侧日量、单项复放前后日量、原始和实际供给吸水算子的湿度判别、末根、日内供水、GPP、分配扣款、碳库及记忆。相同结构的 `last_lit_174.npz` 覆盖另一个案例。下面只读归档并核验哈希。

```python
import json
from pathlib import Path
from research.compact_physics.checks import readback_switches_20261227 as rb
spec = json.loads((rb.HERE / "SWITCH_CASES.json").read_bytes())
archive = rb.Archive(Path("E:/ORCHIDEE-MAN-JAX"), spec)
for key in ("dry_root_33", "last_lit_174"):
    a = archive.load("roots-01", key)
    d = archive.runs["roots-01"]["isolated"][key]["delta"]
    for field in ("plain", "forced.obs"):
        print(key, field, rb.score((a[field] - a["opposite"]) / (2*d)))
```

下面复算四个偏置案例的湿度分类项变化和当日 GPP 绝差变化。用同一 `archive`。偏置是第五个探针方向，湿度分类项是十项辅助损失中的第二项。这里只读已存的单日试验及两站前缀。

```python
for case, sign in [("141.0-075.0_322", 1), ("319.0-073.0_177", -1),
                   ("319.0-073.0_327", 1), ("319.0-073.0_367", -1)]:
    site, day = case.split("_")
    ref = archive.load("prefix-01", site)["physical_daily_gpp"][int(day)-1]
    b = archive.load("bias-01", case)
    i = archive.runs["bias-01"]["steps"].index(0.01)
    side = "plus" if sign > 0 else "minus"
    loss = b["score.aux_" + side][4, i, 1] - b["base.aux"][1]
    gpp = b["score." + side][4, i, 0]
    print(case, loss, abs(gpp-ref) - abs(b["base.obs"][0]-ref))
```

### 可直接复用的筛查

`screen_water` 只接收数组，不碰数据目录、网络或参考目标。输入连续 n 天，包括一个对齐时钟用的前导日。形状为 (n,48,11) 的湿度判别、湿侧量和**步末**根权重，(n,11) 的已执行年界重置的日初根，(n,48) 的步末供水，另给后 n−1 天的 (n−1,48) 布尔光合激活和带符号半小时 GPP。只拿到日末根时，先用匹配版本的 `root_replay._step` 按日初根、wet 和 amount 恢复步末根，并与真实日末根和供水做零改动对照。不要从日末根猜失活时刻。

```python
x = archive.load("prefix-01", rb.D)
flags = rb.screen_water(
    rb.D, 1, wet=x["wet"], amount=x["amount"], entering=x["entering"],
    root_steps=x["root_steps"], h=x["h"],
    active=x["living_active"], gpp=x["living_gpp"],
)
print([(e["day"], e["slot"], e["next_day"], e["next_slot"])
       for e in flags if e["event"] == "sole_source_and_active"])
# [(308, 48, 309, 1), (327, 40, 327, 41)]
```

`loss` 表示一次真实权重转零，`sole_source_and_active` 表示一个日内只有一次光合激活且前一步只有一层供水。第一个时间戳始终表示供水更新，后一时间戳表示可能消费该供水的下一步。前导日自身的失活不计。最后一步没有下一日可查时，下一步光合和 GPP 留空。该筛查不把候选解释成实测梯度失配，不包含 LAI 和日碳判断。对新窗口另查 `inventory.events` 的 `layers`、`sign`、`credit`、`cap` 和 `age_turn` 等。若在 D9 复用，传入 D9 自己的数组和从 1961 年起的连续日号。

### 需要重放模型时

沿用当前 ORCJAX 和本地单核。前缀已存，示例将其复制到新批次，保留原件。下例只重放两处门限的固定前态日碳对照，不会更新旧结果。其他步骤按清单的 `runs.*.module` 选择。调用 `baseline` 无需 candidate。除 `coupling` 使用 `roots-01` 及其报告散列外，其他后续步骤都接受 `prefix-01` 和前缀报告散列。重算独立系列时，前缀和根系批次在新目录依然命名为 `prefix-01` 与 `roots-01`，并使用各自新回执的 SHA-256。不要覆盖任何已存在目录。

```powershell
$env:TEMP = $env:TMP = $work
$env:PJRT_NPROC = '1'
$env:JAX_ENABLE_X64 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_DATA_ROOT = "$root/data"
$env:ORCHIDEE_OUTPUT_ROOT = "$work/outputs"
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
$parent = "$root/outputs/research/compact-physics"
$z = Join-Path $parent ("switches-repeat-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $z | Out-Null
Copy-Item -LiteralPath "$parent/20261227-hybrid-events/prefix-01" -Destination $z -Recurse
$pin = '568355079e6a1029e4ce9e76ba21668d46ca1db9a6cb5ad42c83f84dd07b4254'
$run = "ledger-repeat-" + [guid]::NewGuid()
conda run --no-capture-output -n ORCJAX python -B -m research.compact_physics.switches.ledger --root $root --output "$z/$run" --cache "$work/compile" --cpu 20 --candidate prefix-01 $pin
```

### D9 最小补录

建议在 D9 自己的既有推演或后续获准局部检查中复用 `switches/readout.py` 的观测口径和 `switches/metrics.py`。本次读取类只允许这两个 D7C 案例。不得拿 D7C 日末状态续接 D9。若能由只读输入和检查点确定性重现，只需保存指纹、日初全状态、事件台账与零改动逐日对照。缺乏可重现性时同时保留以下数组。

- 权重和归一化指纹、站点、驱动、时钟、原参、方向与步长。对照用本版本自身的完整前一日末状态，包括 plant、记忆、根权重、humrel、qsurf、淹水和时钟，年度初根另存。
- 候选日 48×11 的 wet、amount、先前根支持和归一化总量、步末 humrel 与 growth。这些可从日初根和两组 48×11 阵列重放。保留时次错位核验所需的入口 humrel、qsurf、短波、光合掩码与半小时带符号 GPP。
- 日初 LAI、层界、实际层掩码、限制类型与回退。日尺度留存有符号 GPP、需求、储备、负库补记、分配、周转、六列日量和碳余量。若读年度入口，记录重置前后根和实际入口供水。
- 先选 319 的第 177–178、308–309、327 天和 141 的第 373、390 天作同钟对照。另按自身事件抽取“仍有其他活层时某层消失”“当天只剩一次光合”“近 LAI 层界”各一例，加无根层和暗时对照。先比无采集和零改动，再从相同前态做原步长双侧及实际候选步长。没有触发就报告未见。已有训练结果不因该建议变更。
