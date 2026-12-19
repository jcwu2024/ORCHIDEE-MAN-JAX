# 近零正叶碳、静态占据 PFT14 的候选物理域扩展

## 候选范围

此候选由 [PANEL_DOMAIN.md](PANEL_DOMAIN.md) 的原失败诊断引出，
仅评估源驱动的正但极小叶碳域。原冻结 compact 模型、失败回执、训练标签、
面板选择和分母完全保留。候选实现位于新文件
[leaf_tail.py](leaf_tail.py)，验证入口
[leaf_tail_check.py](leaf_tail_check.py)，仍使用同一原物理包和相同初始气象。

- 对普通原本合法碳状态调用原 `compact_carbon.carbon_step`。
  若原正叶碳实际跨过 `min_stomate=1e-8` 到仍可表达的正叶碳，且
  真实折叠日 GPP 恰为 0，或入口叶碳已近零，则走独立候选尾部日碳计算。
  常规正叶域在此候选中直接使用原函数；原正叶的其他异常不会被允许运行。
- 候选要求静态占据的 PFT14 非 DGVM、恒定死亡率、非 LAIdev、有正心材、
  入/出叶碳均为正且在原 JAX turn 的相对化有效范围
  `>= sqrt(finfo(float64).tiny)`，叶龄分数继续非负和归一；
  真实 GPP 必须为零，入口 LAI 不超过原 C3 0.01 门，
  入口叶与植被、LAI关系须一致。所有原有限性、库存非负、叶龄分数和、
  心材、水源、参数、LAI及输出有限性检查均保留。
  恰零叶、未表征叶碳、负 GPP 或近零叶时的正 GPP、空叶分数、零心材及
  其他原不支持情形仍产生原硬检查失败。
- `leaf_tail.day` 是专门零 GPP 的源驱动日分支：
  `npp_calc` 零分配时储备承担维持呼吸，原负存量矫正；
  叶碳大于 min_stomate 时更新 frac，否则保留 frac；
  `lpj_gap` 常数死亡、`turn` 正叶存量的叶龄周转及相对基数，
  果实周转、木质转换和年龄；`vmax` 迁移与总分数门后归一化。
  滤掉无效分母的仅是源规定的未激活分支。极小正叶使用正叶相对量
  周转，避免叶碳尺寸的无必要除法。
- `leaf_tail.carbon_step` 复用原 `fold`、`relax`、
  `maintenance_parts`、`biomass` 和 `feedback.canopy`
  保持原物理入水、温度记忆、分配限制及碳参数含义。
  `leaf_tail.advance` 复用原 `compact_model.half_hour` 与
  `compact_prepare.reset` 完成物理水热和年度边界，保持原 checkify
  时钟、能量/水、植物域、活体碳及全部闭合检查。
  `leaf_tail.integrate` 可供独立候选物理全程入口调用，
  原入口仍旧使用原物理分支。

## 源依据

原 Fortran 参考：

- `src_stomate/stomate_npp.f90::npp_calc` 332–387、447–530、
  542–588 行，零分配储备、实际负存量矫正、叶龄分数更新严格
  `biomass_leaf > min_stomate`。
- `src_stomate/lpj_gap.f90::gap` 231–240 行，非 DGVM 常数死亡率。
- `src_stomate/stomate_turnover.f90::turn` 577–655、841–925 行，
  正叶存量用于比例更新而与 min_stomate 大小无关，树木果实及木质周转。
- `src_stomate/stomate_vmax.f90::vmax` 197–310、320–356 行，
  叶龄、迁移及总叶分数有效门。
- `src_parameters/constantes_var.f90` 177 行为实际
  min_stomate=1e-8（近零浮点 epsilon）；
  `src_sechiba/diffuco.f90::diffuco_trans_co2` 2338–2384 行
  非 LAIdev 同化硬门 LAI>0.01。
- 两站实际材料化 deck 为 `PFT_TO_MTC__00014=2`、
  `PHENO_TYPE__00014=1`、`SENESCENCE_TYPE__00014=none`、
  `STOMATE_OK_DGVM=FALSE`、`LPJ_GAP_CONST_MORT=TRUE`，
  对应 `constantes_mtc.f90` 74–84 行 MTC2 常绿阔叶、无叶物候启动；
  `pft_parameters.f90` 343–357 行映射树种物候；
  `stomate_lpj.f90` 1224–1319 行 DGVM kill 和建立门在该配置下关闭。

原主包独立日内核对照使用
`jax_orchidee/stomate/carbon_kernels.py`：
`npp_closed_update` 3966–4070，
`npp_leaf_age_sla_age_update` 4072–4245，
`gap_mortality_step` 4971 起的常数死亡分支，
`turnover_leaf_age_fall` 4495–4634，
`turnover_tree_fruit_and_sapwood` 4724–4792，
`vmax_step` 7903–8068。
验证将实际站点 entry 核心状态、fold 出的原 GPP 和维持需求、
原资源限制和相同物理参数映射到一个占据 PFT14 加惰性裸土槽，
常数死亡时无效的长期状态量不参与实际死亡计算。
比较逐日 21 核心碳、LAI/Vcmax、GPP/NPP、两类呼吸、死亡与周转，
叶碳小值还使用纯相对误差门，以防绝对 1e-8 掩盖整个叶池。

## 局部初步实测（原首失败日）

同一首失败日源输入，不修改状态与气象。候选保留实际正但近零叶值。

| 训练站 | 候选出叶 | 原主包局部源日核出叶 | 碳/通量最大绝对差 | 四参数JVP最大差 | 标量VJP最大差 |
|---|---:|---:|---:|---:|---:|
| 219.0-109.0 | 9.786491055754304e-9 | 9.786491055754304e-9 | 2.27e-13 | 3.47e-18 | 2.35e-25 |
| 221.0-107.0 | 9.939531108761781e-9 | 9.939531108761783e-9 | 5.55e-17 | 3.47e-18 | 2.31e-25 |

两个独立首失败日单步验证的 CPU16 进程峰 565.36 MiB。
该证据确认实际跨越 epsilon 的首日物理尾部正叶计算与原主包日内核一致。
完整候选轨迹和正常路径/多参数验证继续独立记录。

## 原数值门的对照说明

首轮 219 六年 base 的候选物理模式通过原所有硬检查和闭合，
原入口在第1855日失效，候选进入正叶尾部后继续至第2190日。
首1854日普通前缀所有浮点日字段最大差 3.242e-9（非逐位相等），
在既有绝对 1e-8 比较门内。候选末叶碳 6.239e-17，
仍为正且可表达。
但首轮 vc90 和原公共前向的普通前缀中，第439–442日的
`ledger.heat_min` 有 4 个浮点值超过原 1e-8 门，
最大绝对差 2.7682e-8；此次检查明确失败。
因此扩展验证的最终脚本增加原 advance、使用同样诊断输出结构的零改动
控制，以及完整逐字段差异及首发生位置的记录，仍使用原 1e-8
绝对门和原离散值要求。跨门结果作为失败证据保留，
不给数值阈值增大或将其视作通过。
原首轮结果目录 `shared_20261219/leaf_tail/219.0-109.0`
中保留已经写盘的 base 证据，新的验证目录单独生成。

## 保留普通入口精确前缀的组合流程

由于候选整图的普通路径在个别参数下产生原数值门外的误差，
另实现 `leaf_tail_check --combined`，不把这条完整候选新图的普通
部分作为已等价物理教师。

1. 先同步运行定义不变的原 `compact_model.integrate` 全程，
   保留真实 checkify 错误并定位首次 `carbon.valid=False`。
2. 从原检查点使用原公开入口重新运行到失败前一日，并要求成功通过
   全部原 checkify 和闭合。此处严格要求其全部日字段与原失败调用中
   相同合法前缀逐元素完全相等，原失败执行中的后续状态不被使用。
3. 从该精确合法末列调用原 `advance` 单日检查及
   `panel_domain.causal_day` 谓词读出。必须再次真实抛出原错误，
   同日字段和先前原调用精确相等，唯一失败的最底层谓词为
   end_stock.leaf_positive（连同其复合 original）。必须实证
   入口叶碳大于零、出叶碳正且 <=1e-8、当日 GPP 精确为零。
   原首失败日及其独立检查的完整证据持久保存。其他异常明确拒绝切换。
4. 单独从这个合法前缀状态开始候选剩余日序列，第一天候选有效
   标志必须为真，原错误日标志必须仍为假，其余数值和离散字段按原固定门。
   整段候选继续使用全部硬检查。合并合法原前缀与候选尾部，
   重新计算全时钟、活体碳、NPP、水、能量及末状态闭合。
   所有实际尾部日再次条件式逐日调用主包日核，并在首尾跨越后再评估 AD。
   组合输出与所有原失败证据隔离，仍为诊断候选。

首轮验证脚本 SHA `d8e8a2f2a33f7ebfb90afe00917fc93e8eaf8161f4a2807a75d431c3ffa412c2`
的完整源已存到 `shared_20261219/leaf_tail/source/`，
后续组合方法增加在同一独立验证入口，候选物理模型数学函数保持原候选版本。

## 六年整图候选实测

两训练站均从冻结面板各自的原初始状态及 2190 日气象起步。下表前缀
为新候选整图对原合法普通入口的严格比较，绝对差门为 1e-8，离散字段
须完全相等；尾部则将实际候选日入口、参数和折叠日 GPP 固定后调用主包
日碳内核。各参数下原 ordinary 与仅增加诊断输出结构的原 readout
控制逐元素完全相等。所有候选均通过自身全 2190 日硬检查和闭合。

| 训练站 | 参数臂 | 原合法日数/候选合法日数 | 普通前缀最大绝对差及判定 | 候选尾部逐日内核数 | 尾部最大绝对差 | 尾部叶碳最大相对差 |
|---|---|---:|---|---:|---:|---:|
| 219.0-109.0 | base | 1854/2190 | 3.24e-9 通过 | 336 | 6.82e-13 | 2.72e-16 |
| 219.0-109.0 | vc90 | 1898/2190 | 3.96e-8 失败 | 292 | 4.55e-13 | 2.36e-16 |
| 219.0-109.0 | vc110 | 1338/2190 | 2.05e-6 失败 | 852 | 4.55e-13 | 4.31e-16 |
| 221.0-107.0 | base | 2133/2190 | 2.16e-10 通过 | 57 | 2.27e-13 | 2.18e-16 |
| 221.0-107.0 | slow_minus | 2134/2190 | 1.36e-10 通过 | 56 | 4.55e-13 | 2.32e-16 |
| 221.0-107.0 | slow_plus | 2134/2190 | 3.14e-9 通过 | 56 | 4.55e-13 | 1.94e-16 |

六种参数臂分别测试第1日、近零入域首日及其后第1日的局部四参数
JVP 和标量 VJP，均通过固定比较门。219 的 vc90 前缀热量及温度差
超门，vc110 前缀的碳、水热等多字段超门（候选诊断碳状态最大差
8.25e-6），因此此候选整图尚未满足普通域跨参数数值等价要求。
两站分进程峰值分别为1229.64和1344.73 MiB。
完整逐字段证据与哈希回执位于 `shared_20261219/leaf_tail/219.0-109.0/verified`
及 `shared_20261219/leaf_tail/221.0-107.0` 的 `run.json`。

## 精确组合实测

219.0-109.0 的 vc110 参数臂精确组合通过。原普通入口合法前1338日
全部日字段逐元素完全相等。第1339日（1966年244日，时钟99312）
独立原 `advance` 复现原 checkify 错误，且逐字段等于原失效调用的
同一日。只有上述正叶的 epsilon 谓词失效，入口叶碳
1.010377356857779e-8、出口9.645172384058555e-9，当日 GPP 为零。
候选切换日除预期的 `carbon.valid` 位之外全部日字段逐元素完全相等，
后续852日通过全部硬检查。与固定日入口的独立主包日碳核比较的最大
绝对差4.55e-13、最大叶碳相对差3.41e-16，跨入域首两日的局部四参数
JVP 与 VJP 比较通过。2190日组合闭合的最大活体碳差2.53e-13、
水量土壤差6.59e-11、能量差3.31e-12。末日叶碳仍为正
5.2604767939293855e-52。进程峰值861.69 MiB。
保存的独立原失败证据和候选组合轨迹哈希已读回验证一致，见
`shared_20261219/leaf_tail/combined/219.0-109.0-vc110/run.json`。

221.0-107.0 base 同样通过精确组合。原普通合法前2133日所有日
字段、独立第2134日（1968年309日，时钟137472）与原失效调用的日
字段均逐元素完全相等。原错误入口叶碳1.0372578092244924e-8、
出口9.939531108761781e-9，唯一原域错误为正叶的 epsilon 谓词，
当日 GPP 为零。候选切换日除 `carbon.valid` 位之外的全部日字段
又与原首失败日逐元素完全相等。候选57日全部硬检查通过，
固定入口源核比较最大绝对差2.27e-13、叶碳相对差4.10e-16，首两日
JVP 与 VJP 比较通过。2190日组合活体碳、水量土壤和能量闭合最大差
分别为2.63e-13、8.10e-11和3.88e-12，末叶碳7.890900131975659e-10。
进程峰854.37 MiB；两个NPZ文件的实际 SHA256 均与
`shared_20261219/leaf_tail/combined/221.0-107.0-base/run.json` 回执一致。

## 普通训练站独立对照

021.0-111.0 使用原初值和气象，分别运行 base、vc110、slow_plus
三参数臂，各365日。原及候选完整日数均365，无叶尾域切换，原公共
入口与原诊断输出控制均逐元素完全相等。候选三臂的原硬检查、闭合与
逐日日字段固定门均通过；新整图比较的最终全状态仍需注意参数依赖的
差异。

| 参数臂 | 日字段最大绝对差 | 21位日碳状态最大绝对差 | 全末状态最大绝对差及判定 |
|---|---:|---:|---|
| base | 5.46e-12 | 1.90e-12 | 6.98e-9 通过 |
| vc110 | 1.87e-11 | 2.05e-12 | 2.79e-9 通过 |
| slow_plus | 1.08e-11 | 1.90e-12 | 1.37e-8 失败 |

slow_plus 最终 `fast.thermal.pcapa_en` 有4个数超过绝对1e-8
门，保留失败结果。三臂普通第1日的局部原紧凑日核参数 JVP 最大差为零，
VJP 最大差9.52e-18，独立主包源日核 JVP/VJP 最大差均不超过7.11e-15，
输出数值最大绝对差2.84e-14。候选末叶碳在219.77—224.27之间。
峰1038.39 MiB，全部NPZ文件哈希已读回并与回执一致，
见 `shared_20261219/leaf_tail/021.0-111.0/run.json`。这项普通训练站测试为
365日，复现时使用 `--site 021.0-111.0 --days 365 --arms base vc110 slow_plus`
并去除 `--combined`。

独立单测 `tests/test_monthly_leaf_tail.py` 在 ORCJAX CPU16 x64
通过12项（159.41秒）。覆盖3个正叶 epsilon 附近及以下的原源日核
计算、8类不支持状态的 checkify 真实错误，以及普通碳路径三组物理
参数、四分量 JVP 及反传 VJP。三份候选 Python 文件均通过 Ruff check
与 format --check。

## 复现

在 `research/efficient-differentiable-hybrid` 研究 checkout 中运行，
代码版本 HEAD 起点 `06f334e28fbc1ccc6e3222d67c3be63056f3d344`，
原物理包运行哈希
`b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`。
候选物理模型 `leaf_tail.py` 文件 SHA256
`bf9847c36576cb9a2ed9eb7dbceae99bc12e1436749acb8f2516d4146f199dfe`。
精确组合验证脚本 SHA256
`5b89b167a916c90ac5a3f310d57d6e71a8b606742a75440f21be069c0c52083c`。
在 ORCJAX、CPU16、JAX x64、线程数限制下单进程运行。
每次使用新输出目录。六年原整图实验以同一公共参数调用原验证脚本，
分别用 `--site 219.0-109.0 --arms base vc90 vc110` 及
`--site 221.0-107.0 --arms base slow_minus slow_plus`。
删除命令中的 `--combined` 即使用整图模式；复现原失败证据使用前面
保存的原整图验证脚本版本。精确组合的两组参数臂分别是 vc110 和 base。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$c='tmp/horizon_20261219/leaf-tail/cache'
conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.leaf_tail_check `
  --root E:/ORCHIDEE-MAN-JAX --cache $c --panel "$b/compact_20261219/panel" `
  --site 219.0-109.0 --output "$b/shared_20261219/leaf_tail/combined/repeat-219-vc110" `
  --cpu 16 --combined --arms vc110
conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.leaf_tail_check `
  --root E:/ORCHIDEE-MAN-JAX --cache $c --panel "$b/compact_20261219/panel" `
  --site 221.0-107.0 --output "$b/shared_20261219/leaf_tail/combined/repeat-221-base" `
  --cpu 16 --combined --arms base
```
