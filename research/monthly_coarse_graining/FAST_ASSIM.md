# ORCHIDEE-MAN 快速参数同化原型

2026-12-18 · 研究分支 research/monthly-coarse-graining · PFT14 · Windows 单逻辑 CPU

**用一次基准轨迹支持多次优化，少量候选再交给完整物理模型。** 现阶段推荐用于同站点、同气象条件下的局部候选筛选。第一版采用逐日碳更新、按月或年对观测拟合。没有训练神经网络，不能脱离基准轨迹预测新气候。论文两站的候选已交给生产驱动读回，尚未用这些新参数重跑多年物理过程。

## 从已有基准开始

在月尺度工作树执行。下例用 295.0-113.0 的较年轻林龄反演两个参数，再写一份独立的物理配置并核对读回。输出目录每次新建。只跑前向可省去 `--observations` 和拟合选项。

```powershell
$Root = 'E:/ORCHIDEE-MAN-JAX'
$Base = "$Root/outputs/research/monthly_coarse_graining/fast_assim_v1"
$Out = "$Base/repeat-$(Get-Date -Format yyyyMMdd-HHmmss)"
$M = 'research.monthly_coarse_graining'
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_assim" --baseline "$Base/295" --observations "$Base/panel_pair/295/fit.csv" --fit ALLOC_MIN RESIDENCE_TIME --prior 0.1 --output "$Out/fit"
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_deck" --root $Root --baseline "$Base/295" --result "$Out/fit" --output "$Out/deck"
```

- 观测 CSV 按 `year,month,variable,value,sigma` 排列，可加 `site`，每行一条，标准差须正。无闰年日历，月号 1–12，0 表示全年。AGB、BGB 为期内各日末存量的平均，AGB_END、BGB_END 取期末，单位 Mg 干物质 ha⁻¹。GPP、NPP、MAINT_RESP、GROWTH_RESP、MORTALITY、TURNOVER、CREDIT 取期内累计 g C m⁻²。CREDIT 为负库存回补，已参与维持呼吸调整。论文原始年均日通量若接入须先换算为年累计。
- 可选 ALLOC_MIN、RESIDENCE_TIME、MAINT_RESP_SLOPE_C、VCMAX25。默认四项全开，以基准相对变化量为自变量，`--radius 0.1` 给出 ±10% 搜索范围。`--prior 0.1` 加入以基准为中心、相对标准差 10% 的独立高斯先验。默认无先验，数据项是按 sigma 标准化的残差平方和。`--loss cauchy` 对每个标准化残差 z 使用 log(1+z²)，先验仍为二次项。由 SciPy 有界最小二乘求解。
- `monthly.csv`、`residuals.csv` 和 `run.json` 分别给出月序列、逐条残差及权重、调用记录和数据雅可比奇异值。检查收敛、触界、矩阵秩以及观测覆盖。满秩本身不保证参数可辨识。`parameters.def` 仅含四个值。fast_deck 核对基准、生成独立 `used_run.def`，用生产入口 `prepare_paper_1961_driver_context` 读回两组有效操作数，未执行积分。原配置和主模型不变。

## 计算原理

基准取已有 [v6 训练分区](V6_AUDIT.md)，生产提交 19087b17。每年核对文件摘要、检查点链接、年界状态和固定参数。仅将一次初态、四参数和逐日基准 GPP、气温、根温、资源因子、LAI、叶龄效率写入求解输入。核验用的库存、通量和年末状态单独存放。只覆盖已建群、满覆盖、常绿、无火、无储备动员、常数死亡的受检 PFT14 路径。

沿用[日碳核](CARBON_PILOT.md)和[维持呼吸及叶龄反馈](FEEDBACK.md)。12 个器官碳库、内部树龄、4 组叶龄和 4 组份额连续递推。逐年传递 21 个状态对 4 个相对参数的导数，跨年不重设状态。日活体碳余额为库存变化减 NPP 加死亡和周转。未核算土壤和完整生态系统收支。

快速近似为 `GPP = GPP₀ × (1−exp(−0.5 LAI))/(1−exp(−0.5 LAI₀)) × (Vcmax有效/Vcmax有效₀)^0.649`。指数只取自 359 站 1963-01-02 原 C3 核的局部响应。连续消光近似了[原始分层](COST_AND_CANOPY.md)。固定基准水热和资源限制，基准 GPP 为零的日子仍为零。大幅变参、冠层跨层或干旱时应优先复核。没有用拟合目标的扰动轨迹作为驱动。

过程出处在 `fortran_source/ORCHIDEE/src_stomate`。分配见 stomate_alloc.f90 的 alloc 624–817，呼吸见 stomate_resp.f90 的 maint_respiration 205–379，叶龄见 stomate_vmax.f90 的 vmax 197–356，收支与回补见 stomate_npp.f90 的 npp_calc 332–387、447–530、542–588、644–652，死亡见 lpj_gap.f90 的 gap 220–284，周转见 stomate_turnover.f90 的 turn 577–655、841–921。

## 10 站真实观测试算

采用 `fortran_run_scripts/paper_250919/dt_obs_gf_extglo.csv`，沿用该目录 c2.2_Model_run_functions_pods.py 的 extract_file 第 25–68 行与 mod_extract 第 120–139 行。林龄映射到 1960 加林龄对应的年平均生物量。这里尚未接入宋珊珊的 Chapman–Richards 曲线。

在 v6 训练分区 535 站中，1962–2004 年有 71 站存在正值、整数林龄的 AGB 或 BGB，取至少有 5 个不同林龄的全部 10 站。各站从 1962 年算到最后一条合格记录。同站同龄同变量取平均，每组一票。最年轻的 floor(2n/3) 个林龄用于拟合，其余检查，同龄 AGB、BGB 一起划分。假设 sigma = max(5, 0.2 × 观测值)，相对先验标准差和搜索半宽均为 10%。各站独立拟合。已有基准参数可能用过这些观测，老龄段结果只作开发检查。

| 观测组 | 基准 | 分配和驻留时间 | 仅分配 |
|---|---:|---:|---:|
| 拟合段 57 组 RMSE | 74.92 | 72.85 | 73.79 |
| 老龄段 36 组 RMSE | 117.27 | 113.62 | 116.59 |
| 老龄段 AGB 27 组 RMSE | 131.66 | 127.22 | 130.86 |
| 老龄段 BGB 9 组 RMSE | 54.78 | 55.50 | 54.80 |
| 老龄段标准化残差平方和 | 1025.32 | 1062.24 | 1014.57 |
| 老龄段 RMSE 下降站数 | — | 7/10 | 9/10 |
| 老龄段标准化残差平方和下降站数 | — | 5/10 | 7/10 |

RMSE 单位 Mg 干物质 ha⁻¹。两参数均收敛，285 站的驻留时间和 295、287.0-099.0 站的分配参数触及上限。老龄段加权误差净增量的 85.2% 来自 281.0-095.0 站 20 岁 BGB 一项。该站拟合段只有 AGB，老龄段 BGB 观测 11.6，基准 126.81，两参数给 130.17。保留全部数据，追加固定驻留时间的单参数对照后该项为 126.08。后者为事后诊断。只有 3 站拟合段含 BGB，当前无法据此判断全球地下过程。

用原始配置和同龄的论文 Fortran modelout 对照，93 组中最大绝差 0.1475 Mg 干物质 ha⁻¹，出现在 287.0-099.0 站 26 岁 AGB。这个对照只检验基准。285 和 295 站另经单站命令复算，导出月表分别与批量版逐字节一致。两站候选配置的四个参数已由与交付 055207b5 同树的物理包核对，详见 deck285 和 deck295。

## 速度与参数恢复

Windows，ORCJAX，Python 3.11.15，JAX 0.10.1，SciPy 1.17.1，双精度，固定一个逻辑 CPU。数值来自 `checks_final`、`fit43`、`panel_pair`、`panel_alloc`。脚本在 d3ecb997 上新增，运行清单记录脚本及输入 SHA-256、环境或上游记录。

- 10 站共 268 站年，从已有 v6 存档打包共 86.86 CPU 秒，进程内墙钟合计 102.59 秒。两参数批量拟合只对截至最后拟合年龄的 153 站年求导，最终推到全部 268 站年。10 站热拟合时间合计 4.99 秒，包含末次全窗前向。含进程启动、编译、读写的整条命令为 17.32 秒，单参数对照 18.06 秒。均不含原始 v6 模拟、打包或完整物理回代。没有据此计算全流程加速倍数。
- 359、109 站 43 年热前向中位数分别为 0.0286、0.0303 秒，含四参数雅可比为 0.183、0.173 秒，各取五轮。359、109、285、295 四站给定基准驱动，年末 21 状态最大绝差小于 7×10⁻¹²，六项月输出最大绝差小于 2×10⁻¹²，活体日碳余额绝对值小于 8×10⁻¹² g C m⁻²。基准 GPP 直接来自输入。
- 在 359 站给四参数分别施加 +4%、−5%、+3%、+5%，用同一原型每年一月的 AGB、BGB、GPP、NPP 作无噪声合成观测。8 次求值恢复四参数，拟合计时 2.08 秒，通用命令含启动 7.27 秒。该点相对步长 10⁻⁶ 的中心差分与自动微分在 16 条月序列上的最大相对 L2 误差为 1.60×10⁻⁴。仅验证原型内部。
- 用交付版现有输出测试。359 站 1963 年改变 ALLOC_MIN ±0.05% 可近似原值找回，VCMAX25 ±0.01% 得 +0.00926% 和 −0.00922%。[109 站](DELIVERY_FEEDBACK.md) 1962 年前三月真实扰动 −10%、+10%，放宽搜索至 ±15%，普通拟合得 −2.19%、−10.40%，事后加入 Cauchy 得 −11.43%、+11.06%。后者找回方向但两组普通残差平方和都更大。水分反馈可改变光合响应，不能把稳健拟合视为解决了干旱偏差。

## 复算试验

```powershell
$Names = '285','295','287a','301','287b','281','303','289','259','219'
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_paper" --root $Root --packs $Base --output "$Out/panel_pair" --names @Names
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_paper" --root $Root --packs $Base --output "$Out/panel_alloc" --names @Names --fit ALLOC_MIN
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_check" --root $Root --packs $Base --output "$Out/checks"
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_assim" --baseline "$Base/359b" --observations "$Out/checks/twin.csv" --output "$Out/fit43"
```

复建基准时，`$Archive` 指向包含 teacher-storage.json 与 points 的 v6 目录。保留主目录下的 dataset_manifest.json、论文 reference、CPU 交付年检和 delivery_20261217/control。各基准的 run.json 记录实际调用及逐年摘要。示例和各包的年界如下。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$M.fast_inputs" --root $Root --archive $Archive --site 295.0-113.0 --start 1962 --end 1990 --output "$Out/packs/295"
```

| 包 | 站点 | 年份 |
|---|---|---|
| 359b / year | 359.0-071.0 | 1962–2004 / 1963 |
| 109 | 109.0-103.0 | 1962–2004 |
| 285 | 285.0-099.0 | 1962–1999 |
| 295 | 295.0-113.0 | 1962–1990 |
| 287a | 287.0-099.0 | 1962–1986 |
| 301 | 301.0-107.0 | 1962–1994 |
| 287b | 287.0-109.0 | 1962–2002 |
| 281 | 281.0-095.0 | 1962–1985 |
| 303 | 303.0-101.0 | 1962–1977 |
| 289 | 289.0-111.0 | 1962–2004 |
| 259 | 259.0-101.0 | 1962–1969 |
| 219 | 219.0-085.0 | 1962–1972 |
