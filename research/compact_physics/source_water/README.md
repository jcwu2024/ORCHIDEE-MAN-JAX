# 九站水量告警与原模型行为

**建议在统一 Compact 保留可审计的源行为研究入口，并维持默认严格模式。** 本次九站都能从 1961 年建群积分至 2010 年末。有限水量残差单独不足以判为物理不可模拟。九站仍全部违反原严格水账，五站复现论文的年均和序列，四站另有长期偏差。九站均缺本版同条件完整 JAX 50 年独立配对，正式教师、参数梯度和同化新增资格均为零。冻结教师候选 `587ed91e`、[原 95 站结果](../renewal/README.md)和历史失败均未改变，分母不能跨版本相加。

适用范围为本次绑定的原参数、原气象、PFT14 满覆盖、土块 4、矿质土有效路径、自由排水、无闰年、1800 s、每年 17,520 步。下表按旧版第一次停机分组。完整站号、时钟、水量和端点见项目根目录 `outputs/research/compact-physics/20261230-source-water/README.md`。

| 站点组 | 50 年完成 | 原严格水账通过 | 论文通过 | 复现的局部告警 |
|---|---:|---:|---:|---|
| 073.0-115.0、081.0-113.0 | 2/2 | 0/2 | 0/2 | 72 次极薄雪清除 |
| 181.0-097.0、183.0-097.0、185.0-097.0 | 3/3 | 0/3 | 1/3，仅 185 | 8 次底层第 2 段外推 |
| 299.0-115.0、301.0-117.0、301.0-119.0、311.0-121.0 | 4/4 | 0/4 | 4/4 | 5 次第 50 段外推，限独立物理核验 |

### 哪些检查能改变处置

- [evidence.py](evidence.py) 从 `d56b3695` 的九个退出与正常站 141.0-075.0 反查原站点配置、逐站脚本、冷起配置、原站回执和 z1 的 `used_run.def`。50 年脚本及模板未覆盖相应检查开关。现存 z1 是最终年配置，不能称有 50 份独立的运行回执。
- 十站实存配置中 `CHECK_CWRR`、`CHECK_CWRR2`、`CHECK_WATERBAL`、`CHECK_RIVERBAL` 均为假。前两项见 `src_parameters/constantes_soil.f90` 的 `config_soil_parameters` 463–483，后两项见 `control.f90` 的 `control_initialize` 215–244。第 243 行又将 `check_waterbal` 置假，第 244 行读取河道检查。CWRR、水热冻结、显式雪均启用。继续积分仍须通过原参、土类、根系、植被、相变、雪能、碳账和数值求解检查。
- `src_sechiba/hydrol.f90` 中 `hydrol_soil` 6333–6391、7392–7398 和 `hydrol_split_soil` 8780–8921 的相关致命检查由 `CHECK_CWRR` 控制，包含 6338 调入的 `hydrol_soil_flux` 8115–8122。`CHECK_CWRR2` 控制 6051–6053 的再次核算。`hydrol_main` 1317–1322 按 `CHECK_WATERBAL` 调用 `hydrol_waterbal`。9415–9422、9479–9483 的面积错误可致命，9444–9469 的总水偏差本身在 9467–9468 注释掉错误赋值和调用。开关语义不可跨配置套用。
- `hydrol_soil_infilt` 7581–7588 的越界停机独立生效。按 `constantes_var.f90` 174 的 `min_sechiba` 逐步验证入渗量有限且处于 [−1e−8, flux_infilt + 1e−8]。`explicitsnow.f90` 的 `explicitsnow_main` 447–452 要求 nnobio = 1。普通和辅助三对角系统核有效主元与方程残差。其他失败仍隔离，不能因先见水量告警而被掩盖。
- [contract.py](contract.py)、[trial.py](trial.py) 和 [ledger.py](ledger.py) 只对土壤、雪及含冠层总水三项附加残差区分处置。原门限为绝对值严格小于 1e−8 mm/步。默认 `water_audit=None`，观测严格臂用 `PaperWater(deck, source=False)`。源行为臂由 `Trial` 以显式 `source=True` 在 `renewal.annual.run` 调同一物理入口，要求配置摘要匹配、开观测、禁标签。有限超限保留原状态和逐步原值，按时钟去重。原门限、原首败、收支和独立对照分别持久化。禁止把单独的底层函数当作具备审计的生产入口。

### 哪些现象能归到源处理

1. `explicitsnow_gone` 1330–1364 在总厚度不超过 1e−8 m 时先清雪厚，再以清后的值回算融水。72 次入口确有正质量，出口雪水和该过程融水都为零。与完整 JAX 同入口复放、抽取原 Fortran 语句的各项出口均无变化。两个站 2008 年首次告警，各自对论文早在 1970、1975 年已超差。
2. `hydrol_var_init` 4183–4214 建表，`hydrol_soil_coef` 8254–8283 按入渗后含水量选段。`hydrol_soil_setup` 8506–8566 和 `hydrol_soil` 5959–5987、6004–6053 共用入段系数，`constantes_soil_var.f90` 350 的 w_time 为 1。13 次都无冰，底部根系系数为 1。解后的底层含水量低于该段左端和该段直线零点。此时矩阵隐含通量 `(a × θ解 + b) / 48` 为负，独立计算的排水最多扣至零，留下正残差。第 2 段的 8 次解落入第 1 段，第 50 段的 5 次落入第 49 段。后者斜率大，最大残差 0.00719983 mm。解落在哪段仅作解释，原积分未重选档，未加水、抹账或改公式。
3. [excerpts.py](excerpts.py)、[coefficients.py](coefficients.py)、[replay.py](replay.py)、[thin_check.py](thin_check.py)、[bottom.py](bottom.py) 对照的是入渗后剖面、地表通量、取水或清雪入口。用原参数重建表后 13 个底层事件仍全部重现，原式与记录的残差峰差 1.30e−12 mm。局部复现不能证明原论文整站逐步走过相同状态。
4. 原配置 `PEAT_HYDRO=TRUE` 与 HYDROL 生效分支分列。`pft_parameters.f90` 3623–3627、`constantes_var.f90` 67 与 `hydrol.f90` 95 有同名变量的作用域疑点。`jax_orchidee/driver/orchestration.py` 84–95 沿用 `traces/hydrol_1961_v9/jcwu_hydrol_soil_coef_tile4_bottom_v8.csv` 单点的非泥炭实录。九站另核了 18 个论文水热年末、植被和土块布局，但没有九站全期原二进制的逐步分支记录。不能据此认证泥炭水文。

### 验证和用途

每站两遍各自从 1961 年建群连续算到 2010 年末。仅预检短窗用旧安全年末起算。第二遍附加入渗停机检查及薄雪观测。7,884,000 个半小时全部通过入渗检查，两个完整遍次的 139 份共有表、41,926,127 个值逐位一致。67 个代表年界从同臂文件重读后复算下一年，状态、日量及观测逐位相同，连续轨迹始终保留。141 两年无触发。九处首败时，观测严格臂与源行为臂的入口各有 81 个字段、508 个值逐位一致，首败 24 项也与旧档逐位一致。

原论文判据仍按 [original_score](../global_validation/oracle.py) 逐站检查全部 200 个年均及四条序列。论文有 2009、2010 年末实存重启，只有 2010 年增可直接对比。五个训练站另与历史 C108 年末对照，已核逐年气象目录与 CO₂。历史树不同，未重新核完历史远端文件或得到本版完整 JAX 长链。不能拿年均顶替库存，独立组不参与历史训练组比较。

[thermal.py](thermal.py) 和 [thermal_read.py](thermal_read.py) 复查另两个训练站。221.0-107.0 的 33 个湿度与 10 个土温、329.0-053.0 的 35 个土温超限继续拒绝。367 个选步同入口对完整 JAX 的 74,134 个可比量均在原限内。低水退出时剖面差集中到表层，温差主要通过地表及前态热系数传播。329 的超限均早于首雪。221 的湿度正值监督另有 18 次翻转。未确认 Compact 同输入物理错误。231.0-115.0 的零 GPP 和扣款保持独立问题。

[snow_input.py](snow_input.py) 与 [context.py](context.py) 验证冻结 Hybrid `30439b53` 的输入路径。降雪时旧入口拒绝，绕过校验会丢 Snowf。窗口重启前缀缺液态、冻结、活动层与雪包共 25 个动态字段及独立的静态雪光学参数。五站的实测两年窗口未覆盖带雪跨年。有关站点暂不发布半小时教师。

### 复核与恢复

执行检出固定为 `21f8b010c6aaecdc2f91222a789e3af35c25bf24`。对应水量补核只读加载 `guard-01`，温湿加载 `thermal-02`，各文件摘要见证据目录 `site/remote-final.json`。上述文件及离线阅读工具已收入 `3830c63d`，历史端点补验收入 `483d36f0`。远端并非用后来提交启动。保留原执行检出、配置包、部署登记和成功、失败回执。按 `00-plan.md` 至 `03-guard.md` 查当时命令。已完成批次不可重发。

本批本地归档共 477 个文件、133,208,702 字节，包含一份覆盖其余 476 个文件的 `SHA256SUMS`。清单 SHA256 为 `9a0e268429d3c1f30abbed0017bdbb9038d2e0e72181db80df27abfd35c01f85`。本批不含远端编译件和公共依赖。主仓输出目录里的 `04-thermal.md`、`05-water.md`、`06-recovery.md` 记录判据、复核顺序和原始回执位置。

下列命令在原研究检出中离线读取，不积分或重新签发凭据。首项核对本批与 Git 对象。`bottom` 仅复核本批底层排水事件。`evidence` 和 `historical` 还依赖已核前批及原论文资料。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
Set-Location -LiteralPath "$root/runtime/worktrees/compact-physics"
$env:PYTHONPATH = (Get-Location).Path
$a = "$root/outputs/research/compact-physics/20261230-source-water"
if ((Get-FileHash -Algorithm SHA256 "$a/SHA256SUMS").Hash -ne '9a0e268429d3c1f30abbed0017bdbb9038d2e0e72181db80df27abfd35c01f85') { throw 'manifest' }
conda run -n ORCJAX python -B "$a/verify.py"
if ($LASTEXITCODE) { throw 'archive verification' }
conda run -n ORCJAX python -B -m research.compact_physics.source_water.evidence "$root"
if ($LASTEXITCODE) { throw 'configuration' }
conda run -n ORCJAX python -B -m research.compact_physics.source_water.bottom "$root"
if ($LASTEXITCODE) { throw 'bottom drainage' }
conda run -n ORCJAX python -B -m research.compact_physics.source_water.historical "$root"
if ($LASTEXITCODE) { throw 'historical controls' }
```
