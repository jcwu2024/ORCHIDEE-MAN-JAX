# 扩样时如何选择物理模型 · 2026-12-26

**本批 14 站原参中，6 站能用 Compact，8 站按原标准整站取完整 JAX。** 分流只对这次输入、物理版本、原参数和 1961–2010 年活体正向结果有效。不同站、参数扰动、导数与同化需分别验证。这里比较两条 JAX 路径，未重新检验 Fortran，也没有改变教师、训练资格或样本划分。

[逐站路径和散列](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/routes.tsv) · [输入与恢复](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/README.md) · [独立复核](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/verification.json) · [调用方法与标签相位](README.md)

| 原参处理 | D5 六站 | D6 八站 |
|---|---|---|
| 通过，使用 Compact | 021.0-111.0、221.0-089.0、101.0-091.0、285.0-089.0 | 141.0-075.0、101.0-117.0 |
| 暖土条件失效，完整 JAX | — | 249.0-113.0 |
| 状态超限，完整 JAX | 281.0-089.0 | 297.0-089.0、281.0-087.0 |
| 日量超限，完整 JAX | — | 319.0-073.0 |
| 日量和状态均超限，完整 JAX | 221.0-087.0 | 177.0-095.0、323.0-083.0 |

## 新站处理

1. 核对身份、有效配置、实测土类或默认土类来源、冷启动和完整强迫。静态范围仅允许进入检查。非零降雪、气温或地表温度 ≤273.15 K、积雪、两个保留槽的 32 层中任一层入口或出口土温 ≤274.15 K、非零雪或洪水蒸发，以及不支持的水文配置，都需要保留事件并走整站参照。禁止关掉雪冻、裁剪温度、丢掉零面积热学槽。具体开关、适用配置和异常分类见 [domain.py](domain.py)、[probe.py](probe.py) 及原有冷启动检查。
2. 原门限要求十列日量绝差 ≤1e−8、GPP 零值日相同、离散状态相同、连续状态误差 ≤1e−8 + 1e−10 × |参照|。首步、首日、逐年首日末和年末状态及标签对照均须通过。日量和组合判定重算，状态误差明细来自冻结的原配对。没有完整配对时不能发放 Compact 结果。非有限值、哈希、时钟、碳账或未识别的运行错误直接报错。
3. 调用 [route](domain.py) 时给两版各自绑定同一申请，回退取完整 JAX 自源步 1 到 876000 的独立年链。禁止采用任何 Compact 前缀。[replay.py](replay.py) 只读已有 D5/D6 登记包。尚未接入扩样生产端，缺合格原生包时停止出数，补算需从冷启动开始并保留完整物理。
4. 所有新导出的十列产品均为 `training_ready=false`。前六列可组成 `obs`，另四列记录总活碳、建群碳、死亡转凋落物、周转。缺少半小时入口及过程量、日初植被和日末土壤等 14 项连续标签。现有合格缓存仍依原协议。下一步先在 141 和 249 的同一完整 JAX 轨迹补采短窗，检查相位、年度重启、无观测对照和消费者，合格后再讨论生产接入。

## 249 的退回依据

[249 事件](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/d6-02/249.0-113.0/run.json)来自 Compact 自己的 1961 年末重启。全期气温最低 278.5865 K、雪强迫全零。1962 年 1 月 21 日第 2 个半小时，源步 18482，气温 282.3476 K、地表 273.6080 K，前步土温最低 274.2235 K。第 1、2 层在 PFT1 和 PFT14 同时降到 273.9660 和 274.1219 K。[141 暖站](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/d6-02/141.0-075.0/run.json) 同样复放 21 天，33 个日字段逐位一致。

[完整 JAX 独立复算](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/cold-native-01/run.json) 从 1962 年首日末开始。第 2–29 天的 280 个日值逐位复现。源步 18482 土温同步进入过渡区，第 4 土块水文冻结比例仍为零。18483 首层升至 6.159e−6。窗口内有 16 步的 PFT14 最低土温 ≤274.15 K，11 步水文冻结比例为正，峰值 3.661e−5，雪深始终为零。这里观测到模型相变过程，不能推断现场冻土。退回后 2010 年末 AGB/BGB 为 4.74235 / 3.68659 Mg 干物质/ha。

源依据为 `fortran_source/ORCHIDEE/src_sechiba/thermosoil.f90` 的 `thermosoil_getdiff` 2719–2750、`hydrol.f90` 的 `hydrol_soil_froz` 8399–8426。原配置开启热学和水文冻结，`OK_THERMODYNAMICAL_FREEZING=TRUE`。Compact 暖区检查见 [compact_heat.py](../monthly_coarse_graining/compact_heat.py) 138–144、186 和 [compact_model.py](../monthly_coarse_graining/compact_model.py) 177–185。

## 221.0-087.0 的导数偏差和供水放大

[逐日表](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/sand-review-02/daily.tsv)和[半小时诊断](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/sand-review-02/run.json)均取 Compact 减完整 JAX。半小时仅比较各自轨迹，不向另一版注入状态。两版沿原时钟重放，完整 JAX 的 1961 年 112 天和 1974 年 28 天十列日量均逐位复现。Compact 核对 33 个日字段和六个半小时量。1974 年第 1 天使用原生日量及日末边界，成对半小时覆盖第 2–18 天。

- **1961 年第 92–96 天。** 240 步的正根权层号完全相同。第 95 天第 24 步均从第 9–11 层收缩为第 9 层。第 94、95 天原 VCMAX25 倍数方向的 GPP 导数差为 +5.44e−8 和 +3.43e−7，连同 NPP、生长呼吸共六项超限，日量通过。第 93 天第 18、20 步土壤热通量和结构阻力分别先超过半小时诊断尺度。该筛查只用于定位可疑时段，无法确定最早的误差来源。
- **全期先后。** 1967 年第 74 天 GPP 和 NPP 首次轻微超限，分别为 −1.1664e−8、−1.1012e−8 g C/m²/d。1961–1973 年只有这一天日量超限。1974 年自第 7 天起有 359 个超限日，第 11 天 AGB/BGB 首次超限，差 −1.417e−8 / −1.561e−8 Mg/ha。全期 13,500 日超限、357 个 GPP 零值日错位，两项可能重叠。2010 年末差 −1.00174 / −0.28877 Mg/ha。[D5 已有扰动](../monthly_coarse_graining/MULTISOIL_RESULTS.md)中，Compact 的 ALLOC_MIN 增 10% 和 RESIDENCE_TIME 减 10% 分别使末年 AGB 改变 +0.101、−0.516 Mg/ha，均小于原参两版差值的绝对值。完整 JAX 尚未做这两组长期扰动。
- **1974 年主放大环节。** 816 步两版均仅第 2 层根权为正，根权最大差 1.11e−16。Compact 有 723 步触发 `under_mcr`。该窗暖矿质土、`NEW_WATSTRESS=FALSE`，`mcw=mcr=0.045`、`mcf=0.0493`、`pcent=0.8`。第二层有效含水量可写为 `m=(mc1+9mc2+2mc3)/12`，`humrel≈clip((m−0.045)/0.00344,0,1)`，两版最大残差 4.03e−15。该式只作此窗复核，不能替代通用分层水文。
- 第 7 天第 18 步含水量差 +7.137e−10，经供水差 +2.075e−7 传到下一步 GPP，实差 +1.2413e−8。第 17 天仅第 8、9 步两版都发生光合。用 Compact 单步对入口供水的导数乘前一步的实测供水差，当天估计 −1.08179e−4，实差 −1.08146e−4 g C/m²。唯一一次供水阈值错位在第 17 天第 3 步，下一步短波为零，窗口内 GPP 零值没有错位。
- 对 815 个可比转换，Σ|实差−估计| / Σ|实差| 为 **0.07335%**。该比值衡量局部近似残差，不代表全期因果贡献。第 12 天估计为零，实差 −2.166e−8。尚未确定最初的水量差从何而来，也未证实实现缺陷或纯舍入解释，保留原内核和失败结论。

源依据为 `hydrol.f90` 的 `hydrol_soil` 6486–6509、6585–6601、6664–6670、6703–6709 及 `hydrol_split_soil` 8760–8773，`diffuco.f90` 的 `diffuco_trans_co2` 2338–2384。两版复用分层水分与动态根权诊断，见 [compact_water.py](../monthly_coarse_graining/compact_water.py) 156–191 和 [compact_model.py](../monthly_coarse_graining/compact_model.py) 80–91、177–199。

## 保留范围与后续

- USDA 4 的 281.0-089.0 日量全过，1966、1967、1979、1982 年末各一个 `rstruct` 超限，最大 5.7914e−8 s/m。它参与下一步冠层截留蒸发，仍按状态门限退回。见 `diffuco.f90` 的 `diffuco_inter` 1446、1496–1498 和 `diffuco_trans_co2` 2921–2931。不要据单站拒绝整个土类。
- 保留 11 层土壤水、动态根权、分层取水、残余水限制、32 层热量、截留与结构阻力、温湿诊断、淹水与盐度控制及活碳分配、呼吸和周转反馈。新增水位、潮汐水文、泥炭、地下凋落物分解、SOC、DOC 或异养呼吸时，先在 main 按源公式与状态验证，再由 Compact 复用已验内核。日碳流出量不能代表地下碳库。若完整 JAX 也不具备对应过程，保持未支持。
- 277.0-105.0 的 2004 年第 64 天独立分歧按[已有主线复核](E:/ORCHIDEE-MAN-JAX/outputs/reviews/main-physics-20261225/277-onset-1995/README.md)留待专项，未访问额外样本。与该站 1995 年两版共同偏离 Fortran 的问题分开。

## 复算与归档

正式分流及逐日复算固定 `a7a31c1ad3a279b5eac153c292a76eb332707c3c`，从 D6 `ac0e292d` 建立独立分支。半小时采集用 D6 加开发时的脚本，按回执及 17 份散列快照归档。84 项测试与 Ruff 通过。独立重建 700 份完整年包和 13 份 Compact 候选，逐位核对 14 站共 2,555,000 个输出值。最大活碳及 NPP 账差分别为 8.02e−12、1.78e−15 g C/m²。

从本工作树运行 `conda run -n ORCJAX python -B research/compact_physics/checks/readback_20261226.py E:/ORCHIDEE-MAN-JAX`。该[复核脚本](checks/readback_20261226.py)默认只读且不导入模型，依赖冻结输入及本版脚本。[本机恢复记录](E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261226-domain-replay/restore.json)核对 122 件文件、40 个目录，原始 42,506,313 字节，压缩 35,428,076 字节。取回 249 站后再次逐年核实。仓库保留以下 SHA-256，E 盘同卷压缩包不承担异地备份。

| 文件 | SHA-256 |
|---|---|
| routes.tsv | `8094acffdd94896fed597d8562b6547c497ff31674b87befbb6bc4afe30b72f4` |
| verification.json | `34a888caf386a0ba5abc7616cd590dba90f1bdeb86220642eec82ffb74729179` |
| evidence.zip | `2075f1c9892c5f045dc01e242ba99c98af8aec52999d8282aa7090ce074a659a` |
| SHA256SUMS | `22627745a34b0835c884ef324142b9d8940ee2995789f64ff19ae1844fa626d9` |
