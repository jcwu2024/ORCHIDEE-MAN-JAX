# 逐日解码可用数据清查

**后续更新**　下文保留补采前的清查结果。交付版两站开发记录现已扩充至每站 116 个字段，含按粗糙度调整前的驱动风分量。具体范围和核验结果见[13 项条件重放与扰动](STAGE_REPLAY.md)。尚未生成正式训练集。

本次核查从研究工作树 `research/efficient-differentiable-hybrid` 的 `91aece0dfbf0c213a990dbb88ae95d1660a3779c` 出发。沿用[逐日解码设计](DAILY_DECODING.md)，只读现有记录。按日初读取、日内预报、物理结算和监督区分[候选变量](DAILY_FIELDS.csv)。

## 存档帧实际含有什么

在主树 `outputs/research/monthly_coarse_graining/` 核查了九个文件。每个时序量有每天 48 帧，剖面另有 11 个节点。时钟 `istp` 为 int64，其余为 float64。

| 存档 | 覆盖范围 | 每包键数 |
|---|---|---:|
| `threshold_20261218/recorded/frames_365.npz` | 109 站 2002 年全年 | 42 |
| `delivery_20261217/recorded/{109,359}/{90,100,110}/frames.npz` | 109 站 1962 年前 95 日与 359 站 1963 年首周，各有 VCMAX25 的 90%、100%、110% | 25 |
| `exchange_20261217/observed/{109,359}/100/frames.npz` | 上述两站的相同基准窗口，附加交换量。逐包核对帧摘要，共同的 25 个数组与相应 delivery 基准逐值一致 | 42 |

两份 exchange 基准补充了字段，没有增加独立样本。后续需要对改变参数后的路径补齐交换量时，不能把 100% 档的变量直接移用到 90% 或 110%。

下列按共同键集列出，除特别标注外形状均为 `(天数,48)`。剖面均为 `(天数,48,11)`。

| 分组 | 已有键 | 可用含义与边界 |
|---|---|---|
| 步初驱动/光合入口 | `t2m, qair, swdown, rain, pb, ca, vcmax, arjv, temp_growth, control_salinity, control_inudate, humrel, qsurf, lai, veget, veget_max` | 有气温、气压、比湿、短波、雨量、CO₂及光合入口供水。`humrel`、`qsurf` 是该步入口值。缺长波和风向分量。`wspeed` 在 threshold 和 exchange 帧中额外记录。日累计仍应从 48 步 `gpp` 求和，不能拿旧 v6 日接口当步序列。 |
| 水文状态/供水诊断 | `liquid, roots, uptake, end_humrel, vegstress, slow_water`。前三者剖面形状 | `liquid` 实为液态含水率 `mcl`，仅在核实无冻等条件后才能代替总水 `mc`。`roots` 是 `nroot`。`uptake` 实为 `us` 吸水权重，需结合实际蒸腾计算逐层水量。`end_humrel` 为本步水文结果，`humrel` 是光合读到的入口，观察器核对相邻步衔接。`vegstress` 与传给慢过程的 `slow_water` 相等。不能把这些误称为实际逐层取水量或完整水量账。 |
| 通量/碳 | `gpp, transpir` | 已有半小时 GPP 与能量模块蒸腾。没有同一帧的逐层实际取水体积、土壤边界排水/径流和水文守恒完整通量。 |
| threshold 和 exchange 的附加交换键 | `bare, wet, ground, intercepted, store, capacity, store_in, resistance, limit, limit_out, drag, rho, wspeed, potential, qsat_new, end_q, surface_temp` | 包含裸土和截留蒸发、到地水量和冠层降水、截留水及容量、阻力与限速、交换量、潜在蒸散、新饱和比湿、步末比湿与步初地表温度。`qsurf` 和 `surface_temp` 为入口，`end_q` 为出口。`surface_temp` 取自 `orchestration.py` 第 6950 行的上一步状态，使用时已经对齐。 |

## 仍需新采的接口标签

先选 109 站 2002 年前 16 日和 359 站 1963 年首周。根据[水流响应试验](FEEDBACK_LINEAR.md)追加 109 站 2002 年 4 月 9–11 日，记录入渗前后水力查表索引与对应系数，合计 26 个开发日。使用交付版物理代码对齐原时钟、参数、配置和重启。先以同一初态核对正常运行和只读记录版，再按有效降雨、复湿及掩码覆盖情况扩充。暂不重做全球教师数据。

- **水流接口**须补齐各步总水 `mc`、液水 `mcl`、层厚、土块权重、冻结与低残余标志、各层实际取水、入渗前后和扩散修正前后剖面、径流、排水、虚拟裸土蒸发积分与分母。具体分段见[水文标签](WATER_BOUNDARY.md)。旧帧不能唯一分离这些通量。
- **交换和热过程**保留供水入口、实际蒸腾和蒸发、热剖面 `ptn`、11 层诊断温度、`soilflx`、`soilcap`、净辐射、感热及潜热。配对保存物性 `pcapa/pkappa`、热系数与有效掩码，供[热过程对照](HEAT_BOUNDARY.md)使用。补长波、风速分量和重建驱动所需的原时钟。
- **交接与核查**记录步初或步末、单位、来源、修正水流去向和守恒残差。日碳沿用原日累计与日末植被状态。年界记录首次调用标志、有效根权和实际生效参数。

## 旧 v6 边界与来源

`V6_INTERFACES.csv` 只挑选旧 v6 `markov_contract` 的状态字段和日接口字段，包括 `gpp_daily, humrel_daily, t2m_daily, tsoil_daily, soilhum_daily, resp_maint_part` 等。它能复用静态土层网格、有限日量和状态初始化参考，不能提供 48 步光合真实供水、逐步热/水交换或逐层实际通量。日界 `humrel`/`humrel_daily` 也不能代替半小时入口。v6 来源为 `19087b17`，跨版同名量不等于数值等价。年初根权占位和叶龄时点须按 `DAILY_DECODING.md`、`PROCESS_MAP.md`、`V6_AUDIT.md` 的限制核对。

记录来源为主仓 `outputs/research/monthly_coarse_graining/threshold_20261218/recorded/` 和 `delivery_20261217/recorded/`。阈值 `run.json` 指向 `threshold_capture.py --observe`，站点 109.0-103.0、2002 年，基于交付版物理树 `6219279e75803ed1d36847771e56e18689a55001`（与 055207b5 相同）。观察器 `delivery_observer.py` 在原组件路径旁复制入口、诊断与交换字段，原样返回，并校验 GPP 汇总及 humrel 步间时序。交付参数配对记录及边界见 `DELIVERY_FEEDBACK.md`。不据这些开发样例声称网络精度或未记录过程已闭合。

## 复核

从研究树根目录只读核对九份文件的结构，确认 `jax_orchidee.__file__` 指向本研究树。

```powershell
conda run -n ORCJAX --no-capture-output python -B -c "import sys,numpy as np,jax_orchidee; from pathlib import Path; print(sys.executable,jax_orchidee.__file__); b=Path('E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'); fs=[b/'threshold_20261218/recorded/frames_365.npz']+[b/f'delivery_20261217/recorded/{d}/{p}/frames.npz' for d in (109,359) for p in (90,100,110)]+[b/f'exchange_20261217/observed/{d}/100/frames.npz' for d in (109,359)]; zs=[np.load(f,allow_pickle=False) for f in fs]; print([(str(f),[(k,z[k].shape,z[k].dtype.name) for k in z.files]) for f,z in zip(fs,zs)]); [z.close() for z in zs]"
```
