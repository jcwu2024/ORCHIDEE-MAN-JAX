# 无雪土壤冻融与活体生物量

## 扩样决策

从独立分支 `research/compact-physics` 的 `aa6e46ad` 继续。物理与整站配对见 `9010502c`，重启和长程标签读取见 `c969ad5b`，原生短窗采集与过程复放见 `176e56db`。本轮保留旧入口，调用方需明确选择经过配对的路径。两站都没有新增扰动或独立留出试验。

下表给出本轮实测通过的两份 D6 原参物理配对。通过范围由 `EXPAND_RUNS.tsv` 的输入与完整 JAX 年包、论文配置、参数、时钟和代码共同确定。物理通过不自动变更教师名单、训练集或其他分支。

| 站点与实测支持 | 旧暖区入口 | 可选冻融路径 | 处理 |
|---|---|---|---|
| 249.0-113.0，USDA 3 | 1962 年第 21 日第 2 步触发土温保护 | 1961–2010 独立冷启动通过 | 可在本版、本输入原参下独立使用冻融路径 |
| 141.0-075.0，USDA 5 | 原入口验证通过 | 同时段原参通过，无冻融 | 沿用原入口以保持原产品逐位不变 |

未通过的站不因冻融修复获得资格。221 沙土、277 的独立偏离和 USDA 4 结构阻力问题仍按[前一轮结果](RESULTS.md)处理。其他站点和参数臂必须另做匹配的全程配对。保留旧暖区入口、原有检查和整站回退，未替换月尺度研究树或物理参考树中的任何文件。

1. 按 [domain.py](domain.py) 和原始输入构造器检查实际掩膜、土类及配置。在压缩气象数据前检查逐步降雪和气温。新入口的批次读取限定两个 D6 试点、满覆盖 PFT14、矿质土第 4 块、自由排水、原生 1800 秒步和无闰历。本次只恢复这条物理路径。气温 ≤273.15 K、降雪、雪层、非零雪或洪水蒸发及原有不支持过程仍拒绝。土壤温度由热方程产生，不能通过气温或降雪判定是否发生土壤冻结。
2. 已具备本次配对的 249 从源步 1 选用 [phase_scan.py](phase_scan.py)。旧路径中断不得直接改用新路径续算。缺少有效配对、超域或原门限失败时选择同站、同参数和同驱动的整条完整 JAX。新分支的 [phase_pair.py](phase_pair.py) 调用原 `domain.route`，另外校验液态水和冰。强迫、运行或配置拒绝导致候选缺失时，调用方沿原规则传入预检事件或缺配对。散列不符、非有限、时钟错误、账不闭合及未知异常停止出数。无可信全程参考时保持未决。
3. 两个站都没有积雪或气温过零。249 最低气温 278.5865 K，最低土温 273.2574 K，热学相变主要发生在过渡带上半段。未实证整层冻结、冻土限制活动层、真实含冰跨年、积雪热阻、低温凝华或春融渗流。活动层不足 2 m 的情形不能套用年初全根深恢复。原年包读取器在建群后检查 `altmax > 2`。盐度、潮位对气孔和通气的影响保留，活动潮汐水文、泥炭、强制水位等仍在支持范围之外。活体 AGB/BGB 结果不能替代分层地下凋落物、SOC、DOC、异养呼吸或地下水输出。

## 物理来源和时序

依据两站实际 `native-01/<year>/used_run.def` 与年包生效记录。四个冻结开关和显式雪均为真，`FR_DT=2`、`FROZ_FRAC_CORR=1`、`SMTOT_CORR=2`、`MAX_FROZ_HYDRO=1`。启用热学 refSOC 和动态根权，水文 refSOC 与 NEW_WATSTRESS 关闭。脚本验证材料、参数、年包链和配置，未改动运行开关。下表 Fortran 文件位于共享树的 `fortran_source/ORCHIDEE/src_sechiba`。数值证据是与已有完整 JAX 配对，本批没有新增 Fortran 长跑。

| 过程 | 源依据 | 本分支连接方式 |
|---|---|---|
| 相变、能量与递推 | `thermosoil.f90` 的 `thermosoil_main` 893–913、995–1032，`thermosoil_getdiff` 2719–2765 | [transition.heat](transition.py) 调用 `thermosoil_explicit_transition`。先用旧系数求温度，再求新热容、导热和下一步系数。272.15–274.15 K 含端点，额外热容按长期湿度 × 融化潜热 × 水密度 / FR_DT 计算，只作用于前 11 层。保留 32 层的裸地和红树林两槽、长期湿度及 refSOC。 |
| 入口冰、主水量与辅助求解 | `hydrol.f90` 的 `hydrol_soil` 5673–5684、5898–5915、6060–6072、6316–6327、6884–6897、7165–7174，`hydrol_soil_froz` 8332–8460，`hydrol_calculate_temp_hydro` 9597–9662 | 根据上一步土温和总水调用原生 `hydrol_first_step_profil_froz_from_arrays`，水层权重取 `dlh × 1000`。正常液态水由主求解结果和入口比例重建。辅助蒸发限制使用同温度、更新后总水刷新比例。下一步再次根据真实新温度求解。两种冻结比例不能互换。 |
| 根系、蒸散和生长 | `hydrol.f90` 的 `hydrol_soil` 6584–6662、6734–6739，`sechiba.f90` 的 `sechiba_main` 1048–1062、1093–1118、1186–1187 | 调用完整水核的层诊断、动态根权、供水权重、胁迫与水热聚合。区分网格液态和原 PFT 土块导出，保留上一步根系供水、截留、土壤蒸发、蒸腾与日碳循环。年初重建根权、淹水控制及非持久热诊断，保留液态水、温度、系数及供水。 |
| 地表过零 | `diffuco.f90` 的 `diffuco_comb` 3135–3149，`enerbil.f90` 的 `enerbil_flux` 1561–1562、`enerbil_fusion` 1919–1923 | 气温决定凝露进入雪库的分支，雪能量修正和温度封顶还需实际雪深。保留无雪地表原值，核验雪层及通量，不把地表温度作为气温或土温，不裁剪低温。 |

物理公式由 [hydrol.py](../../jax_orchidee/sechiba/hydrol.py) 与 [thermosoil.py](../../jax_orchidee/sechiba/thermosoil.py) 提供。新代码只绑定活动土块、掩膜、前后状态和扫描。保留完整 JAX 的初始化和递推语义，暂不在两条研究线上分叉维护物性公式。后续新过程先在参考核按源码和运行证据验证，再在独立分支适配当前状态，重验所有受影响的站与参数臂。

## 原门限和实测

- [phase_long.py](phase_long.py) 从建群前的零时钟输入独立运行两遍。第一天单独算，随后 364 天，再逐年 365 天。第一遍连续内存传递，第二遍开 54 字段输出并逐年回读本版状态。每五年按原 `teacher50_run.check_block` 检查。日量、时钟、快照和标签重叠部分逐位相同。每站计入 3,275,529 个比较值，包含重复核查项。两遍均不读取完整 JAX 的未来状态作为输入。
- 独立读取器验证完整 JAX 各年驱动、CO₂、参数、时钟、碳账与重启散列，复用 `multisoil_pairs` 的首步、首日、年首 9 项、年末 44 项以及土块 AE 到网格 AE 的面积换算。逐日十列绝差 ≤1e−8，GPP 零值日必须相同，状态用 1e−8 + 1e−10 × |参照|，离散量相同。另验 101 份液态水与冻结比例剖面，即首步与 50 组首日末、年末。账和相位检查不能由轨迹相近替代。

| 与完整 JAX 的最大绝差 | 249 | 141 |
|---|---:|---:|
| 十项日量 | 5.7753e−9 | 4.3247e−10 |
| 日末 AGB，Mg 干物质/ha | 5.9295e−11 | 4.7429e−12 |
| 日末 BGB，Mg 干物质/ha | 5.6167e−11 | 4.0998e−12 |
| 年末 AGB，Mg 干物质/ha | 4.8273e−11 | 4.6612e−12 |
| 年末 BGB，Mg 干物质/ha | 4.3363e−11 | 3.9861e−12 |
| 新增年界及首步液态剖面 | 1.8167e−11 | 3.0412e−13 |
| 超限日、零 GPP 错配日、失败年 | 0、0、0 | 0、0、0 |

2010 年末，249 的新路径与参照均约为 AGB 4.74235、BGB 3.68659 Mg 干物质/ha。141 分别约为 83.02087 和 36.43313。这里检验模型间的一致性，未评估观测误差。141 是本轮唯一暖站对照。

249 的年末最大标准化偏差为 0.7675，出现在 2006 年植被碳状态。其 50 年最高水文冻结比例为 4.9101e−5，热学冰比例最高 0.4463。热学过渡与水文冻结各有 110 和 67 个半小时，分年步数依次为 1962 年 16/11、1963 年 1/0、1964 年 70/38、1996 年 2/0、2000 年 19/16、2001 年 2/2。只对 1962 年短窗做了逐半小时原生对照，其余为本版逐年统计。活碳收支最大残差 4.71e−13，土壤水 3.48e−11，能量 6.39e−12。

[phase_window.py](phase_window.py) 另用各站原 Compact 1961 年末的独立快照诊断 1962 年 1 月 1–29 日，不能作为 50 年冷启动的一部分。完整 JAX 的已有 1 月 2–29 日记录显示源步 18482 首次热学过渡，18483 首次水文冻结。16、11、6 个热学过渡、水文冻结、地表过零步的时刻全部复现。水文比例最大差 1.71e−16。1 月 21 日末源步 18528 仍有冰，比例 4.9529e−6。切段落盘再算 8 天与连续 29 天的日量、极值、边界和末状态全部逐位相同。对这一含冰状态另做孤立的年初初始化调用，没有改时钟或推进模拟。没有观测到真实含冰的 12 月末。

141 的原暖区入口复算 29 日和 365 日均逐位复现原记录。新路径开关详细观测本身逐位不变，但对旧路径的 29 日零差要求未通过，33 字段中 357 个值有差异，最大 2.615e−12。两批窗口的严格总标记均保留为失败。50 年沿新路径与旧版的日量比较，最大 1.2356e−9，AGB/BGB 最高 1.3028e−11 和 1.1824e−11，没有超过绝对门限。未将差异原因归为浮点误差。

[phase_controls.py](phase_controls.py) 计时固定 141 在 1962 年的同一起点、365 日和相同 33 项日量与末列状态。两个入口各预热一次，按旧、新、新、旧顺序重复两组，单核、float64、JIT、同步执行，排除编译与文件读写。中位墙时 3.696 与 3.844 秒，后者增加 4.0%，CPU 中位 3.594 与 3.656 秒。第二次独立计时中位墙时分别为 3.416 和 3.579 秒，增加 4.8%。同一入口的重复计算逐位相同。新旧热容系数的最大绝差 1.1293e−7，属于状态量，按原混合门限没有超限，末状态最大标准化偏差为 0.000835。并行工作负载和缓存影响绝对耗时。没有据此估算相对完整 JAX 的速度。249 的 50 年无标签与有标签同步调用累计 188.95 和 203.31 秒，141 分别 161.25 和 181.93 秒。各自的图构建、编译与 I/O 口径分开保留在回执。

## 训练数据边界

### 两站原参的 Compact 数据

[phase_reader.example](phase_reader.py) 只读已通过的回执。先检查 `domain.pair_events`、液态及水文冰剖面、逐位采集对照、请求身份与原参来源，再从 54 项数据中选取 `multisoil_cache.TARGETS` 的 15 项。旧缓存和样本清单不会改变。35 年前缀读取只打开到 1995 年的驱动和标签分块。50 年试验单独读到 2010 年。两站各自通过 12,775 日和 18,250 日样本的无损编码回读和批次逐叶比较。50 年条件批次有 16 个数组，联合批次有 158 个数组。六列 `obs` 与被选中轨迹逐位一致。

已能在本分支按下例构成原参研究批次。未运行拟合、梯度或参数扰动，未制作其他参数臂，未将这些样本加入原 D6 教师或其他扩样名单。元数据保留 `training_ready=false` 和 `registered=false`。实际使用还须按对应实验协议核实准入和分区。不要将 249 的新标签填入旧中断轨迹。

```python
# 进程先按下节设置 D6 选择器与共享路径。pin 来自核过散列的站点配对回执清单。
from pathlib import Path
from research.compact_physics.evidence import Frozen
from research.compact_physics.phase_reader import example
from research.monthly_coarse_graining.multisoil_net import item

root = Path("E:/ORCHIDEE-MAN-JAX")
campaign = root / "outputs/research/compact-physics/20261226-freeze-labels"

def get_research_batch(pin, last=1995):
    case = Frozen(root, "249.0-113.0")
    batch, fields = example(case, campaign / "pair-249-01", pin, last=last)
    return item(batch, "conditional"), item(batch, "joint"), fields
```

### 完整 JAX 的连续标签

完整 JAX 旧年包提供十项日量。前六列是 GPP、NPP、AGB、BGB、维持呼吸和生长呼吸。新采集从同一次完整物理推进中获取其他 14 项，未使用 Compact 估算或事后插值。[native_capture.py](native_capture.py) 只在独立进程追踪时观测原生驱动，不向物理状态回写。[native_targets.py](native_targets.py) 校验时钟、相位、收支和训练输入。[native_check.py](native_check.py) 独立回读，交叉比较采用相同驱动与日期的两条轨迹。

| 取值时点 | 连续标签 | 形状及核对 |
|---|---|---|
| 半小时入口 | `humrel`、`qsurf` | 每日 48 个，DIFFUCO 步前值。每个相邻步均校验出口到入口，包含午夜和重启点。 |
| 本步更新后 | `growth`、`shumdiag`、`stempdiag` | 48 个生长水分胁迫和两组 48 × 11 剖面。使用 HYDROL、THERMOSOIL 进入 STOMATE 的量。 |
| 日初及年首初始化后 | `lai`、`veget`、`vcmax`、`temp_growth`、`inundation` | 每日各 1 个，校验当天 48 步相同。使用实际生效控制量。 |
| 日末 | `next_humrel`、`next_qsurf`、`moisture`、`roots` | 第 48 步出口，两标量和两组 11 层量。训练读取器再将入口序列移一位并拼上日末出口，逐步核对实际出口。 |

`sechiba.f90::sechiba_main` 1048–1062、1186–1187 和 `driver/orchestration.py` 6951–6955 区分蒸腾胁迫和生长胁迫。`growth` 取 `entry_payload["humrel"]`，此处已由 HYDROL 的 `vegstress` 改名。另一个同名量来自上一步 DIFFUCO 状态。日首半小时使用 `diffuco_day_static_cache`，后 47 步使用驱动已打包的 `compiled_diffuco_day_inputs`，见 11748–11757、11974–11996、12180–12215。第一批 249 一月追踪漏接日首接口，编译构图时报错，已保留失败回执并补充双入口回归。

验证方法为同站、同参、同日期、未加载任何解码器。每站每个窗口以日 2–15 和 16–29 两个 14 天块对照未挂采集的原生入口。观测版将中间 373 个动态叶保存为按位字节，并用同一原生结构回读。未观测版连续传递。两次区间末均核对完整状态摘要和时钟，另比对原 28 天日量。重启字节依赖已验证的树结构、静态参数、时钟绑定和年包，不能单独充当通用检查点。碳账使用初始活碳、仅在建群日发生的输入、NPP、死亡和周转。读回使用原 `D5-cache-2` 无损编码，目标与批次接口和既有协议分开验证。

本轮以半小时物理状态为证据。1961 年冷启动窗口为第 1–29 日，1962 年续算窗口为第 2–29 日。后者的起点是原完整 JAX 1962 年首日末检查点，未重复建群或年度重置。每一窗先运行带观测的 14 + 14 天块，随后在同一初始包上另跑无观测的两块。两臂均由真实原生状态出发。1961 年首日单独走 `paper_1961_driver_cold_start_day_scaffold`，直接对照既有未观测的首步、首日末快照和日碳量。首日与随后 28 天的对照方式不同。

冷启动首日的 5 个日初标签取自原生第一步预调用。采集器向当日 48 行复制这 5 项，另由 [native_dawn.py](native_dawn.py) 重放同一首日，逐一检查第 2–48 步实际 DIFFUCO 预调用的 5 项控制量、2 项入口值和源步。出处见 `driver/orchestration.py` 4597–4696、4949–4954、13904–13958。两站各 376 个值均逐位相同。第一版冷启动核对遇到 9 个来源字符串，原始数值摘要无法处理。现单独验证四个慢过程和五个日累积器的字符串路径，按 UTF-8 字节参与摘要，不忽略数值、合法空槽或其他非有限检查。

| 完整 JAX 与独立冻融版 15 项目标对照 | 读取入口 | 对照值 | 超限数 | 最大标准化偏差 | 活碳收支最大残差，g C/m² |
|---|---|---:|---:|---:|---:|
| 249，1961 年 1 月 1–29 日 | `multisoil_net.item` | 35,815 | 0 | 0.05652 | 1.225e−13 |
| 249，1962 年 1 月 2–29 日 | `Example.item` | 34,580 | 0 | 0.00254 | 3.286e−13 |
| 141，1961 年 1 月 1–29 日 | `multisoil_net.item` | 35,815 | 0 | 0.56710 | 1.489e−13 |
| 141，1962 年 1 月 2–29 日 | `Example.item` | 34,580 | 0 | 0.03320 | 1.898e−13 |

标准化偏差按 `|差| / (1e−8 + 1e−10 × |完整 JAX|)` 计算，和十列日量的独立绝对门限分开。四窗 140,790 个目标值无超限。最大标准化偏差均来自 `stempdiag`，141 冷启动最大绝差 2.2851e−8 K。141 对既有暖区标签的两窗对照也均无超限。四窗的十列日量与历史记录逐位相同，开关采集后两块末状态摘要相同，源步 720 或 18240 的重启均保留 373 个动态叶。

1961 年窗口使用冷启动种子，经过真实的条件和联合训练批次构造。1962 年窗口使用 `Example.item` 检查续算样本。完整 JAX 的短窗文件为各自 `check-*/targets.npz`（`D5-cache-2` 格式）与 `journal.npz`（同窗原生状态、时钟和十列日量）。需按 `run.json` 中的 `targets` 和 `journal` 摘要一起核对。续算样本不含冷启动种子，不能替代从零时钟起步的样本。完整 JAX 的既有 50 年日量仍不能直接组成长期训练教师。后续还需在整站同一条原生轨迹内采齐 14 项，核对实际年界控制和重启，验收对应参数组与扩样协议。本轮未接入训练或变更原名单。

部分完整 JAX 编译出现 XLA `algebraic_simplifier` 达到 50 轮的提示。未更改编译标志、物理或数值精度。按保存下来的日量、动态叶、检查点和源时钟判断验证结果。短窗采集开销包含回调与编译，不作为纯模拟速度参照。

已验证的原生冷启动小样本也可以直接以只读方式构造批次。沿用上文的 `Frozen` 和 `item`。这里的 `folder` 对应 `check-249-origin-02` 或 `check-141-origin-02`，`pin` 为该文件夹的回执摘要。先运行下方独立回读程序验证原生来源。此例不负责决定哪些样本能进入训练。

```python
from research.monthly_coarse_graining import compact_run, multisoil_cache, multisoil_input, teacher50_store

def get_origin_batch(case, folder, pin):
    report = teacher50_store.sealed(folder, pin)[0]
    if not (report["reader_passed"] and report["cold"] and report["identity"] == case.identity
            and report["inputs"] == case.pins["input"] and report["clock"] == [1, 1392]):
        raise ValueError("expected paired cold pilot")
    start, weather, _, _ = multisoil_input.load(
        case.paths["input"], case.site, last=1965, digest=case.pins["input"]
    )
    days = compact_run.interval(weather, 0, 0, 29)
    fields = multisoil_cache.read_fields(folder / "targets.npz", report["targets"], report["format"])
    batch = multisoil_cache.example(start, days, fields, start["params"])
    return item(batch, "conditional"), item(batch, "joint")
```

## 半小时复放与暖站差异

[phase_trace.py](phase_trace.py) 从每条正式轨迹自己的 1961 年末状态独立复跑 29 天。每条与自己的日量对照，新入口还对照原 50 年记录中重叠的 12 个半小时字段。与完整 JAX 比较取双方都有独立读数的 1 月 2–29 日。旧版快照上运行新入口的窗口只用于分解差异。

两站新入口各有 44,544 个半小时值与各自的 50 年输出重叠，均逐位相同。249 以新入口自己的年末状态复算，与完整 JAX 做 16 项共 198,912 个值的逐步对照，无超限。热学、水文和地表事件时刻全部一致。冻结比例、液态水和土温的最大绝差分别为 3.749e−16、8.434e−13 m³/m³、1.029e−10 K，热容的最大绝差为 5.478e−6 J/(m³ K)。最高标准化偏差为热通量的 0.04560。

141 的唯一额外超限项是土壤热通量 `soilflx`。下表是 Compact 减完整 JAX，单位 W/m²。第 18789、18791、18792 源步依次为 1962 年 1 月 27 日当天第 21、23、24 步。

| 源步 | 本步容差 | 原暖区轨迹 | 新冻融轨迹 | 旧快照上的新入口诊断 |
|---|---:|---:|---:|---:|
| 18789 | 1.7929e−8 | +1.6737e−8 | +1.6568e−8 | +1.9106e−8 |
| 18791 | 1.7440e−8 | +2.1778e−8 | +2.1524e−8 | +2.5132e−8 |
| 18792 | 1.2202e−8 | −2.1073e−8 | −2.0801e−8 | −2.4344e−8 |

前两条独立轨迹各超限 2 步，最大标准化偏差分别为 1.7271 和 1.7048。旧快照诊断超限 3 步，最大为 1.9951。固定旧入口状态、只换计算路径，热通量最大绝差 3.3543e−9。固定新路径、只换各自年末入口，最大绝差 6.3367e−9。因而两个主要超限时刻在原暖区入口就存在，额外一次越限对入口状态敏感。这些证据无法单独确定首因。

`thermosoil.f90::thermosoil_coef` 1521、1567–1581 与 `thermosoil.py::thermosoil_coef_soil_no_snow` 2796–2825 计算通量与热容，下一步 `compact_model.exchange_step` 107、122 行会把二者送入能量平衡，属于反馈量。保留此次额外过程检查的不通过记录和原暖区入口。无依据将偏差归为浮点误差，也没有用额外分析改动原 50 年门限。研究土壤热通量本身或拓展到其他站时，应重新逐步核验，不能据 AGB/BGB 通过推定全部地下过程通过。

## 复现和回读

参考运行环境为本地 Windows AMD64、ORCJAX Python 3.11.15、JAX 与 jaxlib 0.10.1、NumPy 2.4.6、CPU 20、x64、JIT、单进程。共享根为 `E:/ORCHIDEE-MAN-JAX`，代码仅在 `runtime/worktrees/compact-physics`。结果位于 `outputs/research/compact-physics/20261226-freeze-labels`。各 `run.json` 或 `failure.json` 记录实际 argv、提交、未提交路径、源文件 SHA-256、平台、输入与原生年包身份。成功回执由同目录 `complete.json` 绑定。实验阶段含开发快照，不能只按当时 HEAD 复现。源文件副本按摘要归档。生产物理包树为 `6219279e75803ed1d36847771e56e18689a55001`，混合分支只读核到固定提交 `1c0b57ba08099201cda0cce2a224377a84e90dcb`。其 `multisoil_net`、`multisoil_cache`、`multisoil_filters`、`teacher50_data`、`daily_fit`、`bridge_origin_data` 与本分支基线文件相同。批次测试在本工作树运行。

先按 [README](README.md) 的本机复算环境段设好 `$root`、独立工作树、`$scratch`、`$dest`、`$m`、`$cfg` 和 D6 选择器。用新目录，保留上轮 `20261226-domain-replay/d6-02` 和 `cold-native-01` 以及原始 D6 的绝对路径。下列命令按需单独执行，每步先核对上一步回执，再执行下一步。两站分别设置 `$site`。完整 JAX 在独立进程执行，每次一个站、一个时窗。不必执行旧 README 后面的其他实验。

```powershell
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
$env:TEMP = $env:TMP = $scratch
# 两站共用的诊断只运行一次
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.phase_window" @cfg --output "$dest/window" --sites 249.0-113.0 141.0-075.0
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.phase_controls" @cfg --output "$dest/midnight" --case midnight
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.phase_controls" @cfg --output "$dest/timing" --case timing
$windowPin = (Get-Content "$dest/window/complete.json" -Raw | ConvertFrom-Json).report

$site = '249.0-113.0'  # 另一次取 141.0-075.0
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.phase_long" @cfg --output "$dest/long-$site" --case $site
$longPin = (Get-Content "$dest/long-$site/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.phase_pair" @cfg --output "$dest/pair-$site" --case $site --candidate "long-$site" $longPin
$pairPin = (Get-Content "$dest/pair-$site/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.phase_reader" @cfg --output "$dest/reader-$site" --case $site --candidate "pair-$site" $pairPin

$part = 'january'  # 另一次取 origin
$name = "native-$site-$part"
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.native_capture" @cfg --output "$dest/$name" --case $part --sites $site
$nativePin = (Get-Content "$dest/$name/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.native_check" @cfg --output "$dest/check-$site-$part" --case $site --candidate $name $nativePin --pair "pair-$site" $pairPin --window window $windowPin
if ($part -eq 'origin') {
    conda run --no-capture-output -n ORCJAX python -B -u -m "$m.native_dawn" @cfg --output "$dest/dawn-$site" --case $site --candidate $name $nativePin
} else {
    conda run --no-capture-output -n ORCJAX python -B -u -m "$m.phase_trace" @cfg --output "$dest/phase-trace-$site" --case $site --candidate $name $nativePin --pair "pair-$site" $pairPin --window window $windowPin
}
```

对既有批次回读时，先按归档清单核实原回执摘要和源代码，再用对应原目录名、摘要和新的输出目录运行 `phase_pair`、`phase_reader` 或 `native_check`。未完成的目录与失败回执不能作为准入依据。读取回执不要求把重启字节反序列化为任意 Python 对象。原生年包的 pickle 仅允许来自本地已登记并校验过的完整 JAX 目录。

如只需独立核对本批原件，可在工作树直接执行以下命令。脚本固定 2 个原参站的回执摘要，使用 NumPy 重算 100 个原生年包与两次 Compact 长跑的日量差、零 GPP、活碳账、四段原生标签和两站的额外过程检查。它不调用物理模拟，不反序列化检查点，也不写文件。原生快照的状态门限由 `phase_pair` 单独验证。

```powershell
conda run -n ORCJAX python -B research/compact_physics/checks/readback_freeze_20261226.py E:/ORCHIDEE-MAN-JAX
```
