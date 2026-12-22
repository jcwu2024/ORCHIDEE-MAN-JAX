# B18 单参数教师补采与归档

本实现按 [B18 登记方案](BRIDGE_DIRECTION_PROTOCOL.md) 生成新站点的六年单参教师标签。方案 SHA-256 为 `1285986ab17703ad4fcd30bd7790a3c680d6d364fff51845f4aab0abeaf337b7`，物理树为 `6219279e75803ed1d36847771e56e18689a55001`。站点由 `bridge_direction_plan.selection` 的原 58 个合格训练站名册固定，新增 46 站中的前 8 站是未见单参方向诊断组，剩余 38 站是单参方向训练名额。第一站为先导，其余按冻结顺序交错分四批，每批依次 12、11、11、11 站。无失败替补。

## 源、参数与水热碳核对

[bridge_direction_reference.py](bridge_direction_reference.py) 复用 `bridge_trace.inputs` 和 `TrainingWindows.case(site, 6)`（training_catalog.py 95–111），只从冻结普通训练站的原入场回执、数值包、源钟和标签目录读取实际输入。每站原 case、initial、weather、forcing、普通原参报告和标签的摘要绑定于新回执。单独核对参数和 `site.arjv` 的实际原重启数值，核对气象 1963–1968 六年、每年 365 日及从 35,040 到 140,160 的原半小时钟。原标签通过 `shared_data.reference` 和 `daily_fit.labels` 用其原摘要读取。

四项参数原物理作用已在 [原单参方向方法](PANEL_DIRECTIONS.md) 审计。这里直接调用 `panel_directions.intervene`，复用相同的源倍率，所有臂 ARJV 保持原重启数值。

|臂|VCMAX25|MAINT_RESP_SLOPE_C|ALLOC_MIN|RESIDENCE_TIME|
|---|---:|---:|---:|---:|
|base|1|1|1|1|
|resp_minus|1|0.85|1|1|
|resp_plus|1|1.15|1|1|
|alloc_minus|1|1|0.90|1|
|alloc_plus|1|1|1.10|1|
|residence_minus|1|1|1|0.90|
|residence_plus|1|1|1|1.10|

各臂的站点、初态、气象、原日序、年首和首日冠层值相同。物理入口是 `daily_labels.simulate`（35–75），由 `panel_labels.Compiler`（82–95）按完整输入 pytree、形状和精度复用 `compact_run.compile_checked`（50–64）的原生 checkify 编译件，单个进程不同站、臂仍传入自己的初态、站点、参数及气象。保留原 C3、热、水文及碳转移的硬门。日输出来自 `compact_package.flatten` 加原半小时读出。 `compact_run.audit`（126–163）核原碳库存、NPP、土柱水量、冠层、蒸散与能量闭合，连续限值沿原定义（能量 <10⁻⁷，其他 <10⁻⁸）。 `daily_labels.validate`（78–97）核时钟、逐日入口、供水与湿度接缝、零光合及碳量。原首日 LAI、veget、Vcmax 和生长温度逐值一致。按源年度保存六年通量、末库存和均值及其相对原参年值差。

每站的 base 从完整原重启重新计算，用 `panel_directions.zero_readback`（107–134）对原存档逐字段核对。浮点绝差 ≤10⁻⁸、离散量与逐步和逐日零 GPP 掩膜精确一致，记录每字段绝差和精确标志。按 `panel_labels.commit_arm`（133–145）事务写入 NPZ 与 run.json，再通过未改的 `daily_fit.labels`（45–61）重新打开核摘要，执行原标签验证并逐值比较写入前后的全部数组。若 base 零改动核对失败，保留 `base-diagnostic.npz`、对照差值及源诊断。

## 命令与归档

在研究工作树的 ORCJAX CPU 单核双精度条件下执行，`$b` 指原物理根输出 `outputs/research/monthly_coarse_graining/bridge_644ca7bf`。先由 B18 名册脚本封存 selection。以下为示例命令，CPU 参数应为执行进程所获的单个逻辑核。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_direction_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 20 --output "$b/direction/teacher" --phase pilot
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_direction_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 20 --output "$b/direction/teacher" --phase batch --shard 0
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_direction_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 20 --output "$b/direction/teacher" --phase finalize
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_direction_reference --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --cpu 20 --output "$b/direction/teacher" --phase verify
```

pilot 必须七臂、原参零改动对照和公共读回均通过才准入，之后 batch 命令按 shard 0–3 分别执行。如某站 native checkify、原 `audit` 或 `validate`、零改动科学门失败，则保留该站科学失败状态及其他已成功臂，仍尝试该站后续独立臂。科学失败的站没有替补也不会随技术重试重算。编译、I/O、进程中断等技术问题记录并可对原 shard 以相同资料和版本再次执行，新尝试另建目录，之前所有尝试、部分已成功臂及待发布日志继续留存。若先导发生科学失败，需按原登记另作先导决定才能继续。

输出组织如下。

- `direction/teacher/contract.json` 绑定冻结的 46 站、所属组、选择、资料来源、程序版本、种类、物理运行时及参数倍率。
- `direction/teacher/sites/<site>/attempt-0001/`（后续技术重试编号递增）含 `start.json`、原公开标签接口使用的 `run.json`、成功臂 `<arm>.npz`、必要诊断文件与 `attempt.json`。站回执包含原参对照、全部门、实际参数倍率、实际 ARJV、属组、原资料摘要、成功的公共读回、失败状态与阶段、未尝试及未读回臂、每份文件 SHA-256 和字节数及 CPU、墙钟、峰值工作集和私有内存。遇中断而无法测得最终费用的记录保留最近一次已存计数。
- `direction/teacher/workers/<pilot|batch-0..3>/attempt-0001/run.json` 等记录整次 worker 命令、实际单核绑定、固定站序、站回执、进度和费用，包含准备与站外核验费用。并行各批的墙钟之和为 worker 时间之和。已经完成或科学失败的站被跳过，不覆盖原回执。
- `--phase finalize` 在 46 个站都具有终态后写 `direction/teacher/run.json` 与 `complete.json`，保留先导、四 shard、全部尝试与费用、站级最新状态，以及按诊断和训练组划分的覆盖。
- `--phase verify` 独立对所有尝试及其保留文件逐个重验 SHA-256；逐站另读原 case、普通 base 和新成功标签，调用公开标签入口、native.validate、重算标签库存、年度摘要和 base 对照。对技术上未完成公共读回的已发布历史文件也尝试核验，记录失败经历；对保有原 base 失败诊断的站重新核验失败对照。结果在 `direction/teacher/verification/attempt-0001/` 的 `run.json`、`complete.json` 或 `failure.json` 独立保存，原教师 seal 不变。

## Python 读取

```python
from research.monthly_coarse_graining import bridge_trace, bridge_direction_reference as teacher
from jax_orchidee.runners.run_identity import runtime_identity

ident = runtime_identity()
data = bridge_trace.inputs(root, ident)
report, digest = teacher.sealed(root, ident, data)
site = report["sites"][next(iter(report["sites"]))]
case = data.case(site["site"], 6)
params, fields = teacher.read(root, report, site["site"], "resp_plus", case)
```

`sealed(root, ident, data)` 返回完整报告及其摘要。 `report["sites"][site]` 至少给出 `status`（admitted、physical_failed 或 technical_failed）、`role`（diagnostic 或 fit）、相对物理根的 POSIX `folder`、该站 `run.json` 的 SHA-256 `report` 与仅成功公共读回的 `arms`（臂名到 NPZ SHA-256）。历史 attempts 的文件清单及状态由最新站回执指向。封存入口核所有文件字节数、JSON 及回执摘要，同时重新验原训练名册、原 case 和 base 资料报告、原 restart 实际参数及 ARJV、各次 run 记录的参数与乘数、属组和全部原通过门。读取单个标签时用原公开入口核 NPZ 摘要、字段和原状态。 `verify` 则重验大数组的全部文件摘要及标签值。训练只可使用名册 fit 且状态 admitted 的站，其余站按 B18 登记处理。

## 本地合成核对

8 项 [合成测试](../../tests/test_monthly_bridge_direction_reference.py) 在 ORCJAX 双精度 CPU20 单核运行，7.23 秒，峰值私有内存 162.04 MiB。Ruff check 和 format 通过。合成输入为隔离的三日数值包，使用小型确定数据代替耗时的原模型编译、推进和年度审计算子，真实使用原 `directions.intervene`、`directions.zero_readback`、`native.validate`、`commit_arm`、`daily_fit.labels` 和封存、验证入口。覆盖冻结组和四批、参数实际值、完整标签往返、原科学失败不重跑、技术重试保留已有回执、属组与参数篡改拒绝、全文件摘要、零对照失败诊断及中断恢复。初次合成测试因 Windows 临时目录的路径长度限制未能建立目录，测试夹具改用短的输出相对路径后全部通过；真实命令的 E 盘路径保持登记形式。临时合成数据已自动清理。

本次实现与合成结果尚未执行真实站点先导或采集。真实物理运行、存储成本和 46 站通过率需由主任务实际取得后填入研究结果。
