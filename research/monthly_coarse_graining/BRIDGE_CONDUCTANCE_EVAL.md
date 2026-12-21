# B11c 给定冠层时的供水和地表比湿条件评价

本入口实现 [B11 预登记方案](BRIDGE_CONDUCTANCE_PROTOCOL.md) 的固定冠层条件评价。初次 M48 的权重、两种子的输入缓存和四种修正网络末步由 B11a/B11b 对应的封存入口校验。新网络使用第 2,320 步固定末步权重。旧 M48 初次估计来自同一条件缓存，与已经封存的 B8 旧条件预报进行核对。

## 评价入口

[bridge_conductance_eval.py](bridge_conductance_eval.py) 按原 58 站、五组参数、两种子和四个网络完成 2,320 个六年推演尝试。每条轨迹给定本臂物理日初植被和气象，修正支路的初态为零附加记忆和原初态根权。六年连续推进，年首日按原模型重置根权，记忆跨年携带。

执行时先打开经 SHA-256 校验的 B8 和 B11a 只读映射。在每站复制 (2,190×5) 日输入后一次计算一臂，以减低网络输出和检查的峰值内存。四模式使用相同 `bridge_conductance.predict`，只切换预登记的导度输入是否有效。单臂推演依然调用原逐日 `lax.scan`，另用同权重的首日单独推演核对全序列首日，在置零导度的两种模式还替换输入导度并核对输出逐值相同。对每条成功轨迹，校验所有输出有限、硬门剖面生成式、非负的供水和比湿差、根权范围和归一化及全年根层支持不可复活，独立 NumPy 重放日内 48 步根权、供水及生长水分。原根递推见 [B8 源核对](BRIDGE_SOIL_SOURCE.md)，具体实现沿用 `rooted_boundary.uptake` 和同源验证器。

每个尝试保留状态、失败原因或原档签名。原档含 `h`、`dq`、`transpir` 的全部半小时步末值，以及每日末 `roots`。生长供水、诊断湿度剖面保留前四年、后两年及六年整段误差矩和诊断层零值、零值开关计数。扰动臂还保留同站同气象对基准的逐层诊断湿度响应矩，包括教师响应、预测响应和两者差的总和及绝对量总和。剖面响应的基准预测保持内存至本次五臂完成。基准失败时，单独有效的扰动轨迹仍保留水平误差凭证，相应差分没有定义。原档保存每条轨迹的首日、根系递推、检查计量和冻结权重指纹。

## 读回和统计

[bridge_conductance_report.py](bridge_conductance_report.py) 独立签名核对原档及来源。逐站读取并生成逐臂明细后立即释放大数组，在内存中保留按站累积的等权统计。报告核对各模式的封存末步、输入缓存和初态教师。初次估计的逐站供水 MAE、改参响应误差和零响应误差与 B8 原报告逐项关联，数值容差为 B8 表格舍入误差以及 B11a 实际逐臂旧轨迹重放误差的上界。响应误差差的上界允许基准与扰动各自的重放误差相加。报告保留最大实际差异。

原输入缓存中 `dq=(qsurf−qair)×1000`，以 g kg⁻¹ 表示步末地表比湿相对当步气象比湿的差。同站同臂模型共用气象比湿，因此预测与原物理 `dq` 误差等于原单位换算后的地表比湿误差。同站五臂的气象一致，参数扰动的 `dq` 改变量也等于对应地表比湿改变量。半小时蒸腾辅助量用 kg m⁻²，供水及诊断湿度无量纲。

时间坐标沿用 B8/B9 的发射步末，下一半小时短波大于 10⁻⁸ 选入受光统计。窗口为 1963–1966、1967–1968、1963–1968。水平误差及改参响应同时保留全时段和受光时段。先在每臂实际受光步求 MAE，再按同站五臂水平或四个扰动响应等权，最后站等权。预测响应与物理响应各自在同模型内扣减原参数轨迹。响应的有符号均值、实际/预测绝对幅度、绝差和站臂平均响应方向同时报告。月、年以及日尺度沿用已有 `bridge_humidity.multiscale`，在自然日、平年自然月和源年内聚合实际有光步，然后按完整窗口的原受光步数加权。半小时一步的结果必须与原水平/响应 MAE 一致。

额外报告 `h > 1e-8` 门状态、根支持错日率和层数、根权 TV、诊断剖面及生长供水误差和蒸腾辅助输出的水平与响应。初次估计的 (h,dq)、生长供水和诊断剖面直接从缓存读回，它的既有根权结果见 B8；旧模型没有 B11 蒸腾辅助输出。第一遍实际 C3 导度缓存按种子、时间窗汇总最小及最大值、零值和负值计数、绝对值超过 1、100、10⁴、10⁶ 的频率以及固定 atan 变换与导数的范围。各完整输入导度计数与 B11a 封存核对。它描述本次固定冠层的第一遍导度预测，下一阶段完整自主植株需要另行统计两遍 C3 的实际导度。

## 登记比较与门限

独立评价两项主过程 `h`（供水）和 `dq`（地表比湿）。

- `joint − response` 检验在有配对目标时增加第一遍导度输入的收益。
- `joint − signal` 检验在给导度输入时增加配对目标的收益。
- `signal − plain`、`response − plain`、`joint − plain` 和每模式相对旧 M48 的比较均按同站配对。交互量在四组均完整的同站上计算 ((joint-response)-(signal-plain)) 并分别报告种子。
- 零响应参照为真实改参响应的绝对幅度，各模式分别报告相对该参照的均值及改善站数。

主要判断用后两年的受光步。过程的稳定收益要求两种子均 58 站完整、候选水平及响应均值分别下降、每项至少 30 站下降。零响应收益单独要求两种子的响应均值下降及至少 30 站下降。四个新组和旧条件组均保留配对分母。有资格进入后续完整碳检验的过程仅由 `joint` 相对旧 M48 的稳定收益条件确定，候选模式固定为 `joint`。若 h、dq 均通过则两个过程可进入后续登记，单项通过则另一项沿用旧输出，均未通过则先作机理检查。导度和配对目标的稳定增益另行报告，解释时须考虑两因素的交互与种子差异。

旧 M48 已见过这 58 站的后两年。此处属于固定冠层条件下的同站开发比较。完整碳反馈、连续自主状态、梯度、长期情景、参数回代及独立空间检验另行登记和检验。

## 调用及封存格式

以下命令从研究 checkout 执行。实际训练、正式六年预测和计算资源安排由本轮协调者统一启动。当前实现已在 ORCJAX CPU18 通过六项轻量合成测试，检查单臂与并行臂的等价、首日和遮挡、逐层响应矩、原档读回、等站权、时间尺度、两过程门限及交互。Ruff 检查通过。真实六年运行的耗时和私有内存峰值需待正式入口评价，当前未启动真实预报。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_conductance_eval --root E:/ORCHIDEE-MAN-JAX --archive "$b/soil/archive" --proposal "$b/conductance/cache" --output "$b/conductance/eval/joint/43" --cache tmp/bridge_traces/cache --mode joint --seed 43 --cpu 18
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_conductance_report --root E:/ORCHIDEE-MAN-JAX --archive "$b/soil/archive" --proposal "$b/conductance/cache" --input "$b/conductance/eval" --reference "$b/soil/report" --output "$b/conductance/report" --cache tmp/bridge_traces/cache --cpu 18
```

评价和汇总均写各自 `run.json` 和 `complete.json`，文件及来源指纹包括 B8 归档、B11a 缓存、B11b 权重、评价和汇总脚本。评价逐站记录并显示每组实际尝试进度，汇总先读取所有任务收据并核对成功与失败数。保留每组的逻辑核、经过秒、CPU 秒、峰值工作集和峰值私有内存。若真实运行中止，已有逐站证据留在其输出目录，完整封存仅在全部计划尝试得到状态并检查来源后生成。

报告输出含 `BRIDGE_CONDUCTANCE_EVAL_ATTEMPTS.tsv`、`CONTROLS`、`COVERAGE`、`LEVELS`、`LAYERS`、`RESPONSES`、`SCALES`、`SITES`、`PAIRS`、`INTERACTIONS` 和 `GS` 同名前缀附表。完整逐臂水平、分层、响应、时间聚合、导度明细分别为 `level_entries.tsv`、`layer_entries.tsv`、`response_entries.tsv`、`scale_entries.tsv`、`gs_entries.tsv`。各组 `complete` 口径为本模式种子完整五臂站，`common` 则为同种子所有模式共同完整站。每项配对主检验使用相应组的共同完整五臂站并保留计划分母。
