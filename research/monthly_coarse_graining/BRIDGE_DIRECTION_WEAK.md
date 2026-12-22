# B18 十一臂方向预报及独立读回

依据 [BRIDGE_DIRECTION_PROTOCOL.md](BRIDGE_DIRECTION_PROTOCOL.md) 第 1 项。固定三组名额，新增方向诊断八站、方向轮换训练 38 站、原七个有效站及其上游失败 219.0-109.0。所有站均来自原训练范围，前两组的新增方向资料由本次冻结名册确定。新增八站和原七站的单参数标签均未用于 B18 轮换拟合或 B10 joint 拟合，普通五臂的训练暴露仍存在。38 站分组单列，保留物理制样失败。

## 执行入口

在研究工作树、ORCJAX、单逻辑核双精度 CPU 运行。教师资料完整封存后，可以先做 B10 joint。B18 rotate 完成冻结拟合检查后，使用完全相同的预报代码。

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_direction_weak --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/direction_weak" --cpu 19 --output "$b/direction/weak/joint/43" --kind joint --seed 43
```

其余组合为 joint/71、rotate/43、rotate/71。两模型均用相应种子的 232 步，原七站同样重跑 11 臂。所有成功站从同一 1962 年末原状态、参数与气象独立预报原五臂加六个单参数扰动臂。每次连续推演 1963–1968 年，ARJV 固定，全部自主预报先行，再读取物理标签。前、后三年窗均来自这次连续预报。

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_direction_weak_report --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/direction_weak" --cpu 19 --output "$b/direction/weak/report"
```

所有输出目录必须新建。每个预报目录以 `run.json` 保留冻结名册、教师与原始方向收据、训练权重、物理树、配置、软件环境、失败原因、逐日和末态文件摘要及原始时长，`complete.json` 封存完整摘要。报告入口分别验证四份预报、原训练输入和检查点，再依各站从原教师读回 11 个目标，逐臂复核跨入口重叠、完整逐日值、末态、日碳闭合、时钟、GPP 符号及所存指标。所有模型使用同一物理目标数组。

## 指标和分母

沿用 B16 的每窗 78 维观测及物理原参归一化。主指标为加权正负配置半差 L2 误差。物理中心割线范数乘对应步长为零响应误差。固定 ARJV 光合、呼吸、分配、驻留时间及原慢参数同向联合五个方向单列，基准臂失败时只要正、负两臂成功即可算中心响应。物理制样失败时仍保留该站的全部计划行和原因。

每种子、窗口、入口及方向在各组分别比较。新增八站必须共八站完整，均值下降且至少五站下降。方向训练组须 38 站完整，均值下降且至少 20 站下降。旧组须原七个有效站完整，均值下降且至少四站下降，上游失败另保留。严格和有符号入口中两个种子与两个窗口的四项门限各需通过才称稳定。零响应分别对 joint 和 rotate 另判。

报告文件前缀为 `BRIDGE_DIRECTION_WEAK_`。

- `DIRECTIONS.tsv` 保留各方向逐站加权半差误差、物理和预测中心割线范数、范数比、相对误差、余弦、零响应误差及基准与端点状态。
- `CHANNELS.tsv` 保留六碳通道各方向的物理和预测中心值、原有效判据下符号及通道误差。
- `ATTEMPTS.tsv` 保留所有 11 臂计划行、成功失败、逐日和末态摘要及重叠检查。
- `DIRECTION_SUMMARY.tsv` 按站等权统计各模型，保留计划、要求、实际物理准入及每一指标的数值分母。
- `PAIR_SITES.tsv`、`PAIR_SUMMARY.tsv` 逐站及总体配对，独立报告两方可用范围、共同成功范围、缺失、均值、中位数、极值站、改善站数和单项门限。
- `STABLE.tsv` 每组每方向汇总两种子、两窗、两入口稳定改善判断。rotate 对 joint、rotate 对零响应、joint 对零响应分报。

`run.json`、`complete.json` 封存全部表摘要、原预报及权重来源和费用统计。CPU19 合成测试验证冻结组别、11 臂限定、原 B16 半差公式、缺失及基准臂失败、7/8/38 个固定门限、原物理失败及独立存档读回。这些有限干预结果仅支持训练区的方向诊断。
