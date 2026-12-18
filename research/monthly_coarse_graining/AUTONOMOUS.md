# 可独立运行的 PFT14 混合模型 v1

2026-12-18 · Windows 单逻辑 CPU · 在 b28c0baa 上研发。**本版用于自由推演和诊断，尚未通过真实数据同化所需的长期响应检验。**

## 独立入口

在月尺度研究工作树执行。运行端需要 ORCJAX 环境、本项目、训练好的共享权重、一个初态及外部驱动。使用以下两条命令中的任一条。第一条直接读取 CRUNCEP，第二条使用预先提取的同一格点气象。均无需挂载 v6 归档、逐日教师输出或原模型重启文件。

```powershell
$Root = 'E:/ORCHIDEE-MAN-JAX'
$Dir = "$Root/outputs/research/monthly_coarse_graining/autonomous_v1/release"
$Out = "$Dir/repeat-$(Get-Date -Format yyyyMMdd-HHmmss)"
$M = 'research.monthly_coarse_graining'
conda run -n ORCJAX --no-capture-output python -B -m "$M.autonomous" --case "$Dir/cases/359b.json" --forcing "$Root/data/forcing" --weights "$Dir/reference/weights.npz" --output "$Out/raw" --jacobian
conda run -n ORCJAX --no-capture-output python -B -m "$M.autonomous" --case "$Dir/cases/359b.npz" --weights "$Dir/reference/weights.npz" --output "$Out/packed" --jacobian
```

- JSON 为 start、env、co2、initial、params。env 依次为纬度、经度、盐度、黏土分数、潮高样本序列的总体标准差。逐年 CO₂ 为 ppm。初态为[日碳核](CARBON_PILOT.md)的 12 项器官碳、内部年龄、4 组叶龄及 4 组比例。示例的初态和基准参数沿用存档。尚需外部提供合理初态，未开发从裸地建群或自动预热功能。
- NPZ 另含 weather，形状为 (365 × 年数, 4, 9)。每个六小时区间依次为 Tair、PSurf、Qair、Wind_E、Wind_N、Rainf、Snowf、SWdown、LWdown，沿用 CRUNCEP 的 K、Pa、kg/kg、m/s、kg m⁻² s⁻¹ 和 W m⁻²。自然年无闰日。经纬度必须与网格精确对应。运行输入会拒绝未声明的额外数组。
- 可用 `--scale 1 1 1 1.1` 让 VCMAX25 提高 10%。四个倍率按 ALLOC_MIN、RESIDENCE_TIME、MAINT_RESP_SLOPE_C、VCMAX25 排列。`monthly.csv` 的单位及列见[反演工具](FAST_ASSIM.md)。`year_ends.npy` 是逐年末 21 状态，`jacobian.npy` 是月数 × 11 输出 × 4 倍率的导数。可微范围是植被状态递推和四参数，不对输入气象或网络权重做端到端反传。

## 实现与边界

从当日四帧计算气温、短波能量、光照加权的温度、风速和水汽压亏缺等。3、15、60、180 天的指数平滑量携带前期水热信息，初值取第一天，跨年不重置。网络使用 32 个特征，两层各 32 单元的 tanh 网络预测光合效率、根区温度修正和资源限制因子。没有站号、经度索引或每站拟合常数。气温用四帧均值，根温以 14 日指数平滑气温为底。光合和资源限制的预测仅用当日及过去的信息。

日 GPP 为预测效率乘以短波日能量、(CO₂/340)^0.65、(1−exp(−0.3 LAI))^q 和 (有效 Vcmax/40)^0.649。有效 Vcmax 和叶面积由当日初模拟状态决定。0.649 来自[一日光合诊断](FEEDBACK.md)，其余尺度和形状为先导假设。参考方案 q=1。弱反馈对照 q=0.5。资源对照在训练时以教师资源因子为指数，推演时用网络预测值。两种对照在看过初步表现后追加。网络以日通量、资源因子和温度误差为目标，未使用多年自由推演损失。

碳过程复用[分配、呼吸、死亡、周转的原式及适用范围](FAST_ASSIM.md#计算原理)和[日内次序](CARBON_PILOT.md)。碳库连续递推，月末和年末均不重设。覆盖已建群的受检常绿 PFT14 路径。气象编码没有模拟水量守恒、完整能量平衡、动态盐潮或植被耗水反馈。收支仅指活体植被。新网络和冠层近似均位于研究分支，未改变生产物理包。共用碳循环重构后旧入口 285 站拟合月表与原件逐字节一致。

## 数据与结果

离线沿用[审计过的 v6 数据来源与版本边界](V6_AUDIT.md)。每站首年气象对照原始文件，逐年核对时钟、数据分区、摘要和基准包来源。全部 12 站来自原 v6 训练分区。内部另留出 295.0-113.0、301.0-107.0 两站。其余 10 站仅用 1962–1981 年或站点提前结束前的数据，175 站年，共 63,875 天。特征标准化只用拟合数据。AdamW 训练 2,400 步，每批 512 天，种子 20261218。三个模型各约 4 秒，未启动大型训练。留出站此前参与过其他分析，本次结果用于研发。

评价先逐站从各自 1962 年初自由运行到窗口末，再读 v6 检查值。共同 354 站年。表中为站点绝对相对偏差的中位数，GPP、NPP 按时段累计量，AGB、BGB 取末日库存。后期年份继续继承前段预测，无状态重置。比较对象为旧 v6 输出，不能解释为与野外观测的一致性。

| 参考版评价窗口 | 站年数 | GPP | NPP | AGB | BGB |
|---|---:|---:|---:|---:|---:|
| 全部 12 站，含训练段 | 354 | 2.49% | 3.57% | 5.99% | 7.70% |
| 7 站 1982 年起 | 117 | 5.76% | 5.64% | 4.41% | 6.77% |
| 仅留出 2 站 | 62 | 3.90% | 10.19% | 25.60% | 17.54% |

- 留出站 295 和 301 的期末 AGB 分别低 7.05% 和 44.14%。359 站 43 年末低 4.41%，109 站低 77.76%。109 站期末 AGB 参考值约 14.8 Mg 干物质 ha⁻¹，三个方案分别为 3.3、8.3 和 8.4。弱反馈与资源对照使两留出站 AGB 绝对相对偏差中位数扩大至 50.85%、41.75%，保留 q=1 作参考。
- 109 站从 1962 年初出发，提高 VCMAX25 10%。3 月 GPP 在独立版从 13.54 升至 14.49，而[完整物理对照](DELIVERY_FEEDBACK.md)从 17.00 降至 13.67 g C m⁻²。命令使用 cases/109.npz，默认倍率和上述 1.1 倍率的输出为 dry_base 与 dry_up。首先要让蒸腾耗水改变后续供水，并用原模型正负扰动核查反馈。
- 三个方案日活体碳余额最大绝差 1.10×10⁻¹¹ g C m⁻² 以内。359 和 109 参考版，四参数相对步长 10⁻⁶，四项月输出雅可比与中心差分的最大相对 L2 差为 1.62×10⁻⁴。仅核对导数实现。
- ORCJAX，JAX 0.10.1，双精度。359 站 43 年，单逻辑 CPU 预热后五轮中位数，气象编码 0.0216 秒，碳循环 0.0284 秒，复用编码计算四参数雅可比含前向 0.1513 秒。直接读取 43 个 NetCDF 文件的首次进程内计时 46.85 秒，预提取气象后 4.60 秒，均含编译、前向、导数与输出。月表和导数文件分别逐字节相同。没有计算相对完整物理版的加速倍数。

## 离线复现

`$Archive` 为旧训练分区归档，其路径见 cases/run.json。生成数据时需要 fast_assim_v1 中的 12 个已核对基准包，运行上面的独立入口不需要这些包。各轮 run.json 记录代码、输入与权重摘要，evaluation 目录含逐年结果、分窗统计、导数和耗时。更早试跑存于 release 的上级目录，使用本页列出的 release 成果。

```powershell
$Packs = "$Root/outputs/research/monthly_coarse_graining/fast_assim_v1"
conda run -n ORCJAX --no-capture-output python -B -m "$M.autonomous_data" --root $Root --packs $Packs --archive $Archive --output "$Out/cases"
conda run -n ORCJAX --no-capture-output python -B -m "$M.autonomous_fit" --cases "$Out/cases" --packs $Packs --output "$Out/reference"
conda run -n ORCJAX --no-capture-output python -B -m "$M.autonomous_fit" --cases "$Out/cases" --packs $Packs --output "$Out/weak" --area-power 0.5
conda run -n ORCJAX --no-capture-output python -B -m "$M.autonomous_fit" --cases "$Out/cases" --packs $Packs --output "$Out/adaptive" --resource-power
conda run -n ORCJAX --no-capture-output python -B -m "$M.autonomous_check" --root $Out --packs $Packs --output "$Out/evaluation" --cpu 6
```
