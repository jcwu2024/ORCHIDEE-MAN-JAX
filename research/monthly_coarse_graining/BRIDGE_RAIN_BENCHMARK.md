# B20 原 021 站三年梯度和速度核验

按 [BRIDGE_RAIN_PROTOCOL.md](BRIDGE_RAIN_PROTOCOL.md) 与 [BRIDGE_LAG_PROTOCOL.md](BRIDGE_LAG_PROTOCOL.md) 固定方案运行，使用两种子 43、71 的 old M48、today、weather、living。原 M48 来自同种子 historical extended 的 1450 步。三个降雨记忆模型均为各自 B20 的 232 步。只读 021.0-111.0 的原控制物理目标与已封存六年自主过程档案。调用 B20 原完整有符号入口。

## 运行

六份 B20 过程及两份原 M48 过程收据完整后，在研究工作树 ORCJAX 下单逻辑核运行。

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bridge_rain_benchmark --root E:/ORCHIDEE-MAN-JAX --cache "$b/cache/rain_benchmark" --cpu 19 --output "$b/rain/benchmark"
```

输出目录须新建。双精度、相同原参数、完整重启、气象和源钟。三个 B20 模式共享动态开关和权重输入的同形编译程序。实际使用的初始与末态记忆重新核对 60 个数，后 12 个初始为零且末态非负，today 末态后 12 个数保持零。保留完整记忆及降雨部分的摘要。

## 方法与判断

三年连续轨迹包括 1095 天，原 78 个观测量及原物理控制的归一化。参数采用原参乘以 exp(对数参数增量)。四个 JVP 与相同非零投影的反向导数使用原 B7c 程序，投影权重为 linspace(0.5, 1.5, 78) / (78 × sigma)。所有模型及种子共用同一权重，独立重读验证。

每种子先构建并预热正推、四个 JVP、投影反传。各项六个热测量区块同时记录墙钟和核秒，区块正、反顺序交替，第二种子的首个顺序与第一种子相反。编译、预热、稳态和后续差分分别记录。每种子 old 仅测一次，三个候选复用该计时。

差分分别使用对数参数步长 10⁻³、10⁻⁴、10⁻⁶，每个四维坐标正负各一次。原 B7c 读回重算所有差分、JVP 与反向投影一致性以及明确观测到的供水、同化、诊断湿度、根支撑、分配和零 GPP 门变化。原三年正推前缀还须与相应六年自主档案核对。差分失败和跨门次数均保留。

每种子、每模型分别判定。原 B17 梯度门要求反向投影一致、每一观测坐标至少一个差分尺度通过原阈值，以及没有差分缺失和失败。速度门要求热正推及投影反传的核秒中位数各不超过同种子 old 的 1.25 倍，四个 JVP 的成本另列。真实物理模型参数响应与混合模型的有限方向误差仍须在各自的物理干预诊断中判断。

## 输出

- `BRIDGE_RAIN_CPU_TIMES.tsv` 24 行，记录编译、预热和热测量的核秒及墙钟区间。
- `BRIDGE_RAIN_CPU_DIFFERENCES.tsv` 96 行，逐方向与尺度记录差分缺失、跨门侧数、投影及原阈值下的误差大小和最差观测索引。
- `BRIDGE_RAIN_CPU_GATES.tsv` 8 行，分种子和模型记录正推、JVP、反传成本比及原 B17 数值判断。
- 各种子、模型下的 `daily.npz` 和 `derivatives.npz` 封存逐日原参结果、实际差分观测、自动微分、投影权重及分支掩膜。独立读回验证其摘要和数值。
- `run.json` 保留完整来源、权重和原过程收据、程序顺序、全部测量、差分证据、源和表摘要、核秒、墙钟及峰值内存，`complete.json` 封存完整运行。

合成测试覆盖四模式开关和共享编译键、对数参数 JVP 与投影反传、初末记忆、差分门和跨阈值掩膜、每种子速度和导数门、原计时复用及六次交替测量。CPU19 双精度 ORCJAX 验证八项通过，合成峰值私有内存约 266.4 MiB。
