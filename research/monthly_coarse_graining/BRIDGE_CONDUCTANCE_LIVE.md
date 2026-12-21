# B11d 训练域六年自主检验入口

[事先登记的条件与判据](BRIDGE_CONDUCTANCE_LIVE_PROTOCOL.md) · [原 B11 的供水和比湿资格](BRIDGE_CONDUCTANCE_PROTOCOL.md) · [B3 时间与统计口径](BRIDGE_PROTOCOL.md)

本入口用于 58 个原训练站、五个原参数配置、1963–1968 年有符号自主推演，两种子分开执行。同一原 C108 1962 年末物理重启、同一参数倍率及同一气象用于各自旧 M48 与 B11d 对照。
本轮仅准备和验证入口的合成测试，正式预报及读回待已有资格与控制审核通过后启动。

## 资格先于预报

两个入口都首先调用 `bridge_conductance_guard.ready`，要求传入经审查的 B11c 封存汇总 SHA-256。
程序核对原协议要求的八份 B11c 评价、各自的原权重、后两年同站水平与响应比较，以及 43、71 两种子的 B11d 控制收据。供水、比湿按已满足的 B11c 过程资格共同决定，两种子沿用同一过程选择。若任何先决核对失败，程序退出且尚未创建预测或汇总结果目录。

自主推演通过 `bridge_conductance_predict.traced` 进行。每日只有一个植株状态，两条水热支路各自携带记忆、根权与入口信息，由同一日初植株驱动两次原 C3。旧 M48 初算导度用于修正网络，最终选定场上的第二次原 C3 驱动原有符号日碳更新。
使用 `bridge_trace.autonomous` 已有的日值、入口滞后一格及活体碳/NPP 收支检查。原气象、站点静态量、参数和原初态输入模型，日标签在本条自主预报完成后才读取，用于比较及保存原 B3 格式。

## 归档、失败及独立读回

- 逐站封存每臂成功或失败状态、实际物理参数、原 B3 预报摘要和本次原式碳闭合及完整终态。预计每种子 290 次尝试，合计 580 次。数值检查触发的失败保留原因并继续其余站臂；资料摘要、源文件或其他技术问题保留中断收据。缺失原 B3 预报的站臂也单列。
- 每个成功终态重新核对源时钟 140160、104 维完整记忆、两路非负归一化根权，以及实际选择用哪路根权。未启用的供水或比湿与对应初算终态精确核对。始终保留步末比湿低于当步气象比湿的诊断，启用比湿校正时要求所有步均满足下限。
- 原 B3 日值、步末/入口水热剖面误差、根权、光合开关及源时钟格式复用。另保存两次 C3 原始导度的逐日范围和绝对值超过 1、1,000,000 的步数；合计每成功臂增加的数据约 114 kB。两遍导度的总站极值、步数和最终一次的原日和值之差从数值包独立复核，保留任何原始日和值超差步数。
- 独立汇总入口重新核验资格、两种子控制、B3/本次预报摘要和各成功臂的日值、源时钟、起点及完整终态。每站同一参数组的响应先在各模型中减原配置，沿用 B3 原供水、比湿、根系、热量、碳量统计。汇总实际受光时的 C3 入口 h/q、物理与混合各扰动的变化方向和幅度以及逐层误差。
- 每种子各自从实际日值独立重建 A、D，使用相同 72 个月通量和六份年末库存及原物理尺度计算，与预测收据的逐站分数核对。按共同完整站对 A、D 比较，保留分母、不可用站号、下降、上升及相等站数。只有两种子均完整 58 站，A 和 D 均值均下降且各至少 30 站下降才将本项记为训练域碳收益。

汇总内保留逐次尝试、逐站分数、配对判据、导度逐轨迹及总统计，以及 B3 同口径的逐臂、逐层及逐受光分组过程数表。各输入和输出摘要保存于 `run.json` 和 `complete.json`。

## 待资格通过后的复算命令

在固定研究工作树和原 ORCJAX 中，使用已审核的 B11c 汇总摘要和已分配的本机 CPU。
两种子的自主入口可分开启动，各自仅使用一个 CPU。两份结果封存后再执行独立汇总。

```powershell
$b = "E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf"
$gateSha = (Get-FileHash -LiteralPath "$b/conductance/report/run.json" -Algorithm SHA256).Hash.ToLowerInvariant()
$cpu = 22  # 依实际获分配的逻辑核设置
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_conductance_live --root E:/ORCHIDEE-MAN-JAX --output "$b/conductance/live/43" --cache tmp/bridge_c_live/cache --cpu $cpu --gate-sha $gateSha --seed 43
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_conductance_live --root E:/ORCHIDEE-MAN-JAX --output "$b/conductance/live/71" --cache tmp/bridge_c_live/cache --cpu $cpu --gate-sha $gateSha --seed 71
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_conductance_live_summary --root E:/ORCHIDEE-MAN-JAX --output "$b/conductance/live_summary" --cache tmp/bridge_c_live/cache --cpu $cpu --gate-sha $gateSha
```

已在研究树用 CPU22、ORCJAX 双精度完成 7 项纯合成测试，包括资格拒绝、两过程选择、104 维终态、空气比湿下限、两遍导度范围与计数、B3 过程统计、独立 A/D 完整站分母的计数和原编译器接口适配。
最后一次测试进程峰工作集 265.66 MiB。无真实 B11c 评价读入或真实预报、评价和训练。
```powershell
$env:JAX_ENABLE_X64 = "1"
$env:JAX_PLATFORMS = "cpu"
conda run -n ORCJAX python -B -c "import psutil; psutil.Process().cpu_affinity([22]); import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--basetemp=tmp/bridge_c_live/pytest','tests/test_monthly_bridge_conductance_live.py']))"
```

本检验的有效范围仍是原训练站的自主碳轨迹及原离散配置的参数响应。结果不用于选择结构或权重。

## 速度和梯度

两份六年预报完成后，复用 [B7c](BRIDGE_EXCESS_CPU.md) 的计时、隔次换序、原始序列前缀核对、中心差分及开关诊断。原 M48 的计算函数保持原状。联合修正组将同一试验的四条计算路径分别接至最终自主预报、月观测量、四个对数参数的同时前向导数和加权目标的反向导数。程序拒绝空修正、两项都关闭或误接到老模型的修正。合成检验核对四条路径与对数参数下的解析导数。只按预先登记的过程资格和数值控制决定是否测试，58 站碳分数不参与选择。

```powershell
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_conductance_benchmark --root E:/ORCHIDEE-MAN-JAX --output "$b/conductance/benchmark" --cache tmp/bridge_traces/cache --cpu $cpu --gate-sha $gateSha
```

同一个 021 站 1963–1965 年连续预报，六次预热后计时样本。前向与反向投影以及三个步长的差分用于检查模型自身的局部导数。前缀核对包括跨年入口、过程量、日碳与月观测量。以上检验不能替代同一扰动下原物理响应的比较。
