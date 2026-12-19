# 共享日模型的参数梯度与成本核验

2026-12-19 · [共享实验协议](SHARED_PROTOCOL.md) · [已有两站梯度方法](DAILY_SENSITIVITY.md) · [程序](shared_gradient.py)

此工具仅开放训练组及指定前缀。它用 `shared_data.roster` 和 `shared_assess.provenance` 核对训练身份，在所选站从同一物理年末初态、同一基准参数和前三年连续气象开始，自推 1095 天；只读取物理基准标签，不读取混合留出臂、验证组或测试组科学数据。共享模型基准逐日输出与指定的同权重、同数值包的 `shared_assess` 已存预测前 1095 日逐字段核对，并检查时钟、全部日活体碳有效性、非负活体总量和碳收支。物理结果同基准标签逐日核对，物理参考的参数、站点、气象、源码与校准尺度必须匹配。

四个参数按 VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME 的乘数坐标求导，基准乘数均为 1。观测沿用 `daily_inverse.observe`：每年 12 个月日均 GPP、12 个月日均自养呼吸和年末 AGB/BGB，三年共 78 项；误差尺度采用同站物理基准的 `daily_inverse.normalize`。对每一模型，用原生四方向 JVP 得到 78×4 矩阵，对同一确定的尺度化 78 维投影运行带日级重计算的 VJP，与矩阵转置乘该投影比较。再对每轴计算中心差分，步长依次为 `1e-3`、`1e-4`、`1e-6`；误差以相同物理基准尺度标准化，使用绝对 `1e-6` 加相对 `1e-4` 门限逐项报告，不以均值掩盖失败。JVP/VJP 门限为绝差 `1e-9`、相对 `1e-8`。这些门限是数值核验尺度，不是物理保真通过标准。

基准及每个扰动分别统计半小时发射断水门、实际有光供水门、C3 同化门，以及日零 GPP、根支持和水/氮分配限制的变化。`observed_fixed` 只表示这些已记录的分支未变，不证明所有源码分支固定，更不意味着跨越阈值时梯度仍可靠。直接日模型的根分布是辅助输出，根支持不代表物理根记忆；rooted 模型的根支持参与其预测。采用同一初态和气象调用未加速 `compact_model.integrate` 的原生四方向 JVP，并以相同三档 FD 和物理日供水计数、根支持等诊断检查其局部分支。模型与物理的 JVP 按尺度化逐轴相对 L2 差及逐项符号报告；它衡量局部分支的导数差异，不等同大扰动响应准确性。

计算图按形状与输入树复用，站点状态、参数和气象始终作为动态参数传入。分别记录加载、编译、气象编码、同步前向、四方向 JVP、标量 VJP、扰动计算时间及峰值工作集；物理图可由两个模型复用已保存的同源参考。一个扰动失败会记录站点、步长、方向和原因，不以零值替代；若该站的物理 JVP、前向或反向整体失败则保留已完成阶段和原因。输出中的 `complete` 表示计划已遍历，必须结合每站状态及失败分母解释。

其他同接口模型可通过 `run(args, backend=...)` 传入后端：提供共享评估的 `name`、`sources`、`load_fit(folder, step)`，以及返回模型模块的 `module()`；该模块须实现相同的 `begin`、`encode` 和 `scan` 调用及 `trace=True` 诊断结构。正式 CLI 只提供 `physical`、`daily`、`rooted` 模式和训练组前缀，不开放空间留出。

## 两站训练前缀试跑

**结果。** 两种网络在两站的 78×4 JVP 与 VJP 投影均吻合，`1e-6` 中心差分的 312 项均通过数值门限；这支持所测局部计算的内部一致性。它们的局部导数与物理模型仍有较大差距，而物理模型自身的 JVP 在小扰动下也未必与差分一致。因此这不是物理梯度已验证或可用于未见站点的证据。

固定训练前缀 8、站点 `021.0-111.0` 与 `313.0-079.0`，两套网络均为第 210 步。直接网络权重 SHA-256 为 `79c7d37b872c46a1507841381c0d326c965135e9e4427c6ae97926dbf7828f5d`，rooted 权重为 `fc1dc2baa5d5ffd8b03d8168b64b4fdc02d8423867ce766316dfd4332e337cf0`。两个站都是模型训练站，不能解释为空间留出。两站物理基准与基准标签的逐日六变量最大绝差均为 0。四个模型站点的 27 个逐日字段与各自已有共享预测通过 `atol=1e-9, rtol=1e-10`，并非逐位相等，最大绝差分别为下表中的数值；每日碳有效性和非负活体检查均通过。

| 模型 | 站点 | 日字段最大绝差 | JVP/VJP 最大绝差 | FD 超限项数，`1e-3 / 1e-4 / 1e-6` |
|---|---|---:|---:|---|
| 直接 | 021 | 9.09e−13 | 7.11e−15 | 102 / 46 / 0 |
| 直接 | 313 | 6.82e−13 | 3.55e−15 | 140 / 62 / 0 |
| rooted | 021 | 1.59e−12 | 7.11e−15 | 39 / 0 / 0 |
| rooted | 313 | 5.68e−13 | 1.07e−14 | 178 / 100 / 0 |

每一格的 FD 分母是 312 个导数项。三档共 24 个有符号扰动在四个模型站点上，已记录的发射门、实际有光供水、同化、日根支持、水/氮限制和零 GPP 标志均未变化；这不代表未记录的门或碳过程分支固定。尤其直接 021 和 rooted 313 仍在较大步长出现大量 FD 偏差，不能仅凭已记录门不变就推断全部计算图处于同一分支。rooted 的 11 层逐时湿润 logits 的个别变化本次没有单独存档；保存的是根支持、汇总供水门及实际入口供水门。

下表为模型相对物理 JVP 的尺度化逐轴 L2 差，数值越小代表局部矩阵越接近；括号内是该轴 78 项原始符号不同的数量。零物理导数没有相对值，完整逐项矩阵及物理非零分母在 `run.json` 中。

| 模型 | 站点 | VCMAX25 | 维持呼吸斜率 | 最小分配 | 停留时间 |
|---|---|---:|---:|---:|---:|
| 直接 | 021 | 0.392 (4) | 0.107 (2) | 0.210 (8) | 0.210 (9) |
| 直接 | 313 | 0.623 (8) | 0.312 (10) | 0.168 (15) | 0.322 (10) |
| rooted | 021 | 0.406 (4) | 0.086 (2) | 0.090 (5) | 0.140 (8) |
| rooted | 313 | 0.524 (8) | 0.215 (10) | 0.052 (12) | 0.266 (9) |

物理 JVP 的中心差分超限项数按上述四轴顺序分别为：021 站 `1e-3` 时 `[72,58,25,70]`，`1e-4` 时 `[74,0,0,58]`，`1e-6` 时 `[58,0,0,0]`；313 站依次为 `[78,69,34,69]`、`[76,68,0,0]`、`[62,1,13,15]`。每轴分母 78。313 站的 VCMAX 负向 `1e-6` 扰动改变了 29 天供水计数、16 天根支持及 4 天零 GPP 标志；021 站同一档的已记录日分支均未变化，但 VCMAX 仍有 58 项超限，不能仅凭这些日标志归因。物理供水诊断是每日半小时计数，不是逐半小时掩码，同计数下的时段交换也可能遗漏。

## 计算成本与证据

Windows 本机、ORCJAX CPU float64、逻辑核 16、`PJRT_NPROC=1`、OMP/MKL/OpenBLAS 各一线程，每种情况同步运行一次；编译缓存已有内容，其他系统负载不受控。以下 CPU 秒为一次执行，不含对应编译：

| 模型 | 站点 | 气象编码 | 前向 | 四方向 JVP | VJP |
|---|---|---:|---:|---:|---:|
| 直接 | 021 | 0.188 | 0.359 | 0.891 | 1.281 |
| 直接 | 313 | 0.172 | 0.375 | 0.922 | 1.266 |
| rooted | 021 | 0.156 | 0.406 | 1.109 | 1.422 |
| rooted | 313 | 0.188 | 0.469 | 1.156 | 1.453 |
| 物理 | 021 | — | 14.969 | 66.922 | 未计算 |
| 物理 | 313 | — | 11.703 | 40.438 | 未计算 |

首站图构建的 lower / compile 核秒：直接前向 1.22 / 5.38、JVP 4.05 / 9.98、VJP 4.66 / 14.75；rooted 分别为 1.19 / 5.81、4.08 / 10.48、4.72 / 15.00；物理前向 7.06 / 30.81、JVP 41.66 / 83.33。第二站所有同形状图实际复用。各整批 CPU / 墙钟 / 峰值分别为物理 1047.16 / 1393.11 秒 / 1726.02 MiB、直接 71.42 / 74.07 秒 / 733.70 MiB、rooted 77.64 / 80.91 秒 / 788.87 MiB；物理包含 48 次三年扰动前向，两个网络各含 48 次，额外准备和缓存条件不同，整批不作配对加速比。

结果位于 `E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/gradients/pilot`。物理、直接、rooted 的 `run.json` SHA-256 分别为 `342630e3d9ca5431fc7eed839da5fb57d68131a76b3899e721de1abec40f913d`、`8084c5f8015f68a9a6f76306dad2b7e0864a851b2f0526e6db9d811f652a94be`、`72fcaa51fe9f31082401c344a7bf84281af42294f2535277e4a8afdfce92fa92`。归档 16 文件共 2,736,562 字节，另有逐文件清单 `SHA256SUMS.txt`，其摘要 `28f930ddd4de34915d293e189c467d801ff421978b721fe8a51b6f6f4ef8c06b`，全部回读匹配。各站 `base.npz` 为连续三年日记录，网络的 `branches.npz` 保存基准和全部扰动掩码；报告包含所有尺度、参数、完整 78×4 矩阵、差分和同步计时。

开始编辑 HEAD 为 `2eb43a8638c09fd87e02e832811e69720a788863`；并行工作使物理进程启动时记录 `95d00cf2e6979775a883d36b35c644c7ed407343`，两网络进程记录 `20e5e8c73be1fb7332381078eaef574e07a33906`。三次物理树均为 `6219279e75803ed1d36847771e56e18689a55001`，本程序 SHA-256 均为 `516da7b1eef58a1cf04241fe0b7b509a89af13de60b4e48cf78c359a8b3c403b`，相关源文件开始及结束摘要一致。Ruff 和 6 项轻量测试通过。

在研究树根部运行下例，输出目录必须是新目录；首次物理四方向编译和三档物理差分需要额外时间：

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$panel="$root/outputs/research/monthly_coarse_graining/compact_20261219/panel"
$pilot="$root/outputs/research/monthly_coarse_graining/shared_20261219/pilot"
$out="$root/outputs/research/monthly_coarse_graining/shared_20261219/gradients/repeat"
$cache=Join-Path (Get-Location) 'tmp/horizon_20261219/cache'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$env:PJRT_NPROC='1'
$m='research.monthly_coarse_graining.shared_gradient'
$common=@('--root',$root,'--cache',$cache,'--panel',$panel,'--cpu','16','--prefix','8','--sites','021.0-111.0','313.0-079.0')
conda run --no-capture-output -n ORCJAX python -B -m $m @common --mode physical --output "$out/physical"
conda run --no-capture-output -n ORCJAX python -B -m $m @common --mode daily --fit "$pilot/joint8" --forecast "$pilot/eval_joint8" --physical "$out/physical" --output "$out/daily"
conda run --no-capture-output -n ORCJAX python -B -m $m @common --mode rooted --fit "$pilot/roots_joint8" --forecast "$pilot/eval_roots_joint8" --physical "$out/physical" --output "$out/rooted"
```
