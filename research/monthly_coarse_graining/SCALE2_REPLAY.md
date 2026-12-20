# 第二轮旧训练的常驻进程回放

本补充 CPU 资源验证固定使用原 32 训练站中的 29 个已接纳站和原五个参数臂。
分别从旧条件预训练及旧 checked_control 的第 0 步起重放原日程的前十次更新，
再从 checked_control 原 72 步归档接续第 73 步单样本。采用原六年气象、
参数、目标计算、日程、每个样本的全部诊断以及 clip 和 Adam。
第 11–72 步之间直接读取历史第 72 步归档进行单样本测试。

每种训练分别使用干净的串行计算进程（CPU2）及常驻双计算进程（CPU2 和 CPU4）。
CPU2 主进程读取并处理第一个样本，CPU4 常驻进程独立读取并处理第二个样本；
每个样本使用本进程自身的原目标和 checkify，只有主进程按原序平均梯度并调用
一次 clip 和 Adam。单样本直接由主进程执行。任一样本失败后整个批次拒绝，
无完整梯度则无更新。两次方法的快照在比较进程的内存中逐值比较，
磁盘仅保留比较误差、运行诊断和输入身份，权重及 Adam 不另存。

原训练归档来自 `shared_20261219/cohort/roots_pre` 和
`v2_20261220/cohort/checked_control`。运行前检查原源码、命令、输入收据、
训练站名单和完整日程哈希，再读取指定站和臂的真实 NPZ。原归档的第
0、1、5、10 步以及 checked_control 第 72、73 步所有权重、归一化参数、
Adam 状态和每步的全部样本诊断都须达到绝对误差 1e-8，离散计数须相同。
串行与双进程还直接比较每个样本的全梯度。训练组以外的数据和 1987 年后的
数据均不参与此次固定回放。

在研究工作树 `research/efficient-differentiable-hybrid` 分支运行如下命令。

```powershell
$base = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($kind in @('conditional', 'checked')) {
    conda run -n ORCJAX python -B -m research.monthly_coarse_graining.training_replay --root 'E:/ORCHIDEE-MAN-JAX' --data "$base" --output "$base/scaling_round2_dbca2c43/replay" --cache tmp/scale2/replay --kind "$kind"
}
```

每种训练的 `serial/run.json`、`parallel/run.json` 记录各步骤的真实样本读取、
编译、目标和梯度执行、CPU 秒、经过时间及各进程峰值。
`comparison.json` 汇总进程间逐值比较，并记录监督器每 0.25 秒统计的总进程工作集
峰值。
