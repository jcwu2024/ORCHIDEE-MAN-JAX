# 第二轮确认的反演和回代

[抽样和评价约定](CONFIRM_PROTOCOL.md) · [初态及驱动](CONFIRM_INPUTS.md) · [原物理标签](CONFIRM_LABELS.md) · [程序](confirm_inverse.py)

使用同一研究 checkout 和 ORCJAX 的 CPU x64 后端。把 `PJRT_NPROC`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`OMP_NUM_THREADS` 都设为 1，并保留原归档数据只读。以下两个命令依次在同一逻辑核执行，每次需有独立输出目录。

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$b="$root/outputs/research/monthly_coarse_graining"
$x="$b/shared_20261219"
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
foreach ($method in 'main','metric') {
  conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.confirm_inverse `
    --root $root --cache tmp/horizon_20261219/cache --cpu 4 `
    --panel "$x/confirmation/panel" --training-panel "$b/compact_20261219/panel" `
    --fit "$x/cohort/roots_joint" --freeze "$x/decision/frozen.json" --metric "$x/error/roots_joint" `
    --kind $method --output "$x/confirmation/$method"
  if ($LASTEXITCODE -ne 0) { throw "Inspect the failed method before continuing." }
}
```

- 确认清单的 SHA-256 固定为 `3ef8b59ee1f550097f663d0090fb8af2c668799e855dd7a62c5f0e23f1aa11b6`。两个方法均核对签收的原源树、冻结权重、训练集误差矩阵、16 个固定站的终态清单及逐臂数据来源。对物理失败的站不反演，不换站。有效站的原始五臂一一核对摘要及参数。
- 先把与原物理基准同一气象、同一初态的混合模型准备好，检查单位乘数下的观测和四列导数。独立物理基准重跑须在 2190 天上绝对误差不大于 1e−8，零 GPP 日完全一致。准备或求解失败逐项保留，失败不混入分子。拟合时只向求解器传前三年合成观测、名义误差、冻结的混合模型及预定估计规则。真参数和物理基准轨迹不作求解器输入。
- 每个目标从 4 个单位乘数重新起步。一个求值同时返回 78 个预测和 312 个偏导。保留所有试探点、实际调用次数、终止状态与边界标记。求解程序正常返回包括用尽预算的情况，需另报正终止数。加权版本仅改变目标及雅可比的变换并增加预定先验。比较时仍按相同名义尺度计算干净物理损失。
- 在每个解上，未经网络替代的紧凑物理列从原始初态重新运行六年。核对参数逐值、每日源时钟、物理有效性和闭合后，逐目标保存六年六项碳量及其摘要。此处没有逐个调用完整交付驱动。对照的原始标签、优化及物理回代费用分列。
- 中断时 `--resume` 只支持相同源代码、输入、估计方法、CPU 和环境的未封存任务。检查已保存目标的顺序和成功产物摘要。禁止覆盖已完成目录。全组结束再次核对来源，发布 `complete.json` 和 `run.json`。独立汇总需重新读取标签和回代日表计算指标。
