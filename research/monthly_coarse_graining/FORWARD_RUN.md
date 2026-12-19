# 独立空间站的长期预报与回代程序

[事先写定的检验](FORWARD_PROTOCOL.md) · [输入与原时钟](FORWARD_INPUTS.md) · [执行器](forward_run.py) · [统计接口](FORWARD_METRICS.md)

固定原 16 个站的编号。一个 `reference` 任务对每站分别运行原始和预定真参数，`main`、`metric` 各自读取对应已完成的确认反演目录中指定的 `mixN-noise1` 解。选择只由站序号决定，重复试验不改变参数。六年物理标签清单 SHA-256 为 `c24f4aae8e3a00a3d6e9e86f24170c52ee311b4bbcfbf1152a0fa8b1919dd346`。六年物理失败、四轴估计失败和 48 年未准入分别保留。各任务中的 `--slots` 为递增、无重复的 1 起始原站序号，可按已完成输入分批运行。汇总时仍要求完整的原始分母。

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
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.forward_run `
  --root $root --cache tmp/horizon_20261219/cache --cpu 10 --slots 1 --kind reference `
  --panel "$x/confirmation/panel" --training-panel "$b/compact_20261219/panel" `
  --fit "$x/cohort/roots_joint" --freeze "$x/decision/frozen.json" --metric "$x/error/roots_joint" `
  --inputs "$x/forward/inputs" --output "$x/forward/trajectories"
```

原半小时紧凑物理路径直接调用 `compact_run.run`，不加载解码器，重复从同一物理初态开始，调用内部原有 checkify、日水热及碳量闭合检查。对每条轨迹回读参数乘数、四个物理实值、每日时钟、最终状态摘要，核对前六年六个碳量和每个零 GPP 日。混合路径独立调用 `rooted_assess.Rooted`，仅传入原始数值案例与本次实值参数。利用同一固定权重连续计算 16 段 1095 日，不读取物理结果或预测误差。原有的活体碳和日 NPP 闭合、植被有效性及取水支持检查仍启用。模型失败分别记录，一条预测失败不改另一条的值。

输出为 `trajectories/<arm>/<site>/` 下两套轨迹和结束状态、`run.json` 及其 `complete.json`，以及 `batches/` 中各批次成本。计时按同步调用、每种路径含准备和保存、整批进程分别记录，三者相互包含。整批进程峰值上限监控值为 3200 MiB。物理调用在前，混合预测在后，各路径的编译缓存状况可能不同。该设计可以比较同一站同一组参数的热执行量级，不能直接推算全球反演成本。若某个批次中断，保留中断目录和日志，已完成站与臂可以只读验证。不要覆盖已有结果。
