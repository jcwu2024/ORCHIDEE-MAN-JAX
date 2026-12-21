# B9 连续水分训练的核验与资源消耗

按照[预先登记的三组对照](BRIDGE_SOIL_ROLL_PROTOCOL.md)，两次随机初始化各完成 3 份训练。每份 5,974 次更新、3,387,200 个含参数组合的模拟日，末两轮逐站同时计算五种参数下连续四年的水分反馈及其梯度。每天的冠层仍取原模型。每次从该种子 [B8a](BRIDGE_SOIL_TRAINING.md) 的 `carry` 末步出发，重新初始化优化器。三组每一轮的样本、顺序、起点、批长及更新数均逐项配对。已核验试跑复现、首步一致、每轮权重、优化器与所有逐步记录。

## 训练时发生了什么

|种子|组别|20 天到 1,460 天各轮梯度被裁剪的比例（%）|末轮梯度范数中位数 / P95 / 最大值|
|---:|---|---|---|
|43|daily|0.24, 0.33, 0, 0, 0, 0, 0, 0|0.041 / 0.092 / 0.112|
|43|roll|33.49, 29.95, 54.14, 54.83, 71.12, 65.52, 63.79, 63.79|1.492 / 6.980 / 14.257|
|43|paired|38.59, 34.91, 57.76, 58.10, 68.53, 68.10, 70.69, 68.97|1.596 / 9.943 / 16.182|
|71|daily|0.05, 0.14, 0, 0, 0, 0, 0, 0|0.045 / 0.075 / 0.127|
|71|roll|27.78, 24.80, 50.69, 46.21, 64.22, 64.22, 58.62, 60.34|1.400 / 6.351 / 8.780|
|71|paired|33.44, 29.81, 57.41, 51.90, 68.10, 63.79, 65.52, 58.62|1.727 / 7.135 / 19.275|

每两轮长度依次为 20、73、365、1,460 天。表中范数来自裁剪前的梯度，超过 1 的批次按原约定整体缩放。自推组在最后一轮约六至七成批次触发裁剪，每日给回真值组没有触发。跨日反馈明显改变了优化条件。切换长度时，窗口数与每批站数也在变化。单凭这些分布不能认定梯度爆炸或反演导数已经可信。加响应项组的目标不同，判断效果需用共同预报口径。

## 成本及复算

本机 Windows ORCJAX，JAX CPU 单核双精度。六份正式训练合计 3,062.30 CPU 秒（0.851 核时，含各自编译），每份 505–516 CPU 秒，墙钟 510–524 秒。两次试跑合计 85.44 CPU 秒，读回 3.91 CPU 秒。四年同一站五组参数的一次预热后配对更新分别为 0.969、0.984 CPU 秒。正式运行峰值工作集 3,523–3,575 MiB，包含只读映射，末次记录的进程私有内存为 466–481 MiB。这些开销只适用于水分训练。整套混合模型的速度需要单独报告。

[逐次运行](BRIDGE_SOIL_ROLL_TRAIN_RUNS.tsv) · [逐轮统计](BRIDGE_SOIL_ROLL_TRAIN_EPOCHS.tsv) · [试跑](BRIDGE_SOIL_ROLL_TRAIN_TRIALS.tsv)

训练源码 `8bbfa3a1`，读回报告 SHA-256 `1bb47ac3f09ac266c088bc913185faba9cdc39b410da9d7b34a0e02a8f2493a7`。下例在研究工作树中使用 B8 已封存的输入、起始权重和 B9 原试跑收据。在新的输出目录核对重复运行。最后一行核验的是原始六份正式训练。

```powershell
$root="E:/ORCHIDEE-MAN-JAX"
$m="research.monthly_coarse_graining"
$s="$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/soil/roll"
$cache="tmp/bridge_traces/cache"
$env:JAX_PLATFORMS="cpu"
$env:JAX_ENABLE_X64=$env:PJRT_NPROC=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS="1"
foreach ($seed in 43,71) {
    foreach ($k in "pilot 10","daily 10","roll 12","paired 14") {
        $mode,$cpu=$k.Split(" ")
        if ($mode -eq "pilot" -and $seed -eq 71) {$cpu=12}
        conda run -n ORCJAX --no-capture-output python -B -m "$m.bridge_soil_roll_fit" --root $root --cache $cache --cpu $cpu --mode $mode --seed $seed --output "$s/recheck/$mode/$seed"
        if ($LASTEXITCODE -ne 0) {throw "$mode $seed"}
    }
}
conda run -n ORCJAX --no-capture-output python -B -m "$m.bridge_soil_roll_cost" --root $root --cache $cache --cpu 20 --output "$s/training_recheck"
```
