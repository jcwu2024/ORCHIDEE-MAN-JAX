# B8a 让网络读取前一天的分层土壤水量

**在每天早晨给定正确状态时，允许读取分层水量的网络，最后一轮的单日供水损失低 63.4% 和 63.9%。** 两次重复都出现了明显学习信号。该数值是训练中累计的 Huber 损失之比。连续推演时前一天的水量本身也有误差，必须看[逐日反馈结果](BRIDGE_SOIL_EVAL.md)才知道能保留多少。

## 受控比较

按[训练前登记](BRIDGE_SOIL_PROTOCOL.md)用已有 58 个训练站、五组参数的前四年，共 423,400 个不同的站、参数、日组合。每天气象由同一站的五组参数共用，输入保留一天 48 行。用原物理日初冠层、前一步供水和按年界规则处理的根权。新网络有 16,391 个参数，负责这部分土壤状态和湿度剖面，显式根系计算仍在。它没有取代完整混合模型的气象、温度、比湿和碳循环。两组都学习当天末的 11 个节点含水率。`carry` 可以读取前一天的水量，`masked` 在日初环境和日末储水计算两个位置都将该变换量置零。水量可见既提供信息，也给出保留过去水量的连接，两者的贡献尚未拆分。

|种子|水量可见|供水损失|供水开关损失|生长供水损失|日末水量损失|日末根权损失|
|---|---|---:|---:|---:|---:|---:|
|43|否|0.021753|0.023989|0.024180|0.323319|0.003751|
|43|是|0.007972|0.015770|0.007975|0.031243|0.002214|
|71|否|0.021602|0.024687|0.024068|0.324350|0.003860|
|71|是|0.007788|0.015438|0.007869|0.031079|0.002082|

每轮按日随机排列，批量 232，Adam 学习率 0.002，梯度范数上限 1，12 轮每份 21,900 步。上表是末轮 1,825 个批次各自更新前的平均值，分项尺度见方案。后两年的日标签不用于这些更新，也未用于气象定标。B8 每日都给回物理状态，不能用这张表判断多年预报、跨站泛化或梯度准确性。

## 复核与花费

- 从封存参考读取 290 条六年标签、初态和气象，验证碳、水、能量原有收支、日界和年界。11 个文件共 4,005,714,800 字节。前四年 4,064,640 个独立站时气象向量，按站累计与独立双遍复算，中心和标准化除数最大差 1.46×10⁻¹¹、7.45×10⁻¹¹。首轮缓存构造在读取单元素土壤类型数组时中断，用显式提取标量修复。保留 `archive-failed-01/failure.json`，无完整计时。确认未写入样本的 11 个零数组已清理。
- 配对组具有相同初始权重、数据、12 轮逐日顺序及目标。读回 48 个完整权重与 Adam 状态、87,600 步记录。水量输入的 11 行权重在遮挡组各轮均与初值逐位相同，可见组均改变。首批扰动被遮挡的输入时输出逐位不变。重复试跑与正式前五步状态和损失相同。对两个连续输出偏置做自动微分和中心差分，最大绝差 9.43×10⁻¹²。只核验了所选平滑局部。根系重放通过，四份训练未触发裁剪。
- 本机 ORCJAX，Python 3.11.15、JAX 0.10.1、NumPy 2.4.6，CPU 双精度，每进程一核。四份正式训练合计 **1.3830 核时**。成功构造缓存另用 82.41 CPU 秒，两次试跑共 38.50 秒，独立训练读回用 4.58 秒，合计 1.4178 核时。均按程序收据的计时区间，未计启动解释器和未计时失败。峰值工作集包含共享只读映射，表中私有内存取进程最后一次记录。训练与预报成本分开。

|组|CPU 编号|总 CPU 秒|经过秒|其中编译 CPU 秒|轮内每 CPU 秒模拟日|峰值工作集 MiB|结束私有 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|carry 43|10|1247.66|1269.79|4.27|4139|3231|620|
|masked 43|12|1246.47|1267.19|4.27|4142|3254|645|
|carry 71|2|1229.97|1474.20|5.30|4212|3257|649|
|masked 71|14|1254.59|1273.08|5.19|4126|3264|655|

[逐次收据](BRIDGE_SOIL_TRAIN_RUNS.tsv) · [逐轮记录](BRIDGE_SOIL_TRAIN_EPOCHS.tsv) · [源关系](BRIDGE_SOIL_SOURCE.md) · [水量与供水一致性](BRIDGE_SOIL_CONSISTENCY.md)

## 重建

物理树 `6219279e75803ed1d36847771e56e18689a55001`。B8a 代码提交 `ed72258a`，同一源码用于两组种子，读回代码 `14392852`。缓存构造于源码提交前，收据内 `bridge_soil_archive` 文件摘要 `dd934cfbd83efac24f1e87edb8049bb62c5769f0da10729625c5ea9c26bbc092` 与提交文件一致。原缓存与训练读回报告 SHA-256 为 `0d25b9441e028655530a618f1997a2b27d65f2ca94f50f73021202c79ba12c22`、`0364569d5d45dac1161473f543c77131d1a480703ee59b07b87cfc945624755b`。命令在研究工作树执行，原始 B3 等上游材料须在登记位置。示例在新目录重建。直接复核现有训练只需最后的读回命令。

```powershell
$root="E:/ORCHIDEE-MAN-JAX"
$m="research.monthly_coarse_graining"
$s="$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/soil"
$cache="tmp/bridge_traces/cache"
$env:JAX_PLATFORMS="cpu"
$env:JAX_ENABLE_X64=$env:PJRT_NPROC=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS="1"
conda run -n ORCJAX --no-capture-output python -B -m "$m.bridge_soil_archive" --root $root --cache $cache --cpu 14 --output "$s/archive_recheck"
if ($LASTEXITCODE -ne 0) {throw "archive"}
foreach ($k in "pilot carry 43 10","pilot masked 71 12","fit carry 43 10","fit masked 43 12","fit carry 71 2","fit masked 71 14") {
    $kind,$mode,$seed,$cpu=$k.Split(" ")
    $extra=@()
    if ($kind -eq "pilot") {$extra=@("--pilot")}
    conda run -n ORCJAX --no-capture-output python -B -m "$m.bridge_soil_fit" --root $root --cache $cache --archive "$s/archive_recheck" --mode $mode --seed $seed --cpu $cpu --output "$s/recheck/$kind/$mode/$seed" @extra
    if ($LASTEXITCODE -ne 0) {throw $k}
}
conda run -n ORCJAX --no-capture-output python -B -m "$m.bridge_soil_training_report" --root $root --cache $cache --cpu 12 --output "$s/training_recheck"
```
