# 对可识别的裸土蒸发限制增加训练监督

这是守恒水量试验的训练对照。它与空间检验的根系版是两套计算图，未把此试验的站点或权重用于改变入选模型。

## 改变了什么

由[源方程和可识别条件](BARE_TARGET.md)从训练标签提取一部分入步裸土蒸发限制。模型每半小时末发出的限制值与下一步入口配对，保留日、年交界。首个入口来自初态，最后一个出口无后续标签，两者不组成新样本。只在可识别项上加入 Huber 损失，误差按 0.05 缩放，以可识别数量归一。无符合条件的项时该项为零。[训练代码](bare_fit.py)两组都读入相同监督量并记录诊断，只有 bare1 把此项加入优化。推演时两组都使用已有的 [dry1 限制方式](DRY_MODEL.md)，不向预测器提供目标或可识别标记。

从相同 dry1 第 210 步权重开始，固定原训练组前 8 个站，7 站准入，219.0-109.0 的原物理失败保留。每站五个参数组合，从同一 1962 年末初态连续推进 6 年，6 轮共 210 步。两个版本的起点、样本排列、学习率、迭代数相同。起点权重 SHA-256 为 `26b5c916715c7c7d6ce2cb7546639c6320920c09f40ad285befa4941f90f0d56`，训练排列摘要为 `ee9a259a5ffd1b076174445366b027934c9829b406a6973dbd8f74eca7d62cc9`。

## 结果

| 前 7 个准入站 | bare0 | bare1 |
|---|---:|---:|
| 严格通过的六年轨迹 | 35/35 | 35/35 |
| 原尺度轨迹归一化指标 A | 0.10838 | 0.10296 |
| 受控干预响应指标 D | 0.09004 | 0.08535 |
| 原参数 GPP 累计量绝对百分误差，站均 | 4.19% | 2.37% |
| 同指标最差站 | 12.86% | 5.90% |
| 原参数下 170 个物理零光合日中预测正确 | 125 | 138 |
| 原参数下误报为零的天数 | 212 | 235 |
| 最大单日总水量闭合差，mm | 1.57×10⁻¹² 以内 | 1.80×10⁻¹² 以内 |
| 训练核秒及进程峰值 MiB | 804.69 / 1443 | 817.45 / 1439 |
| 严格评价核秒 | 37.97 | 35.86 |

A、D 沿用[原共享协议](SHARED_PROTOCOL.md)，越低越好。增加监督后训练站累计 GPP 更接近原物理，但误报零光合日增多。在这两个试验从未用于拟合的另外 22 个准入训练站上，A 从 0.21463 增至 0.22280，D 从 0.13832 降至 0.13112，GPP 绝对百分误差站均从 19.74% 增至 20.14%，最差站从 115.62% 增至 144.79%。守恒和局部量拟合改善都不足以认定空间外推可靠。另有 3 站各 3 套连续 48 年原参数预测，后半期仍有明显偏差。[外推与逐文件复核](BARE_GENERALIZE.md)列出所有分母、数值、失败和归档摘要。首次读回查错了终态中时钟的嵌套位置，已在[单独读回器](bare_readback.py)中按 `column.canopy.clock` 复核 330 条六年和 9 条长轨迹，原模型、原始输出和训练权重未修改。

## 复算

原训练工作树记录 HEAD `4a7db63a8bd9ff557c2779c0f0f5ee2724d39ac4`，以报告内各源码文件摘要及权重为准。复算时目标目录须另取新名。以下展示两个实际配置。沿用 ORCJAX CPU float64，PJRT、MKL、OpenBLAS 和 OMP 各 1 线程。两个逻辑核不同，不以此计算耗时比。

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$b="$root/outputs/research/monthly_coarse_graining"
$panel="$b/compact_20261219/panel"
$p="$b/shared_20261219/pilot"
$m='research.monthly_coarse_graining'
$cache='tmp/horizon_20261219/cache'
foreach ($i in 0,1) {
    $core=@(4,2)[$i]
    conda run -n ORCJAX --no-capture-output python -B -m "$m.bare_fit" --root $root --cache $cache --panel $panel --cpu $core --output "$p/bare$i" --fit "$p/dry1" --prefix 8 --epochs 6 --years 6 --rate 0.0001 --save-every 35 --supervise $i
    conda run -n ORCJAX --no-capture-output python -B -c "from research.monthly_coarse_graining import dry_assess, bare_fit; dry_assess.run(bare_fit.Bare)" --root $root --cache $cache --panel $panel --cpu $core --output "$p/eval_bare$i" --fit "$p/bare$i" --prefix 8 --group train
}
```
