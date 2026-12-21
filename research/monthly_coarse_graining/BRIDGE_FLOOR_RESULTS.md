# B6b 气象比湿下限的自主推演

按 [BRIDGE_HUMIDITY_PROTOCOL.md](BRIDGE_HUMIDITY_PROTOCOL.md) 使用 B3 的原门控延长权重（43、71），58 个训练站五组参数各运行 1963–1968 年。B6a 已封存受光入口低于气象下限 37.11%，将原预测逐点投影的比湿 MAE 改善 8.31%，达到本项启动条件。
基于 [地表比湿下限的物理来源](BRIDGE_HUMIDITY_SOURCE.md)，唯一干预是每个半小时预测完成后取 `max(qsurf_pred,qair)`。原初态比湿仍用于首个 C3 入口，日末修正值传给次日首步。其余状态继续自主反馈。各臂由训练标签计算误差，标签不进入预测。

## 数值控制

完成 580/580 条自主预测，两个种子共同完整 58/58 站。关闭干预时 021 两种子五臂全部核对原 signed 入口和 B3 逐半小时过程量、日观测及完整终态，原 signed 最大绝差 0，B3 最大绝差 0。离散量无变化。
开启下限后的 60969600 个步末中低于气象比湿 0 个，实际贴在下限容差 1e−12 kg kg⁻¹ 内的比例 31.55%。最大日活体碳残差 3.88e-12，最大 NPP 恒等式残差 1.33e-15。原 B3 A/D 评分重新读回最大绝差 0。

## 原指标和判据

A 为五个参数组的轨迹误差，D 为四个变化组相对原配置的响应增量误差。原物理原配置 RMS 与下限、月均通量和年末碳库等口径沿用 B3。

|站组|种子|指标|原始|气象下限|变化（下限减原始）|改善站数|
|---|---|---|---:|---:|---:|---:|
|all58|43|A|0.101755|0.099858|-0.001897|41/58|
|all58|43|D|0.101409|0.100397|-0.001012|37/58|
|long8|43|A|0.125439|0.125487|+0.000048|4/8|
|long8|43|D|0.110022|0.110363|+0.000340|4/8|
|other50|43|A|0.097966|0.095758|-0.002208|37/50|
|other50|43|D|0.100031|0.098802|-0.001229|33/50|
|all58|71|A|0.097470|0.099168|+0.001698|30/58|
|all58|71|D|0.097080|0.098958|+0.001879|22/58|
|long8|71|A|0.121929|0.122372|+0.000443|5/8|
|long8|71|D|0.108119|0.102999|-0.005120|4/8|
|other50|71|A|0.093557|0.095455|+0.001899|25/50|
|other50|71|D|0.095314|0.098312|+0.002998|18/50|
|all58|paired|A|0.099613|0.099513|-0.000100|33/58|
|all58|paired|D|0.099245|0.099678|+0.000433|28/58|
|long8|paired|A|0.123684|0.123929|+0.000245|4/8|
|long8|paired|D|0.109070|0.106681|-0.002390|3/8|
|other50|paired|A|0.095761|0.095607|-0.000155|29/50|
|other50|paired|D|0.097672|0.098557|+0.000885|25/50|

两种子均降低 A、D 的判据未通过。按同站两个种子平均，两项均过半改善的判据未通过。按预设规则，本轮只保留物理约束和误差补偿的证据。

|58 站等权分量|指标|原始|气象下限|变化|
|---|---|---:|---:|---:|
|GPP|A|0.113102|0.113101|-0.000001|
|GPP|D|0.114496|0.114608|+0.000112|
|Ra|A|0.089355|0.089084|-0.000271|
|Ra|D|0.083403|0.083904|+0.000501|
|NPP|A|0.197522|0.197919|+0.000396|
|NPP|D|0.197450|0.197983|+0.000533|
|AGB|A|0.030838|0.030515|-0.000323|
|AGB|D|0.031526|0.032007|+0.000480|
|BGB|A|0.024000|0.023637|-0.000363|
|BGB|D|0.023894|0.024262|+0.000367|
|resp_maint|A|0.089700|0.089338|-0.000362|
|resp_maint|D|0.076707|0.077450|+0.000743|
|resp_growth|A|0.142513|0.142569|+0.000055|
|resp_growth|D|0.151394|0.151755|+0.000362|

## 比湿变化

可比较的 C3 入口不含首步。以下等权平均先在站内对参数组及种子取均值，单位 g kg⁻¹。受光组用同一步短波，受光有水组另要求原物理供水大于 1e−8。

|58 站|原有偏差|下限后偏差|原有 MAE|下限后 MAE|
|---|---:|---:|---:|---:|
|all|-0.209643|-0.168136|0.503962|0.461673|
|light|-0.385386|-0.331465|0.654114|0.599490|
|light_wet|-0.407044|-0.354072|0.679070|0.625379|

这一自主干预同时改变后续冠层与网络状态，因此其比湿和碳误差变化与 B6a 在固定轨迹上的逐点投影有不同含义。所有站均已参与训练。

## 原始证据与复算

两个单核工作进程合计 0.141 核时，最大工作集 830.2 MiB。独立读回 99.5 CPU 秒，最大工作集 384.0 MiB。
- [逐站、种子及六分量误差](BRIDGE_FLOOR_SITES.tsv)
- [共同完整站及分量汇总](BRIDGE_FLOOR_EFFECTS.tsv)
- [逐臂数值与计时](BRIDGE_FLOOR_ATTEMPTS.tsv)
- [零改动原始控制](BRIDGE_FLOOR_CONTROLS.tsv)
- [原 B3 评分重读](BRIDGE_FLOOR_BASIS.tsv)
- [逐臂比湿与供水分组](BRIDGE_FLOOR_HUMIDITY.tsv)
- [比湿统计汇总](BRIDGE_FLOOR_QLEVELS.tsv)
- [原始证据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/floor)

```powershell
$env:PJRT_NPROC='1'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'; $env:JAX_PLATFORMS='cpu'; $env:JAX_ENABLE_X64='1'
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_floor --root E:/ORCHIDEE-MAN-JAX --trace E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/trace --metrics E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/metrics --humidity E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/humidity/old --cache tmp/bridge_traces/cache --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/floor/seed43 --seed 43 --cpu 10
# 另一份将目录和种子换成 71，CPU 换成 14。
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_floor_summary --root E:/ORCHIDEE-MAN-JAX --trace E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/trace --metrics E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/metrics --humidity E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/humidity/old --floor E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/floor --cache tmp/bridge_traces/cache --output research/monthly_coarse_graining --cpu 10
```
