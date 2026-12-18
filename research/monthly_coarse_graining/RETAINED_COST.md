# 保留原光合与气孔交换的单核成本

[每日接口](DAILY_INTERFACE.md) · [计算脚本](retained_cost.py) · 2026-12-18

**后续基准至少要让原 C3 返回 GPP、冠层结构阻力 rstruct 和蒸腾系数 vbeta3。** 若只使用 GPP，编译器能省去部分水分交换运算。用 GPP 单项估算原光合的保留成本会偏低。

| 原 C3 的输出 | 两次前向中位数 ms | 两次前向加一个方向导数 ms |
|---|---:|---:|
| GPP | 6.036 / 5.970 | 9.476 / 9.271 |
| GPP、rstruct、vbeta3 | 9.282 / 8.449 | 25.286 / 20.938 |
| 再加 gsmean、rveget、vbeta3pot | 8.243 / 7.222 | 27.179 / 28.177 |

每批 16 个日窗口，共 768 个半小时。固定逻辑 CPU 4，预热后正逆序交替九轮，每轮每种六次同步调用。一天沿用四组各 12 帧的条件计算，16 个日窗口批量处理。这里只改变返回值，分组不决定模型反馈间隔。局部导数将所有时刻有效 Vcmax 同乘一个倍率，其他输入固定。两次返回三项的含导数中位耗时分别为 GPP 单项的 2.67、2.26 倍。三项和六项的微小排序不稳定，不推断哪个普遍更快。

## 逐步交叉验证

取 109.0-103.0 站 2002 年 1 月 2–17 日，时钟 718369–719136。与[日内解码试验](DAILY_DECODING.md)同一份交付版记录，读取 359 站既有 PFT14 模板的光层表和共同常数，使用 109 站逐时叶量、气象、有效光合能力、盐潮、ARJV、供水和地表状态。按暖区无雪、无积水蒸发、OK_LAIDEV 关闭的条件，保留裸地与 PFT14 两个槽位。

- `delivery_observer.py` 从 `_paper_next_step_runtime_entry_payload_from_components` 读取 `surface_temp`，其来源为 `orchestration.py` 第 6950 行的 **步初** 地表温度。直接用当帧值配合气压重算地表饱和比湿及截留对蒸腾的修正 vbeta23。C3 内的饱和比湿另用气温求取。
- GPP 与实际记录最大绝差 5.90×10⁻¹⁵ g C m⁻² 以内。三个返回组合的共同值及所测方向导数相符。当前步 rstruct 与下步入口的 768 项阻力记录相比，最大绝差 8.61×10⁻⁹ s m⁻¹，相对二范数误差 1.07×10⁻¹¹。rstruct 是冠层结构阻力，另有叶片气孔相关的 rveget。
- 计时外，按原式组合裸土、露水和蒸腾系数，再给定记录里的能量解 qsol_sat_new，用原 enerbil_evapveg_pft_fluxes 重算实际蒸腾和湿叶蒸发。两项逐帧最大绝差分别低于 2.02×10⁻¹⁴ 和 3.20×10⁻¹⁶ mm。这里核查了给定能量解时的物理接线，未独立预报地表温度，也未测完整能量求解、湿度和截留预处理、水文、网络及长期梯度。
- Fortran `src_sechiba/diffuco.f90` 的 diffuco_main 644–700、diffuco_inter 1426–1553、diffuco_bare 1670–1685、diffuco_trans_co2 2266–2276 与 2884–2969、diffuco_comb 3121–3267，`enerbil.f90` 的 enerbil_evapveg 1768–1781 与 1807–1833。JAX `sechiba/diffuco.py` 3129–3375、3729–3835、4285–4303、4791–4822、4895–5025，`sechiba/enerbil.py` 3283–3415。

## 复算

研究基点 91aece0d，物理包与交付 055207b5 相同。Windows、ORCJAX、JAX 0.10.1、NumPy 2.4.6，双精度单核。计时不含读取和编译。主树 `outputs/research/monthly_coarse_graining/retained_cost_20261218/` 的 aligned1 与 aligned2 各含 run.json，记录命令、脚本与数据摘要、时间分布及内存。合计 75.55 CPU 秒，峰值工作集低于 558 MiB。早期根目录、round2 误用气温算地表饱和比湿，round3、round4 多移了一步，均为排查记录，未计入表中。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$out = "$root/outputs/research/monthly_coarse_graining/c3-$(Get-Date -Format yyyyMMdd-HHmmss)"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.retained_cost --root $root --output $out --cpu 4 --repeats 9 --inner 6
```
