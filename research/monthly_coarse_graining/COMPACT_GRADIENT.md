# 物理列与旧水文网络的参数敏感性

这些检查固定年末初态，使用同一原始强迫、年度交接和实际参数。变量顺序为 VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME，ARJV 单独固定。所有数值均为本地 CPU、启用 x64。研究脚本运行时以脚本 SHA、实际参数、归档身份和时钟为准。[运行包与轨迹](COMPACT_RUN.md) 说明适用范围和初始状态。

## 先对接交付驱动的全年梯度

[compact_gradient_reference.py](compact_gradient_reference.py) 核对 359 站 1963 年全年，365 天的 GPP、NPP、AGB、BGB、维持呼吸和生长呼吸均取日均，求每单位**物理参数**的导数。输入包括原始年末状态、强迫、配置、有效 deck 及已归档 CPU 正向导数。物理包源码、设计、普通前向、导数、起始钟和参数实值均核对，deck 只容许指定四个数值的文本格式差异。

物理列与交付 JVP 的 24 个导数最大绝差 1.53e−13。旧水文网络在该站方向符号一致，量值仍有偏差。VCMAX25 对 GPP 的导数从 0.03095982 变成 0.03116232（约 +0.65%），对维持呼吸的导数从 0.00193565 变成 0.00219509（约 +13.4%）。

## 再检查完整三年轨迹内部是否自洽

[compact_sensitivity.py](compact_sensitivity.py) 用各参数相对本站实际值的**乘数**求导。四通量取全期日均，AGB 与 BGB 取期末值。正向模式给出 4×6 矩阵，反向模式求同一组输出按 `[1,0.2,0.1,0.05,0.1,0.1]` 加权相加的梯度。该线性组合只用于导数核验。对同一模型的 JVP 和 VJP 比较采用绝差 1e−9、相对差 1e−8 的混合门限。中心差分各元素允许 `1e−6 + 1e−4 × max(|AD|,|FD|)`。分别列出两种步长超限数，不按最有利的步长删去超限结果。

| 站号 | 模式 | 正反向最大绝差 | 正反向通过 | h=1e−4 超限数 / 24 | h=1e−6 超限数 / 24 |
|---|---|---:|---|---:|---:|
| 109 | 物理 | 2.13e−10 | 是 | 18 | 12 |
| 359 | 物理 | 1.55e−13 | 是 | 18 | 0 |
| 109 | 旧水文网络 | 8.95e−8 | 否 | 18 | 21 |
| 359 | 旧水文网络 | 8.88e−15 | 是 | 0 | 0 |

[compact_local.py](compact_local.py) 同时检查两侧差商和日门。109 物理列在步长 1e−6 下，VCMAX25 和维持呼吸斜率的负扰动都改变了第 465 天的有光供水时段数。在 3e−7 及 1e−7 下这两轴的 12 项均通过，再缩小会放大舍入误差。109 旧水文网络即使至 1e−9 也不能由这一解释消除所有偏差。局部可微只描述当前分支。

**有限幅度检验另算。** 109 物理列首 101 天，单独把 VCMAX25 乘以 0.9、1、1.1 后，GPP 合计依次为 13.461376、7.654834、14.722419 g C m⁻²，零 GPP 天数依次为 18、64、17。这与完整驱动的同条件干预相符。两侧都可能比中心更高。任何用于反演的候选都要核验对原物理的有限幅度响应及参数回代。

## 复现与结果

沿用 [运行示例](COMPACT_RUN.md) 的 `$root`、`$common`、`$c` 和 `$m`，在研究工作树根部运行。原结果保存在 `$c/{gradient-control,gradient-learned,sensitivity-control-1095,sensitivity-learned-1095,local-control,local-learned}` 下各站目录。旧网络调用需给每个命令加 `--learned`，输出到另一组新目录。旧网络 109 正反向未通过，程序先写报告再以非零状态退出。

```powershell
conda run -n ORCJAX python -B -m "$m.compact_gradient_reference" @common --case "$c/cases/359" --output "$c/repeat/gradient-control/359"
foreach ($s in '109','359') {
  conda run -n ORCJAX python -B -m "$m.compact_sensitivity" @common --case "$c/cases/$s" --days 1095 --repeats 2 --output "$c/repeat/sensitivity-control-1095/$s"
}
conda run -n ORCJAX python -B -m "$m.compact_local" @common --case "$c/cases/109" --previous "$c/repeat/sensitivity-control-1095/109" --axes VCMAX25 MAINT_RESP_SLOPE_C --output "$c/repeat/local-control/109"
```

旧水文网络多年的反传训练和留出复测见 [COMPACT_FIT.md](COMPACT_FIT.md)。模型内部的正反向一致、模型对参数作用的保真度和真实观测对参数的可辨识性需要分别验证。
