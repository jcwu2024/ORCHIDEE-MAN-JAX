# 第一版与后续训练的逐站比较

**问题**　用新损失或更完整的日碳处理后，模型能否在同样站点上，同时改善整体轨迹、改参数后的响应和数十年模拟？四轮续训表明，一个站点或一项指标的改善不足以支持更换模型。若完整重训能同时降低三项误差，还须看是否保留原覆盖、每站是否同向以及同一预算的对照。新空间证据仍需独立取得。

**图的读法**　采用三栏定量比较，每个站用候选误差减第一版同站误差。左侧负值为改善，零线表示与第一版相同。列内小圆点表示所有可配对的站，菱形是各站等权均值。纵向稍微错开各站以分辨重合点。单种子 17，固定站点，图中不推断置信区间或显著性。

| 栏 | 为什么要看 | 计算口径 |
| --- | --- | --- |
| a | 同一组生态参数下，碳量时间序列能否更准 | 开发验证组 8 站，六年，轨迹误差 A，包含原配置和两种混合干预 |
| b | 调参后两个模型的预测变化能否更一致 | 同组同站，六年，参数响应误差 D，比较干预相对各自基准的变化 |
| c | 改善能否维持到长期 | 原定 4 个长训练站，连续 48 年的后 24 年，原配置累计 GPP 绝对百分误差之差，单位为百分点 |

只读取[观测续训](V2_OBSERVATION_RESULTS.md)、[同冠层续训](V2_SIGNED_RESULTS.md)和[完整重训方案](V2_CHECKED_PLAN.md)对应的原非负日入口复核。229 站缺开发验证参考，083 站缺长期参考，在数据表中保留失败和空值。原协议中断的 `process` 组没有末步，不能画成一个完整模型。各组的训练检查状态和训练站覆盖须合看[勘误](V2_CHECKS.md)与相应的逐站结果。测量的是快速模型和紧凑物理列间的差异，未运行新的反演。

绘图延续项目 Python 与 Matplotlib 工作流。按 183 mm 双栏宽度输出，文字不小于 5 pt，保留带可编辑文字的 PDF 和 SVG、PNG 预览、原值与配对差 CSV、输入与输出摘要、三栏对齐及 PDF 文字与碰撞检查。

## 配对结果和检查

[完整重训结果](V2_CHECKED_RESULTS.md)显示，只修复训练路径，平均变化在图示尺度上接近零。重训时加同冠层约束后，相对第一版，7 个开发验证站中只有 1 站同时降低 A 和 D。后 24 年原配置累计 GPP 的平均绝对百分误差降低 0.35 个百分点，长期结果来自 3 个训练站。尚无一组新权重同时显示出稳定的轨迹与响应改善。

图的前三行是原非负日路径续训，中间两行是保留负日储备处理的续训，均为 4 轮。最后两行从水热预训练末步重新训练 10 轮，均启用日负值处理和加固后的逐步检查。每行从上到下的小圆点保持原分组站序，中间稍留空隙放置均值。不同列站点集合见上表，不连线，不按误差排序。原始站点、原误差、新误差、配对差和失败状态见 `stations.csv`。

| 面板 | 原始与有效配对数 | 逐栏检查 |
| --- | --- | --- |
| a | 56 / 49 | 站均值与逐站 A 逐项对应，负向改善和大幅退化均在横轴范围内 |
| b | 56 / 49 | 与 a 共用标准化差值横轴。第 163 站增量和接近零的站点均保留 |
| c | 28 / 21 | 从每站后 24 个年度通量重新累加，先取每个模型百分偏差的绝对值再相减。正负号和单位通过核对 |

共 140 行，119 个有效配对，21 个无物理参考的位置为空。另行读取三份复核报告的逐站值和年度通量，图表数值在 10⁻¹⁰ 内相符。第一稿 `presentation` 和定稿 `presentation_final` 的 CSV 逐字节相同。定稿统一前两栏坐标轴并增加行间辅助线。两稿都保留核验记录。

最终图幅为 183 × 124 mm，Microsoft YaHei、Matplotlib 3.10.9。源检查 21 项通过，渲染后对齐检查通过。PDF 最小字号 6.5 pt，三栏文字与数据无碰撞或裁切警告，已逐栏检查 PDF 渲染。没有模型重跑、平滑、填补缺测或显著性检验。以下为研究目录 `v2_20261220/presentation_final` 内的文件。对应核验记录位于 `presentation_final_qa`。

| 文件 | SHA-256 |
| --- | --- |
| complete.json | `e2945e487fda7a2bec42e31cfd1d1f031958ec6c240d8fdbd8257180197f5f20` |
| comparison.pdf | `9590a2a41b833ceaba5f1295f17ce02f7eda6a53d30f9112d46fe3ac524921bc` |
| stations.csv | `b345aab22008662e87471f4ac970bf8859376af7401837e8305102cc04702aa7` |

## 复绘

沿用[复算设置](V2_REPRODUCE.md)中的 `$v`、`$fresh` 和 `$m`。以下调用本机已有的绘图检查工具。PDF 和表格可以独立阅读。

```powershell
$qaTools = Join-Path $env:USERPROFILE '.codex/skills/nature-figure/scripts'
$env:MPLBACKEND = 'Agg'
$chart = "$fresh/presentation_final"
conda run -n py312 python -B "$qaTools/validate_figure.py" research/monthly_coarse_graining/v2_figure.py --strict
conda run -n ORCJAX --no-capture-output python -B -m "$m.v2_figure" --pilot "$v" --output $chart --audit-scripts $qaTools --cpu 16
conda run -n py312 python -B "$qaTools/audit_pdf_text.py" "$chart/comparison.pdf" --min-pt 5
conda run -n py312 python -B "$qaTools/audit_figure_collisions.py" "$chart/comparison.pdf" --json-out "$fresh/collision.json" --overlay-pdf "$fresh/overlay.pdf"
```
