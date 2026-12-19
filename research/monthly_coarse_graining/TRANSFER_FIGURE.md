# 原物理模型参数回代的站点图

## 要回答的问题

把快速模型建议的参数原样交还给物理列后，同一个站的拟合误差是否降低？如果原参数本来就正确，会被调偏多少？只用前三年估计得到的参数，放到更远的未来还有效吗？

[空间确认](CONFIRM_PROTOCOL.md)和[长期预报](FORWARD_PROTOCOL.md)用同一批站，但每站的目标数量不同。图只使用两份已核验的原始报告，不读取可选物理复核的去留决定。每个原始空间块在图上只占一行，保留 16 个原名额和抽样顺序，避免将同站的多个情景视为多个独立地点。用横向位置、符号与颜色区分原配置、普通反演、加权并带先验的反演。各面板内越靠左越好。

## 三个量

1. 改变参数后，前三年物理拟合损失。各站四种干预，每种无噪和加噪各一次。仅在八个目标均配对成功时，分别计算三种参数配置下干净物理目标损失的中位数。损失为 78 项标准化残差平方和的一半。横轴采用平方根间距，刻度保留原损失值，零值可呈现。
2. 原参数正确时，反演造成的最大偏移。各站两个不变对照，每种方法取两个对照与四个参数上的最大绝对百分误差。原配置为零。这个量描述该站遇到的最大误调，不能视为逐参数典型误差。两个对照均配对成功才显示。
3. 更远未来的物理预报误差。每站只看预定的一种加噪干预，展示 1969–2010 年物理预报相对干净真值的 1092 项标准化残差均方根。三种配置共用同一个长期真值，缺少某条轨迹只影响依赖它的点。站内目标与前两栏不同，三栏不连成时间序列。

展示站号、缺失原因简写、单位和方法图例，同时提供原数值 CSV 与两份上游报告的 SHA-256。CSV 中零值和空值严格区分。图是既有结果的描述，不增设检验门槛或选择规则。

## 成图和复核

本次使用 `shared_20261219/presentation_v2`。第三栏实测范围约为 0.213–113.337，横轴取对数以分开小值，刻度仍为原单位。若可用值中含有真零，自动改用线性轴，既不加常数也不丢点。第一栏仍为平方根间距，第二栏为线性。三栏保留了原 16 个空间块，其中前两栏 15 站可评，最后一栏 11 站可评。各行只表示同一站的三个参数配置，线段不代表时间先后。

逐行对照[三年估计与对照](CONFIRM_RESULTS.md)及[长期物理回代](FORWARD_RESULTS.md)的原报告，三栏原数值及缺失位置均一致。与改轴前的 `presentation/stations.csv` 逐字节相同。图幅 183 × 154 mm，使用 Microsoft YaHei、Matplotlib 3.10.9。检查通过面板对齐、PDF 最小文字 6.1 pt、无文本间距及碰撞警告，并查看 PDF 渲染。检查记录在 `presentation_v2_qa`。

在研究树根目录运行下列命令。目标目录必须是新目录，复绘时请另取目录名。对齐检查依赖本机 nature-figure 工具，生成的 PDF 和 CSV 可直接阅读。

```powershell
$x = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219'
$scripts = 'C:/Users/admin/.codex/skills/nature-figure/scripts'
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.transfer_figure `
  --forecast "$x/forward/audit" --audit "$x/confirmation/audit/report.json" `
  --output "$x/presentation_v2" --audit-scripts "$scripts" --cpu 16
```

| 文件，相对于 `$x` | SHA-256 |
|---|---|
| presentation_v2/complete.json | `85a4414b30bfdef82fad549af005c62f282b194995579a12f2a85cbd0676972a` |
| presentation_v2/transfer.pdf | `5c8fe5c6ad28b9d8294e5cc62260aa63cefd610317d24d04f4f19be22edbffaa` |
| presentation_v2/stations.csv | `b4d3f0a682d91f39cb08f53031f7bead05c2d06170e0841d9104502dda6ac2e0` |

同一目录另有 SVG、360 dpi PNG、600 dpi TIFF、原始报告散列和对齐记录。
