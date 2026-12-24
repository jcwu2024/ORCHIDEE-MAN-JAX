# D4　生物量轨迹和过程诊断

[研究结论](GROWTH_RESULTS.md) · [离线读图](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/viewer-02/biomass.html) · [打包下载](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/ORCHIDEE-MAN-D4.zip)

## 1　看所有模型平均差多少

[PNG](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-comparison-01/comparison.png) · [矢量 PDF](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-comparison-01/comparison.pdf) · [逐年数据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-comparison-01/annual.tsv) · [净增长配对](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-comparison-01/growth.tsv)

图 a–d 为五份冻结权重在共同严格通过站上的年末绝差，先对每站计算再按站等权。橙色为 M96，蓝色为双层多任务 LSTM，浅色虚线第 9 轮、深色实线第 18 轮。M48 只有第 9 轮对照。浅蓝阴影为最后 15 年。长记录训练组在前 35 年参与训练。开发站完全没有进入训练，最后 15 年同时考察跨站和跨年份。纵轴按同一生物量在两组间共用。先看后期两组误差的走势，再看[全部失败和分母](GROWTH_FAILURES.tsv)。

图 e、f 比较 1995 年末至 2010 年末每条轨迹自身净增量的绝差。点是第 9 轮减第 18 轮的站均值。正值表示改善。横线是逐一移除一站后的均值范围，只反映对单站的敏感性，没有统计置信区间的含义。注意 LSTM 在开发组的地下净增长误差变小，库存误差却变大。[具体分解](GROWTH_ANALYSIS.md)

## 2　看六个开发站长成什么样

[PNG](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-development-01/development.png) · [矢量 PDF](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-development-01/development.pdf) · [逐站数据](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-development-01/sites.tsv) · [登记分母](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-development-01/status.tsv)

六个可比较站，每站上排地上、下排地下。黑线为同一原参数的物理参照。每个小图的纵轴单独标注。图内只列 M96 和 LSTM 的续训前后，随图逐站表包括 M48。横轴保留 50 个年末原值，没有平滑或跨年校正。321 多训后 M96 接近物理参照。261 在前期几乎重合，2000 年后开始少长。339 在后期长得过快。重合处可用交互图单独隐藏模型。开发组另两站无法取得完整物理参照，原因见[开发站结果](GROWTH_DEV_RESULTS.md)。

## 3　看水热偏差如何传到生物量

[PNG](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-mechanism-01/mechanism.png) · [矢量 PDF](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/figure-mechanism-01/mechanism.pdf) · [干预和配对说明](GROWTH_MECHANISM_FIGURE.md)

这张图使用第 9 轮 M96 和原四网络共同成功的 66 个长记录站。预选三个大偏差站，另 63 站检查结论能否推广。只有无替换基线才是自主推演。图中的其他曲线借用了物理过程量，不参与模型排名。

## 离线查看及核验

- 解压后直接打开 `biomass.html`。组平均可看逐年库存绝差或从 1995 年末累计的净增量绝差。点选一个站可看各模型的实际轨迹及有符号差，拖动下方年份读数。模型开关只隐藏曲线，不改变评分样本。前 6 年训练的四站有单独的短记录组。
- 从 86 个站、两入口和五份权重共登记 860 条比较，读入 821 条完整轨迹，缺少物理参照的 20 条和混合模型失败的 19 条均不补值。在本机后台浏览器核对 172 个站点和入口组合、504 次逐站视图选择、7,389 组两库读数。另核对组平均、失败提示、图例及 390 像素宽屏显示。第 2 版补充未配对站的说明，数据与第 1 版一致。
- 三幅图均保留 183 mm 宽的 PDF、SVG、300 dpi PNG 和 600 dpi TIFF，源表及核对文件在每个图目录中。两幅新图的 21 项源码预检均通过。PDF 最小字体 7 pt，分别有 83、84 段文字。面板对齐检查分别 5、11 项，均未发现图文碰撞、越界或对齐问题。图 3 的检查见[单独登记](GROWTH_MECHANISM_FIGURE.md)。
- 复绘使用 [growth_outcome_plot.py](growth_outcome_plot.py) 和 [growth_figure.py](growth_figure.py)。在研究树根目录、ORCJAX 及已安装的 nature-figure 脚本下执行，输出路径须为新目录。生成图的输入来自[正式核验](GROWTH_METHOD.md)。

```powershell
$out = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80'
$env:PYTHONPATH = 'C:/Users/admin/.codex/skills/nature-figure/scripts;' + $env:PYTHONPATH
$inputs = @('--review', "$out/review-01", '--yearly', "$out/readback-01", '--audit', '9df3188d0d73fa600b68ad1eca71ed90e4bb72952abee3e0c4c6a6c21fc2ffb3')
$m = 'research.monthly_coarse_graining.growth_outcome_plot'
conda run -n ORCJAX python -B -m $m @inputs --figure comparison --title 'M96 续训后，开发站平均误差下降，长记录训练站变化较小' --output "$out/figure-comparison-recheck"
conda run -n ORCJAX python -B -m $m @inputs --figure development --title '六个未参与训练的开发站的 50 年生物量轨迹' --output "$out/figure-development-recheck"
```
