# ORCHIDEE-MAN-JAX

[English](README.md) · [安装](docs/installation.md) · [输入数据](docs/data-layout.md) · [运行指南](docs/running.md) · [验证方法](docs/validation.md)

ORCHIDEE-MAN-JAX 是 [ORCHIDEE-MAN 红树林模型](https://doi.org/10.1029/2025MS005185) 的 JAX 可微实现。
它模拟水分、盐度和潮汐如何影响红树林的光合作用、呼吸和生物量。研究者可以将模拟结果与 Fortran 原模型对照，也可以计算碳通量和碳储量对模型参数的敏感度。

当前支持红树林植物功能型（PFT14）。各格点独立运行，模型每半小时计算水分与能量交换，每天更新植被碳库，并将年末状态传入下一年。

## 无需外部数据即可复算的示例

使用 Python 3.10 或更高版本的标准库，即可从仓库中的两份 JSON 文件复算梯度表和合成试验的损失。

```bash
git clone https://github.com/jcwu2024/ORCHIDEE-MAN-JAX.git
cd ORCHIDEE-MAN-JAX
python -B docs/source_audits/pft14_gradient_cpu_readback.py
```

输出中的 `shared.total` 给出三个站点共享参数更新前后的总损失。更新一次后，损失从 **13.3155 降至 5.5171**。这一步使用已保存的模型输出。重新运行模型需要下列外部输入。

## 运行一个站点

建议使用 Python 3.11 或 3.12 和 [uv](https://docs.astral.sh/uv/)。请按[数据目录说明](docs/data-layout.md)设置输入、参考和输出路径，并按[数据清单](manifests/paper_pft14_data.yaml)准备气象驱动、静态场及站点配置。

```bash
uv sync --frozen
uv run --frozen orchidee-jax inventory --config configs/orchidee_man_250919.yaml
uv run --frozen orchidee-jax run --landpoint-id 001.0-071.0 \
  --start-year 1961 --years 1 --initial-state cold-start \
  --output "$ORCHIDEE_OUTPUT_ROOT/001.0-071.0-1961.json"
```

[运行指南](docs/running.md)介绍了如何保存断点、连续模拟多年，以及如何对照论文的 [669 个站点](manifests/landpoints_669.json)。

## 验证范围

| 试验 | 结果与适用范围 |
| --- | --- |
| [1961–2010 年前向模拟](docs/source_audits/pft14_whole_site.md) | 669 站中有 598 站的总初级生产力（GPP）、净初级生产力（NPP）、地上和地下生物量均通过年度及时间序列判据。71 个超差站中，4 站的对照试验证实，萎蔫阈值附近的浮点微差改变了根系取水，影响随时间放大。另 67 站尚未完成归因。 |
| [年末生物量与净增长](docs/source_audits/pft14_growth_and_supply.md) | 早期复核选取了 68 个超差站。对比 2009 和 2010 两个年末的库存，其中 7 站的地上或地下生物量增减方向在 JAX 与 Fortran 中相反。 |
| CPU 梯度验证 | 在一个站点验证了四个参数对四项年度输出的导数，在短时间窗检验了反向求导，并在三个站点的两日合成试验中更新了一次共享参数。 |

669 站前向对照早于梯度验证。各试验的代码版本、单位与容差见[验证说明](docs/validation.md)，梯度计算及对照方法见[中文方法文档](docs/source_audits/pft14_gradient_validation.md)。结论仅覆盖已测试的 PFT14 配置和时段。

## 原模型文献

Zhao, Z., et al. (2025). *ORCHIDEE-MAN: Incorporating Mangrove Processes in the
Global Vegetation Model of ORCHIDEE.* Journal of Advances in Modeling Earth
Systems, 17, e2025MS005185. [doi:10.1029/2025MS005185](https://doi.org/10.1029/2025MS005185)

原 Fortran 源码树和科学数据需另行获取。本仓库目前尚未指定软件许可证。
