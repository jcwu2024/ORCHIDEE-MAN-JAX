# ORCHIDEE-MAN 高效可微混合模型独立运行示例

从这里开始可以检查三个环节。先连续模拟 48 年，再看四个生态参数对月观测的局部影响，最后用合成观测估计参数。模型逐日推进，月尺度用于汇总输出。两个例子来自不同站点，不用 021 站的天气去拟合 131 站的观测。

本包使用第一轮冻结的 `roots_joint` 混合模型（第 730 步权重），提供以下数值输入。

| 解压后路径 | 内容 |
| --- | --- |
| `rooted-48y/bundle/` | 训练站 `021.0-111.0`，1963–2010 年，完整 17,520 天的气象、数值初态、模型权重和校验清单 |
| `rooted-6y/bundle/` | 测试站 `131.0-091.0`，1963–1968 年，完整 2,190 天的同类输入 |
| `physical-3y/noise0.csv`、`noise1.csv` | 131 站前三年物理模型混合低参数干预（`mixed_lo`）合成观测，两组各 78 个值及其合成误差尺度 |
| `physical-3y/factor/` | 冻结的 78×78 训练误差模型 Cholesky 因子及其校验清单，供 metric 反演使用 |

`SHA256SUMS` 记录包内文件摘要，可用 PowerShell 的 `Get-FileHash -Algorithm SHA256` 核对。每个 bundle 另有 `manifest.json` 和 `RUN.txt`。请保留包内相对路径和原始内容。独立运行指给定一次初态和完整气象序列后，用冻结网络和保留的物理过程连续预报，无需教师轨迹、原训练目录、样本面板或外部冻结文件。ZIP 仅含数值输入、清单及本文，运行仍需兼容的研究分支源码、Git 工作树和 ORCJAX 环境。

## 1. 环境与路径

在 PowerShell 中切换到研究工作树根目录。本文接口已在 `research/efficient-differentiable-hybrid` 的兼容版本 `53b096ccd310317ad91e3892d7ce6edd8e630338` 上核对。数值包对应物理树 `6219279e75803ed1d36847771e56e18689a55001`。运行示例采用 CPU、64 位浮点和单 PJRT/BLAS 线程。

```powershell
Set-Location 'C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX'
git branch --show-current
git rev-parse HEAD:jax_orchidee
conda run -n ORCJAX python -B -c "import sys, jax_orchidee; print(sys.executable); print(jax_orchidee.__file__)"

$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='true'
$env:PJRT_NPROC='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$cpu=12  # 改为机器上可用的逻辑核编号
$m='research.monthly_coarse_graining'

# 解压包时将数据根目录改为实际路径
$data='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/independent'
# $data='D:/independent-example'
$b48=Join-Path $data 'rooted-48y/bundle'
$b6=Join-Path $data 'rooted-6y/bundle'
$factor=Join-Path $data 'physical-3y/factor'
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$cache=Join-Path $env:TEMP "orcjax-independent-$stamp"
$out="E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/independent-repeat-$stamp"
```

确认 `jax_orchidee.__file__` 指向上述研究工作树。`--root .` 指研究源码根，`--bundle`、`--case`、`--fit`、`--factor` 等指数值输入，`$out` 可改为自己的可写路径。各 `--output` 必须是尚不存在的结果目录，每次复算另选目录。程序自动创建输出目录和编译缓存。校验失败时应检查输入摘要及兼容源码版本。

若使用 ZIP 解压目录，可以先检查其中的全部文件。下列代码只读文件，匹配时无输出。

```powershell
Get-Content -LiteralPath (Join-Path $data 'SHA256SUMS') -Encoding UTF8 | ForEach-Object {
    $digest, $relative = $_ -split '  ', 2
    $file = Join-Path $data $relative
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $digest) {
        throw "文件校验失败 $relative"
    }
}
```

## 2. 48 年连续正推（021 站）

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.daily_bundle" verify --root . --cache $cache --cpu $cpu --bundle $b48
conda run -n ORCJAX --no-capture-output python -B -m "$m.rooted_run" --root . --cache $cache --cpu $cpu --case "$b48/case" --fit "$b48/fit" --step 730 --block 365 --scale 1 1 1 1 --output "$out/forward48"
```

`daily.npz` 保存 17,520 天的日尺度状态和诊断，`final.npz` 保存可续算的终态，`run.json` 记录累计通量、期末生物量、源时钟、碳闭合检查、计时及摘要。原完成结果 `rooted-48y/full` 的源时钟从 35040 推进到 876000，日表与原长窗导数试验的正推日表逐位一致。如需运行指定天数，添加 `--days N`；续算用 `--resume <上一段输出目录>` 和新输出目录，保留同一数值包、权重、参数和分块设置。

## 3. 六年月观测算子及四参数 JVP（131 站）

```powershell
conda run -n ORCJAX --no-capture-output python -B -m "$m.hybrid_observe" --root . --cache $cache --cpu $cpu --bundle $b6 --years 6 --scale 1 1 1 1 --output "$out/observe6"
```

`monthly.npz` 保存 `[6,12,7]` 的预测，以及 `[6,12,7,4]` 的两套 Jacobian，分别对倍率和原物理参数求导。`monthly.csv` 可直接查看各月各变量的预测及八列导数。`run.json` 记录日历、参数、输入校验和运行计时。七个变量的顺序为 `GPP, NPP, AGB, BGB, resp_maint, resp_growth, Ra`。碳通量取月内日均值，单位 g C m⁻² d⁻¹；AGB、BGB 取月末值，单位 Mg 干物质 ha⁻¹。`Ra` 为维持与生长呼吸之和。

四个 JVP 贯穿完整时间序列，保留跨日、跨年状态及原模型检查。`--years N` 选择从数值初态起始的完整无闰年前缀。也可添加 `--observations <CSV路径>` 计算观测加权平方损失和完整反向梯度，此时另有 `loss.npz`、`residuals.csv`。CSV 表头为 `year,month,variable,value,sigma`，日期和变量须在选择窗内，`value` 有限，`sigma` 有限且严格大于零，与对应变量同单位。允许缺测日期、不同变量组合及乱序；重复行按各自观测计入。

## 4. 131 站前三年的合成观测反演

两个 CSV 均为 1963–1965 年物理模型生成的合成观测。每年包含 12 个 GPP、12 个 Ra 及十二月末 AGB、BGB，共 78 行。`noise0` 为无附加噪声的合成观测，`noise1` 为带合成噪声的对应观测。

普通反演使用每行 `sigma` 标准化残差，采用四参数有界 TRF 最小二乘，实现通过 `hybrid_estimate`。以下复现两组 CSV 的普通解和冻结 metric 解。

```powershell
foreach ($n in 0,1) {
    $obs=Join-Path $data "physical-3y/noise$n.csv"
    conda run -n ORCJAX --no-capture-output python -B -m "$m.hybrid_estimate" --root . --cache $cache --cpu $cpu --bundle $b6 --observations $obs --years 3 --scale 1 1 1 1 --limit 40 --output "$out/main$n"
    conda run -n ORCJAX --no-capture-output python -B -m "$m.hybrid_metric" solve --root . --cache $cache --cpu $cpu --bundle $b6 --factor $factor --observations $obs --output "$out/metric$n"
}
```

普通解可用于上述七个变量的稀疏混合观测，估计四参数至少需要四行观测，实际可辨识度仍取决于数据 Jacobian。默认从四个 1 开始，最多 40 次残差评估；可选 `--prior <正数>` 增加中心为 1 的独立倍率先验。示例普通解无先验。

metric 解使用固定的训练误差因子对白化标准化残差及其 Jacobian，并包含四参数先验（标准差依次为 0.10、0.25、0.10、0.15）。它只接收准确匹配的冻结 `roots_joint` 权重和完整的 1963–1965 年 78 个唯一观测坐标，自动规范行序，固定三年窗、全 1 初值和 40 次评估预算。其他日期、变量或缺测组合可使用普通反演。

每个解输出 `parameters.csv`（参数原值、初始与最终倍率及物理值）、`observations.csv`（预测及标准化残差）、`estimate.npz`（初始和最终参数下的完整月预测及 Jacobian 等）和 `run.json`（目标、求解状态、界限、局部秩与条件数、提议历史、计时及校验信息）。metric 另有 `weighted.npz` 保存白化量。原完成的数值结果保存在项目 `independent/physical-3y/main0`、`main1`、`metric0`、`metric1` 下（ZIP 仅提供输入）。以下是供核对的最终倍率（保留六位小数）。

| 示例 | VCMAX25 | 呼吸斜率 | 最小分配 | 停留时间 | 最终目标值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| main0 | 0.954633 | 1.115065 | 1.000854 | 1.101091 | 2.821429 |
| main1 | 0.944406 | 1.069575 | 1.173655 | 1.299484 | 58.344692 |
| metric0 | 0.947199 | 1.092058 | 0.975892 | 0.986939 | 0.987616 |
| metric1 | 0.930257 | 1.044846 | 1.024583 | 1.117030 | 27.438975 |

四个解均报告数值求解成功、局部数据 Jacobian 秩为四。两种方法的目标函数不同，目标值应在各自定义下解释。可将 `parameters.csv` 的最终倍率依相同顺序交给 `rooted_run --scale` 或 `hybrid_observe --scale`，从给定初态独立推演；原合成观测试验与已完成求解的数值复核详见研究工作树文档 `HYBRID_ESTIMATE.md`、`HYBRID_METRIC.md` 及原结果 `physical-3y/comparison.json`。

## 5. 参数和适用范围

始终按下表输入四个倍率 `q`，实际物理参数为初始包原值乘以对应倍率，`ARJV` 固定为原站点值。

| 顺序 | 参数 | 物理单位 | 反演倍率下限–上限 |
| --- | --- | --- | --- |
| 1 | `VCMAX25` | µmol CO₂ m⁻² s⁻¹ | 0.80–1.20 |
| 2 | `MAINT_RESP_SLOPE_C` | K⁻¹ | 0.50–1.50 |
| 3 | `ALLOC_MIN` | fraction | 0.80–1.20 |
| 4 | `RESIDENCE_TIME` | 年 | 0.70–1.30 |

正推和 JVP 要求四倍率有限且严格为正，实际 `ALLOC_MIN` ≤ 0.8，同时遵守源模型的碳、供水及其他检查。表中区间为反演边界。JVP 是给定参数与轨迹处的局部自动导数，硬开关的离散跃变没有连续导数。

目前模型及物理对照的已核验范围为暖区、无雪冻、单一已建群红树林 PFT14、USDA 2 矿质土和非动态植被情形。根系版保留原光合、日碳和根取水层的更新，水热状态和边界由神经模型诊断，缺少完整的显式水量、能量及土壤碳收支。新站点需提供兼容的完整数值 `compact_package` 初态、气象和原参数，并通过 `daily_bundle` 打包及校验；不能将本示例任意替换成其他 PFT、气候或土壤条件使用。独立正推、月梯度及合成反演核对说明了接口的可复算性。当前冻结权重在空间转移、长期轨迹与参数响应中仍存在误差，全球可靠同化及真实观测下的参数恢复精度尚未获得验证。
