# D4　续训、评价和复算

## 固定比较

[研究结论](GROWTH_RESULTS.md) · [独立模型和运行成本](GROWTH_RUNTIME.md) · [本地与探索1000](GROWTH_CLUSTER_RESULTS.md)

采用[冻结方案](GROWTH_PROTOCOL.md)、[统计口径](GROWTH_SCORING.md)、[原模型及混合模型方法](LARGE_METHOD.md)和[原参数响应规则](LARGE_EVAL_METHOD.md)。这一轮检验在相同站点、配置和模型结构下，多训练九轮能带来什么变化。全部在研究分支 `research/efficient-differentiable-hybrid` 操作，从 `a9103e80` 开始。物理代码树 `6219279e75803ed1d36847771e56e18689a55001` 与 CPU 交付 `055207b5` 相同。站点参照为经核查的紧凑物理列。完整驱动与紧凑列有首日对照，不据此声称完整驱动逐日 50 年等价。

- 本机 Windows、i7-13700、ORCJAX，Python 3.11.15、JAX 和 jaxlib 0.10.1、NumPy 2.4.6、Optax 0.2.8。模型执行为独立单逻辑核进程、CPU 双精度。训练启动提交为 `7c6bf44593312f3e056fd064180ef447d5995f92`。M96 核 6，双层多任务 LSTM 核 4。各次尝试的命令、平台、源码、物理树和版本来自各自的 `inputs.json`、`run.json` 或 `failure.json`。追加训练耗时不含先前的 18 轮水热训练和前 9 轮联合训练。
- [训练入口](growth_fit.py)读取 P3 种子 43 的第 702 步。第零步另存权重、归一化、Adam 计数与两阶矩，核对原档摘要，持续更新至第 1,404 步。两份数据读取顺序完全相同。每轮每站访问一次，站内参数无放回轮换。先[重建前九轮](growth_plan.py)，再接续未用完的配置。每一段训练的九轮均访问 470 个站点配置，覆盖 78 个站点，每轮 2,614 配置年，追加合计 23,526 配置年。水热预训练后使用原 10 项水热和 5 项碳目标联合训练，全程反传，不切断年界梯度。Adam 学习率 0.00025，全局梯度范数上限 1。归一化和轮换只用 P3 的训练窗，开发、独立测试及确认资料不参与。P3 本身经过[物理准入](TEACHER_BULK_RESULTS.md)筛选，模型支持范围会影响样本组成。没有按评价挑选中间步。
- [评价入口](growth_eval.py)重新核对训练收据、固定的 78 站和[开发 8 站](GROWTH_DEV_MANIFEST.json)。旧权重的训练站结果直接复用 D3，五份权重的开发站评价均为本轮新增。续训权重的训练站评价用核 10，开发站用核 12。每站独立从 1961 年初运行到 2010 年末，比较单独的严格和带符号入口。50 年评价没有教师纠偏。开发站没有与训练站相同分辨率的全套水热监督。物理参照失败时不调用网络。续训末步另在 021 站核对独立运行、速度与梯度。
- [三站参数检查](BRIDGE_ORIGIN_PROTOCOL.md)沿用原参数及两组从未训练的四参数联合变化。参照在相同初态下用物理轨迹构造，月均 GPP、自养呼吸和年末两库按原权重比较。1961–1963 年选配置，1964–1966 年看同一条连续物理轨迹承接后的变化。每个模型自身的预测残差代表这项选择检查的实际结果，共同残差只作诊断。物理参照的后期目标差来自已计算的同配置轨迹。没有开展真实观测同化。

## 需要保留哪些文件

- 物理输入与训练样本依赖原 `teacher50_e5c0e4eb`、`teacher_bulk_f660541f` 以及它们绑定的历史材料。既有 P3 训练和评价在 `large_f660541f`。D4 [输出根目录](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80)中，`m96/fit-01`、`lstm/fit-01` 保存训练，`m96-18`、`lstm-18` 保存第 18 轮的评价和模型包。三个原名称下的 `cross-01` 为第 9 轮开发站评价。保留所有失败收据。文件摘要在 [训练与评价索引](GROWTH_EVAL_PINS.json) 和 [复算清单](GROWTH_MANIFEST.json)。
- [收据核查与评分](growth_review.py)核各步的站点及参数、训练损失、梯度、归一化、碳收支与检查点，复核开发参照、站名、时钟及所有原参和扰动记录。[独立复核](growth_readback.py)不导入训练代码或物理模型，直接从日值提取每年末两库，逐站核库存、净增量及两两比较、去站范围和失败站。相同原参物理数据在所有权重之间的文件摘要必须相同。
- [训练损失复核](growth_training.py)与[增长分解](growth_followthrough.py)是分析，不能由训练过程记录的损失推断任一固定权重的得分。站点组成与气候用[同网格核对](GROWTH_DEV_RESULTS.md)及[原 66 站统计](GROWTH_CLIMATE_RESULTS.md)。[三站过程替换](GROWTH_SWAP_RESULTS.md)、[其余 63 站](GROWTH_SWAP_PANEL_RESULTS.md)与[碳收支](GROWTH_BUDGET.md)使用原 M96 第 9 轮。替换结果只用于检验途径。


## 复算正式结果

在现有 ORCJAX、研究树根目录和原数据路径下执行。以下命令只重建统计，不启动训练或新模拟。每次创建新的复核目录，程序会拒绝覆盖。复核收据因工作路径、提交和计时不同会有不同摘要。可逐项比较原收据登记的表和重算的数据文件。逐日复核与抽取脚本使用重算得到的摘要。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$out = "$root/outputs/research/monthly_coarse_graining/growth_a9103e80"
$check = "$out/verify-local-01"
$code = 'research/monthly_coarse_graining'
$m = 'research.monthly_coarse_graining'
$env:ORCHIDEE_REPO_ROOT = $root
$env:PYTHONDONTWRITEBYTECODE = $env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
if (Test-Path -LiteralPath $check) { throw "Choose a new output folder" }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.growth_review" --root $root --cpu 18 --output "$check/review" --pins "$code/GROWTH_EVAL_PINS.json"
if ($LASTEXITCODE) { throw "Review failed" }
$pin = (Get-Content -LiteralPath "$check/review/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.growth_readback" --root $root --cpu 18 --review "$check/review" --pin $pin --output "$check/readback"
if ($LASTEXITCODE) { throw "Readback failed" }
$audit = (Get-FileHash -LiteralPath "$check/readback/audit.json" -Algorithm SHA256).Hash.ToLower()
$inputs = @('--review', "$check/review", '--yearly', "$check/readback", '--audit', $audit)
$census = '88e3e5f3b591fb39e3d600980cdb995897799e9df9e21492dde7d698c81e9d5b'
conda run --no-capture-output -n ORCJAX python -B -m "$m.growth_speed" --root $root --review "$check/review" --pin $pin --cpu 18 --output "$check/GROWTH_PAIRED_TIME.tsv"
conda run --no-capture-output -n ORCJAX python -B -m "$m.growth_objective" --root $root --review "$check/review" --pin $pin --cpu 18 --output "$check/objective"
conda run --no-capture-output -n ORCJAX python -B -m "$m.growth_training" @inputs --root $root --cpu 18 --output "$check/training" --exposure "$out/exposure-01" --census $census
conda run --no-capture-output -n ORCJAX python -B -m "$m.growth_followthrough" @inputs --cpu 18 --output "$check/margin"
conda run --no-capture-output -n ORCJAX python -B -m "$m.growth_accumulation" @inputs --cpu 18 --output "$check/accumulation" --exposure "$out/exposure-01"
conda run --no-capture-output -n ORCJAX python -B -m "$m.growth_tables" @inputs --output "$check/tables"
conda run --no-capture-output -n ORCJAX python -B -m "$m.growth_viewer" @inputs --cpu 18 --output "$check/viewer"
```

## 表和图的入口

- [整体误差](GROWTH_METRICS.tsv)与[跨站逐点](GROWTH_DEVELOPMENT.tsv)中，`early`、`full`、`late`、`end` 为前 35 年、全 50 年、后 15 年、末年库存 MAE。`annual` 为后 15 年年增量 MAE，`net` 为后 15 年累计净增绝差。`physical_late` 与 `physical_end` 给出相应窗口的参照平均库存，便于衡量相对量级。
- [配对与逐站剔除](GROWTH_MATCHED.tsv)只列后 15 年。正的 `gain` 表示改善，稳定性和是否追上的判据见[统计口径](GROWTH_SCORING.md)。[失败清单](GROWTH_FAILURES.tsv)按站、入口、权重列行，开发物理失败会在各个入口和权重下出现，按站去重后才是物理失败数。[三站扰动](GROWTH_RESPONSE.tsv)分开自身及共同残差。
- [正式逐年结果](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/readback-01/year_ends.tsv)与[全套分站评分](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/growth_a9103e80/review-01)仅保留在数据目录。[静态图](GROWTH_FIGURES.md)和[离线读图程序](growth_viewer.py)展示同一份逐年数据。组平均只比较全部候选共同通过的站，单站页不显示失败的轨迹。站点由冻结名单提供，未参与本轮的最终留出资料不会进入文件。


## 这一批结果的核对范围

- 正式汇总版本 `d131fd1f`，`review-01/run.json` 为 `1d83469da7965a27d7fcfb0a95cc4064d99149f5bacaf629cc7681d532609a3c`。实际重放清单见[核对记录](GROWTH_RUNTIME_MANIFEST.json)。独立复核 `readback-01/audit.json` 为 `9df3188d0d73fa600b68ad1eca71ed90e4bb72952abee3e0c4c6a6c21fc2ffb3`。正式图和交互模板收录于 `ca862107`，结果清单于 `77170f5d`。训练、评价、图表和资料包的不同提交分别记录。
- 860 条登记由 86 站 × 5 份权重 × 2 种入口构成。成功 821 条，网络严格失败 19 条，2 个物理缺项重复登记 20 条。由日值重新提取 41,050 条年末结果，复算 3,284 条分站时段得分和 1,152 条配对结果。逐年表 SHA-256 为 `70004230deecfbcb0457fa16e17a6eef2f6d45f3d63bb45c2537a9c02d184f24`。交互图使用 `viewer-02`，从未在站点之间插值。
- 两份末步有相同的 702 次更新名册和样本顺序，摘要 `cc8494ca37743582649cafc836f4dec052ccd1aec303714c1e082f8444bffb5b`。两次训练分别在不同进程使用核 6 和核 4，从各自第 702 步开始，完成后各为第 1,404 步。训练的最大日碳闭合绝差小于 1.75×10⁻¹¹ g C/m²。两份模型用同一对照程序独立重放。上述汇总不更改原收据。
- 关键分析的可核对文件为 `review-01` 下的 `continued.tsv`、`coverage.tsv`、`membership.tsv`、`site_scores.tsv`、`averages.tsv`、`comparisons.tsv`、`signals.tsv`、`drift.tsv` 和 `timing.tsv`。例如复核 M96 额外 9 站时，在 `site_scores.tsv` 限制长记录组、严格入口、后 15 年，求两次 M96 的站名交集。减去 `membership.tsv` 中同组同入口的 `common` 站名，按剩余站对两份 `mae_AGB`、`mae_BGB` 分别取算术平均。
- 资料包使用[本地打包程序](growth_pack.py)。核对研究目录下登记的文件和本地收据，通过后复制三幅图的 PNG 和 PDF、离线交互图、七份紧凑表、摘要与研究结论，生成成员校验值并逐个回读。它只是一份阅读包，不能用来恢复训练。复核时可在上面同一环境下执行 `conda run -n ORCJAX python -B -m research.monthly_coarse_graining.growth_pack --root $root --output "$out/check-D4.zip"`，输出位置不得已有同名文件。

## 交付前复核

2026 年 12 月 24 日，在同一研究树、ORCJAX 和原数据路径，从已提交的训练及评价索引执行上面的完整统计复算。另用核 8 和本轮临时目录，未重新训练或推演。统计表 30 份和正式目录逐字节相同。重生成的 HTML 含有本次复算的两项新摘要，直接按文件核对时不同。分别检查其指向正确的本次报告和复核记录，再仅对齐两项摘要后，网页其余内容完全相同。

本阶段相关测试 52 项通过，覆盖训练接续、准入、过程替换、跨站读回、评分、运行、部署和打包。对本轮改动的 57 个 Python 文件检查 Ruff 通过。两次生成的本地阅读包均为 17 个文件、2,405,402 字节，SHA-256 均为 `d4dcbb4178526f226b83733d72085d63d39306276bbef8404c24d112d207c938`。这些检查没有扩展物理支持域，也不构成独立科学验证。
