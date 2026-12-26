# D8 配对实验复核与恢复

[登记方案](NET5_PROTOCOL.md) · [结果](NET5_RESULTS.md) · [扩样清单说明](NET5_SUPPLY.md) · [发布索引](NET5_MANIFEST.json) · [D7 数据与完整物理参照](JOINT_METHOD.md)

## 复核范围

- 本研究树在 `research/efficient-differentiable-hybrid`。起点 `a57d8bd60cfe58de9bbf12ae61cec483d5275987`，登记与启动版本 `108ad25581f7cc420d57597266c396de53144b12`。物理包 Git 树 `6219279e75803ed1d36847771e56e18689a55001`。原参数、ARJV、气象、冷启动、建群、时钟及守恒约束沿用 D7。所有阶段从各自的 `inputs.json` 和 `run.json` 追溯代码、包摘要和运行参数。Windows 本机 ORCJAX，Python 3.11.15、JAX 和 jaxlib 0.10.1、NumPy 2.4.6、Optax 0.2.8，单核 CPU、float64。
- D7 方案 C 的前 140 步来自 A。用 [D7 发布索引](JOINT_MANIFEST.json) 固定 A、C、D4 M96 包及两套评价收据。重开第 0、1、140、280 步权重与 Adam，核对起点、分叉与末步。按旧损失复算第 1、141 步的逐项损失、约束、梯度及更新摘要。另对照第 1 步模型和 Adam 的每个数组。旧臂的其他步骤使用已封存的历史，未重训。
- G 使用相同的 78,312 参数网络，从 D4 第 1404 步、零土壤投影及全新 Adam 起步。只在原目标上加入[预先固定的五年项](net5_loss.py)。第 1 步起全程重训，核验所有 280 次抽样、训练张量、初始归一化及每个检查点。每步一站 18,250 天，前 10 站各 14 次，第二阶段 14 站各 10 次。重复更新不增加可用站年。检查反向传播与正向方向导数时，只测首站土壤投影权重方向。
- 两臂训练使用有符号日 GPP。评价另按严格和有符号各自独立运行，分母固定。以同一完整 JAX 原参日序列评价生物量与碳通量。水热误差以紧凑列标签为参照。旧物理配对严格通过与仅供方法研究由 [D7 用途表](JOINT_USE.tsv) 决定，与网络能否从严格入口跑完是两个判断。
- 三种误差均在站内先取绝对值再做平均。五年净变化包括从零活碳库到 1965 年末的一窗。后 15 年为 2010 年末减 1995 年末。逐站差为 G 减 C，负值为改善。`NET5_GROUPS.tsv` 的 `n` 是原始分母，`common` 是共同成功数。剔除特定站只检查结果是否受其支配。无随机种子重复、置信区间或显著性检验。正式留出未启封。
- 323 诊断只重放一次 G 的有符号末步预测，沿用 [D7 日初叶面积记录方法与源位置](JOINT_METHOD.md)。记录前后全部 18,250 天的六项输出须在绝对差 1e-8 以内。参照与 C 的已有叶面积取 D7 的 `canopy-02`。半小时末比湿和供水先算各时次绝差，再平均 1961–1964 年。未做因果干预。

### 末步训练目标的补充复算

为区分“没有拟合好新增项”和“只在其他站失效”，评价结束后做一次描述性复算。仅取原 14 个训练站。对 C 与 G 的有符号末步输出，用同一站原训练缓存的 `obs` 作目标，以登记的逐站尺度重算两种生物量的五年 Huber 均值，不乘 0.2。它不取代对完整 JAX 的评价，不据此筛选站点或另选权重。各站结果保存在研究包 `logs/terminal-training-huber.json`，按种类顺序为 AGB、BGB。对首步用原 M96 的 101.0-091.0 日序列复算，与新损失中两项的最大差为 1.56×10⁻¹⁵ 以内。

以下为等价的 NumPy 核算方法。`y` 和 `x` 均为按原顺序排列的 18,250 行六列日数组。用 `joint_common.example` 取得训练缓存，预测取相应 `signed.npz` 的 `obs`。恢复训练目标时按下文追溯到各站的原始数据包。

```python
import numpy as np

def increments(a):
    yearly = np.diff(a[364::365, 2:4], axis=0, prepend=np.zeros((1, 2)))
    return np.stack([yearly[i:i + 5].sum(0) for i in range(46)])

def compare(y, x):
    ref = increments(y)
    scale = np.maximum(0.25, np.sqrt((ref * ref).mean(0)) * 0.1)
    q = abs(increments(x) - ref) / scale
    return np.where(q <= 1, q * q / 2, q - 0.5).mean(0)
```

## 从归档复算已发布结果

读取原始研究包，不需要复训或制数。下列命令均从 C 盘混合模型研究树调用。设 `$view` 为**尚不存在**的恢复目录，需有约 1 GiB 空间并保留程序的可用空间余量。可把两个研究包按原结构放到另一处资料根。恢复时请保留 D7 依赖，勿向冻结目录写入。

```powershell
$m = 'research.monthly_coarse_graining'
$d = 'research/monthly_coarse_graining'
$archive = 'N:/jcwu/ORCHIDEE-MAN-JAX'
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'joint_ac0e292d'
$env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$rel = Get-Content -LiteralPath "$d/NET5_MANIFEST.json" -Raw | ConvertFrom-Json
$view = Join-Path $env:TEMP ("net5-recovery-" + [guid]::NewGuid())
conda run -n ORCJAX python -B -m "$m.net5_bundle" --archive-root $archive --cpu 10 restore --output $view --pin $rel.archive.complete
```

`net5_bundle` 逐项核对索引、整个 ZIP 和成员字节，将 D7 与 D8 依次恢复到不同子目录。D7 含原 M96、对照 C、完整 JAX 十列日量和 D7 训练证据。D8 含新增训练、权重、Adam、历史、末步评价、图、检查日志和扩样元数据。`net5_verify` 先从恢复目录重建四张评价表并逐字节对照，再直接读每日 AGB/BGB，通过逐年差分并累加 5 年或 15 年复核站点、配对差和分组值。另以日初叶面积复算诊断表。此过程不依赖 D5–D7 的大体积半小时数组。

## 研究运行记录

以下为生产证据时的调用方式，仅供复现。再次运行须另用空白 D8 目录并保留原数据。重新训练还需 D4、D7 两个模型来源和 D5、D6、D7 的原参训练分片。按 [D7 恢复说明](JOINT_METHOD.md) 逐站选择 `JOINT_USE.tsv` 的 `provider`、缓存摘要和 `base`。不得把 `--root` 指向已发布的 D8 批次重跑。环境同上，`$root` 为资料根，`$scratch` 为独立编译缓存。实际启动命令、步骤执行时间及等待回执见每个阶段目录。

```powershell
$env:ORCHIDEE_REPO_ROOT = $root
$out = "$root/outputs/research/monthly_coarse_graining/net5_a57d8bd6"
$cfg = @('--root',$root,'--cache',$scratch,'--cpu','10')
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.net5_fit" @cfg
$fitPin = (Get-Content "$out/fit-01/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.net5_eval" @cfg --fit-pin $fitPin
$forecastPin = (Get-Content "$out/forecast-01/complete.json" -Raw | ConvertFrom-Json).report
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.net5_scores" @cfg --forecast-pin $forecastPin
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.net5_canopy" @cfg --forecast-pin $forecastPin
$reportPin = (Get-Content "$out/report-01/complete.json" -Raw | ConvertFrom-Json).report
```

制图用 py312 和 Matplotlib，在 `PYTHONPATH` 中配置 nature-figure 的 `scripts` 目录。`$fig` 为新目录。先用 `validate_figure.py --strict` 核绘图源，再检查实际输出 PDF 的文字、碰撞和各图对齐。两种入口都记入成绩表。仅当入口的成败或生物量轨迹有差异时附有符号入口图。图用原值，未平滑或补绘失败站。扩样清单调用见[只读预检](NET5_SUPPLY.md#只读预检)。本批证据均完成后归档。

```powershell
conda run -n py312 python -B -m "$m.net5_draw" --study $out --report-pin $reportPin --output $fig
conda run -n ORCJAX python -B -m "$m.net5_bundle" --archive-root $archive --cpu 10 pack --root $root --report-pin $reportPin
```

训练、评价与数据预检相互独立。归档命令只接受已审阅的目录及表格，并要求新目标不存在。回读时采用发布索引中的摘要，无需执行打包命令。
