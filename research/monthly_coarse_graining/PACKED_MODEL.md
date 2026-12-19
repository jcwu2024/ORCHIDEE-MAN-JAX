# Packed 根支持内核的完整日模型对照

2026-12-19 · [单日与根轨迹证据](PACKED_ROOTS.md) · [原日模型](rooted_model.py) · [独立入口](packed_model.py) · [比较程序](packed_compare.py)

`packed_model` 保持 `rooted_model.begin`、`encode`、`scan`、`integrate`、`trace` 和 `remat` 的接口，从同一状态自行推进，并沿用年初根重置、`daily_reduced.opening/living`、碳有效性、时钟及根支持检查。新解码器只把 `rooted_boundary.uptake` 的调用替换为 `packed_roots.uptake`；没有修改原入口或替换模块全局变量。由于现有解码器和日推进没有可注入的 uptake 参数，新入口保留少量对应的解码、检查和 scan 包装代码，后续原模型变化时必须重新核验。

packed 支持计算及其极小正湿度回退沿用 [PACKED_ROOTS.md](PACKED_ROOTS.md)。物理出处为 `fortran_source/ORCHIDEE/src_sechiba/hydrol.f90::hydrol_soil` 6584–6629、6641–6673，生长量见 6680–6688；代换只改变根支持运算次序，不改变物理门、被选数值、干燥保留或年初重置的定义。该方案不新增完整水量或能量守恒。

本次只选择训练前缀 8 的 `021.0-111.0` 和 `313.0-079.0` 两站，使用 `pilot/roots_joint8` 已有权重，基准及 VCMAX25 0.9 参数各自从同一实际年末初态连续运行 2190 天；未重新训练或访问空间留出。每段 1095 天并保留全部跨段状态，与正常 `rooted_run` 一致。同一逻辑核预热后以原版/packed、packed/原版、原版/packed 交错运行三次，分别同步计时，并对所有日字段、最终状态和已存共享预测逐项核对；独立 `trace=True` 对照汇总供水、每层湿润、根支持、同化、分配和零 GPP 门。导数使用前三年的 `daily_inverse.matrix`，分别对两种实际参数组从固定初态求 78 个校准量的四方向 JVP。计时为本机单核、单线程 x64，训练、标签与强迫准备另计。

## 结果与替换判断

**可作为候选，暂不直接替换原入口。** 两站四个参数组的完整路径和门均通过对照，六年前向单核中位数节省约 4%–10%；一个三年训练样本的权重反传也通过并节省约 8%。收益真实但幅度有限，当前只覆盖两个训练站、两种参数及一个训练样本，还未覆盖完整站点、训练过程和各种临界门情形。单核三次计时和已有编译缓存不足以推断端到端训练或全球吞吐收益。

| 站点 | 参数 | 原版六年前向 CPU 秒 | packed CPU 秒 | 原版 / packed | 三年四方向 JVP CPU 秒，原版 / packed |
|---|---|---:|---:|---:|---|
| 021 | base | 1.047 | 0.953 | 1.098 | 1.000 / 1.063 |
| 021 | vc90 | 1.125 | 1.016 | 1.108 | 1.063 / 0.969 |
| 313 | base | 1.125 | 1.063 | 1.059 | 1.141 / 1.078 |
| 313 | vc90 | 1.141 | 1.094 | 1.043 | 1.063 / 1.063 |

前向列为三次交错同步运行的中位数；JVP 列每种仅一次同步运行，且它先用固定权重编码气象，不能当作有统计把握的速度差。原版六年日表与同权重共享评估的记录逐元素一致。新旧四个组合的 27 个日字段、17 个终态字段及 40 个 trace 字段均在 `atol=1e-9, rtol=1e-10` 内；总体最大绝差为 `7.11e-15`，少量终态字段并非逐位相等。日零 GPP、供水发射、11 层湿润、实际供水、根支持、同化和分配门的差异均为零；四组合三年 78×4 JVP 的 312 项均通过 `atol=1e-9, rtol=1e-8`，最大绝差 `1.07e-14`，无符号差异。两站四个组合零 GPP 天数均为 0，故本轮还没有完整日模型中的断水转换实例；单核的干燥及边界合成检查仍见 [PACKED_ROOTS.md](PACKED_ROOTS.md)。

逐位差异集中在碳诊断：四个组合的 `trace` 中解码器预测和冠层字段逐位一致，而最早不同的日字段分别出现在 021 base 第 112 天、021 vc90 第 17 天、313 base 第 6 天及 313 vc90 第 395 天，均包含氮限制或其相关碳量。021 base 的最终植被碳和月土壤湿度分别相差至多 `7.11e-15` 和 `3.33e-16`；其余三组的最终月土壤湿度差不超过 `3.33e-16`。编译浮点计算顺序可能影响这些末位差，但本次未单独定位原因，不能称为逐位等价。

另在 021 基准训练标签的前三年，用原 `rooted_fit.coupled` 和 packed 入口的相同联合损失对现有全部网络权重求梯度，不执行参数更新。两边目标均为 `0.20087860249742925`，26 个梯度叶、34,512 个数值的最大绝差 `4.03e-16`，均通过 `atol=1e-9, rtol=1e-8`，其中 24 个叶不是逐位相等。单核三次交错的反传 CPU 中位数为原版 2.047 秒、packed 1.891 秒（约下降 7.6%）；只是一条样本，不能代替完整训练计时。

## 计时与证据

Windows 本机 ORCJAX CPU float64、逻辑核 16、`PJRT_NPROC=1`、OMP/MKL/OpenBLAS 各 1 线程；编译缓存已有内容，系统负载不受控。六年整批 CPU / 墙钟 113.27 / 117.39 秒、峰值 1004.24 MiB；训练梯度整批 66.92 / 69.22 秒、峰值 922.86 MiB。前向图首次 lower / compile 原版为 1.17 / 5.28 核秒，packed 为 1.05 / 5.58；三年 JVP 图分别为 3.84 / 10.22 和 4.20 / 11.30。第二站及其参数组复用同形状编译图。训练梯度原版 lower / compile 为 5.55 / 18.36 核秒，packed 为 5.08 / 19.88；这些成本未计入表中已编译前向和反传。

原入口及新入口的对照脚本各自写入新目录。结果在 `E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/packed_model`：`run` 包含四组两边的完整日表、终态、门及导数矩阵，`training` 保存两边全部权重梯度。两份 `run.json` SHA-256 分别为 `c98966b63bf8bbc380d7018d56f4f1c53d837901e7c20ee1e9e8514ad08f9b3a`、`4fcf02fd770b3821b7058590940884e6ff1cecf9e52cfec03800fbefa387b1c8`；总计 32 个记录和数值文件、4,122,786 字节，另有逐文件 `SHA256SUMS.txt`，其 SHA-256 为 `bc161d6c0b9ddd55f7b4f410a23c9aeb5dbcad92313b3fcbd615ac1f03e627e6`，已逐文件核验。

六年前向实验时比较脚本 SHA-256 `eef9038973004a9771c79bee26a91c195102fe326abed0e0d64e8c1d289db364`；随后只为补测权重反传增加 `--training`，脚本 SHA-256 变为 `edcce72c810a4f1c02d6e8062d753251a90d5e5cf6f32d32c579bb96a5c62bf4`，两版脚本副本分别随各自结果保存。`packed_model.py` 在两批的 SHA-256 均为 `ed021ea25bcfd4fe5218c46f780a0a8f61fdbfa598a39fb61a0a37199e4fb091`。两个进程记录的 Git HEAD 分别为 `a5eb6752732707848899d859d2dc1138458d856a` 和 `861d3ccb80247fae83924296d8d897c971ea7063`，因为共享研究树中其他工作并行提交；物理树均为 `6219279e75803ed1d36847771e56e18689a55001`，每批相关源码起止摘要相同。训练权重 SHA-256 `fc1dc2baa5d5ffd8b03d8168b64b4fdc02d8423867ce766316dfd4332e337cf0`。Ruff 和 10 项轻量测试通过。

在研究树根目录复现，使用新输出目录：

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$panel="$root/outputs/research/monthly_coarse_graining/compact_20261219/panel"
$pilot="$root/outputs/research/monthly_coarse_graining/shared_20261219/pilot"
$out="$root/outputs/research/monthly_coarse_graining/shared_20261219/packed_model/repeat"
$cache=Join-Path (Get-Location) 'tmp/horizon_20261219/cache'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$env:PJRT_NPROC='1'
$m='research.monthly_coarse_graining.packed_compare'
$common=@('--root',$root,'--cache',$cache,'--panel',$panel,'--fit',"$pilot/roots_joint8",'--forecast',"$pilot/eval_roots_joint8",'--cpu','16','--prefix','8')
conda run --no-capture-output -n ORCJAX python -B -m $m @common --sites 021.0-111.0 313.0-079.0 --output "$out/run"
conda run --no-capture-output -n ORCJAX python -B -m $m @common --sites 021.0-111.0 --training --output "$out/training"
```
