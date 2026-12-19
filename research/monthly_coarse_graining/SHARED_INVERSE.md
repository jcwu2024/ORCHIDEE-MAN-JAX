# 多站合成反演与独立物理回代

2026-12-19 · [跨站协议](SHARED_PROTOCOL.md) · [原双站反演](DAILY_INVERSE.md) · [程序](shared_inverse.py)

该工具为同一候选模型逐站评估两个未训练混合参数组合，各自包括无噪声和一份固定高斯噪声。用前三年日量聚合的 78 项目标求四个参数乘数，保持原 `daily_inverse` 的尺度、上下界、固定初态、40 次求值上限和硬分支检查；估计值原样交给未加速的紧凑物理列从同一初态连续回代六年。前三年目标损失比较干净真值，第四至六年单列；带噪目标损失另记。GPP、NPP、AGB、BGB 及呼吸、参数偏差、到界标志、求值轨迹和回代逐日数据均保留。每个目标单独记录成功或失败，不以失败项静默缩小分母。

`--development --site 109 359` 只使用 `compact_20261219/cases` 和 `daily/long` 的两个旧开发站，不打开空间面板；可用 `--arms` 和 `--noise` 缩小控制实验。正式空间评估必须指定 `--group validation` 或 `--group test` 与 `--panel`，固定运行全部两臂和两种噪声，按整个分组顺序记录物理不可用站及所有合格站。训练来源通过 `shared_assess.provenance` 检验；在读取所选分组的科学数据前调用同一 `shared_assess.guard`，测试组必须提供 `--freeze` 且候选指纹获得授权。任何候选不因空间成绩被工具自动挑选。到本次交付为止，尚未运行验证或测试组，也不能声称有空间泛化结果。

默认后端使用 `daily_fit.load_fit` 和 `daily_reduced.begin/encode/scan`。可向 `run(args, backend=...)` 插入同接口模型：类提供 `name`、`sources`、开发模式 `provenance(folder, step)`、构造函数 `(folder, ck)` 和 `prepare(case, days)`；后者返回预测及四方向导数的同步计时函数及准备成本。正式模式的来源和冻结校验仍由 `shared_assess` 完成。可执行图按输入树、形状、数据类型复用；当前站的气象、参数和状态始终作为动态输入，不把上一站的数据留在缓存中。

程序逐目标原子保存 `run.json` 和数值回代，完整遍历后写带报告摘要的 `complete.json`。`--resume` 检查分组、候选、源码、参数及每个已成功结果摘要，跳过已完成目标；需重新尝试失败目标时加 `--retry-failures`。中断后如已写回代但尚未写报告，仅当新回代数组与旧文件逐值一致时采用旧文件；不覆盖冲突文件。分母保留计划站数、物理可用站、计划/已尝试/成功实验数及全部成功站数。求解器达到评价上限时其原始状态仍保留，不能仅凭输出条目存在视为优化收敛。

启动前检查系统可用提交内存大于 9 GiB，并监测进程工作集；接近 2.5 GiB 上限时保存 `memory-limit.json` 并停止。ORCJAX、CPU float64、单核以及 `PJRT_NPROC=1`、OMP/MKL/OpenBLAS=1 为运行门。编译、气象编码、首个模型及物理调用、每次求解和每次物理回代单独计时；跨站复用时标记实际复用。不同 CPU 核和系统负载下的时间不能视为严格配对比较。

## 开发站结果：六年联合训练第 400 步

**结果。** 两站共 8 项均完成反演和物理回代，求解器停止状态均为正。359 站两项无噪试验的物理目标损失从 108.02 / 139.80 降到 0.073 / 0.200；109 站 `mixed_hi` 两项从 531.858 降到约 531.758，回代改善很小，后续 GPP 仍偏低约 10.87%。359 `mixed_lo` 加噪的停留时间估计为 1.29999991，接近 1.30 上界，优化器没有把它标为活动边界。这些是同源合成目标、固定初态和单份噪声的开发站试验，既不能证明可辨识性，也不能代替真实观测或空间留出检验。

表内参数误差按 VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME 顺序，为相对于各自真值的有符号百分比。物理损失使用无噪真值的前三年，后续 GPP 是第 4–6 年累计，AGB 是第 6 年末，相对各自同参数物理真值。`A` 为 `mixed_lo`，`B` 为 `mixed_hi`。

| 站点 | 组合 | 噪声 | 模型求值 | 参数误差 % | 物理损失：基准 → 回代 | 后续 GPP % | AGB % |
|---|---|---|---:|---|---:|---:|---:|
| 109 | A | 无 | 30 | +11.44 / −4.62 / +6.37 / −8.05 | 1316.377 → 845.557 | +7.01 | +0.25 |
| 109 | A | 有 | 29 | +11.88 / +18.60 / +6.32 / −6.54 | 1316.377 → 839.603 | +6.92 | +0.05 |
| 109 | B | 无 | 25 | −4.83 / +11.10 / −5.66 / +8.70 | 531.858 → 531.758 | −10.87 | −4.98 |
| 109 | B | 有 | 29 | −4.83 / +11.10 / −5.66 / +8.69 | 531.858 → 531.758 | −10.87 | −4.98 |
| 359 | A | 无 | 30 | −0.23 / −0.98 / +0.96 / +0.08 | 108.024 → 0.073 | −0.09 | +0.26 |
| 359 | A | 有 | 24 | −1.13 / −5.23 / +21.00 / +20.37 | 108.024 → 7.504 | +2.17 | +11.43 |
| 359 | B | 无 | 7 | −0.45 / −1.01 / −0.11 / +0.34 | 139.803 → 0.200 | −0.44 | −0.36 |
| 359 | B | 有 | 29 | −0.83 / −4.50 / −3.68 / −10.74 | 139.803 → 1.861 | −1.41 | −4.40 |

本次两站整批 CPU / 墙钟为 506.06 / 543.67 秒，进程峰值 918.05 MiB。109 / 359 各自四次优化循环合计约 128.06 / 97.56 核秒，四次物理回代约 103.34 / 95.52 核秒；两站基准物理回放、编译、加载和其余检查包含在整批而不在这些小计。109 的气象编码、反演图、物理图首次编译，359 的同形状三个可执行图实际均复用；各站的气象编码和基准回放仍分别执行。JAX 缓存已存在，成本只描述此时本机，不推导跨机器加速比。

## 控制与证据

先用原三年联合权重第 200 步、359 站和四目标复算 [原记录](DAILY_INVERSE.md)：四组估计参数、观测与误差尺度、求解状态与次数、物理分段指标及完整逐日物理回代数组均逐值相同。原报告 SHA-256 为 `fa4d1af7f9cb019661f3dfc678d832dc7d57c1c4ea88930bf91a5db6bb1a8762`，控制报告及逐目标对照保存在 `shared_20261219/inverse_dev/control359` 和 `control_check.json`。随后补充自定义开发权重来源接口，并在 `control359-final` 对一组无噪目标再次复核相同结果；增加续跑时根目录及已成功站输入的身份检查后，在 `control359-current` 用交付版本再复算同一目标，结果仍逐值相同。

开始编辑时工作树 HEAD 为 `2b4509656c839041ee4734523098c196f2709774`；共享工作树中其他工作并行提交，六年权重评估进程启动记录为 `2582ccd947fdb1980caef575fbf3c1fd3477447a`，最后一次控制启动时为 `d6d20f9d2102bdd7aee4743610d250577cd8c520`。各次物理树均为 `6219279e75803ed1d36847771e56e18689a55001`，执行前后相关源摘要校验通过。六年权重 SHA-256 `1b4cf6946ceec5f24ac57d40b4173554e19ac1c302a46e9bdbcaab43dc7f4cb5`，本次开发评估的程序 SHA-256 `44ed392dcfbf8d6a53d47a7c8e9d8741ff42e91ceb68c37d171fbe50dae049ae`；所有运行命令和每项源摘要、初态、气象、参数、求解与回代记录在各自 `run.json`。

`shared_20261219/inverse_dev/SHA256SUMS.txt` 是本次未校正反演和对照的独立清单，覆盖 34 个记录和数值文件共 3,562,754 字节，未计入后续的[物理校正诊断](RELATIVE_INVERSE.md)。清单 SHA-256 为 `bdd14c66b61d43574c6eb8840d2afed8dfbe934a9d8cc0bd7f075a821e735d86`，已逐一回读核验。新模型的两站八项位于 `joint6-400`，其完整报告 SHA-256 为 `0eff63e9ac6e461433e62d21d3c81d4a42b243602ccbaffb96ff62bb10b6eaf6`。

本次模拟进程固定逻辑核 18。一次约 4.5 秒的只读 NumPy 控制文件核验没有显式绑定逻辑核，短暂与模拟重叠；它不执行 BLAS 求解，也不改变科学输入或结果，时间可能受到该额外系统负载影响。轻量测试 7 项及 Ruff 检查通过。现有六年权重训练、物理标签生成及此前完整交付驱动审计的费用和覆盖范围仍按原报告单列。

从研究树根目录复现时，每次使用新的输出目录。下例不打开面板，分别为单目标控制和完整开发站试验；要重复原四目标控制，删除 `--arms mixed_lo --noise 0`。

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$compact="$root/outputs/research/monthly_coarse_graining/compact_20261219"
$cache=Join-Path (Get-Location) 'tmp/horizon_20261219/cache'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$env:PJRT_NPROC='1'
$m='research.monthly_coarse_graining.shared_inverse'
conda run -n ORCJAX python -B -m $m --root $root --cache $cache --cpu 18 --development --site 359 --fit "$compact/daily/joint/Y3-s17" --step 200 --arms mixed_lo --noise 0 --output "$root/outputs/research/monthly_coarse_graining/shared_20261219/inverse_dev/repeat-control"
conda run -n ORCJAX python -B -m $m --root $root --cache $cache --cpu 18 --development --site 109 359 --fit "$compact/daily/joint/Y3-s17-to6" --step 400 --output "$root/outputs/research/monthly_coarse_graining/shared_20261219/inverse_dev/repeat-six"
```
