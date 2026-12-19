# 多站独立参数响应的单核吞吐

## 输入与同一套权重

四个数值站来自冻结训练组原顺序的首四个六年准入站 `021.0-111.0`、`189.0-093.0`、`083.0-113.0`、`025.0-109.0`。这里只使用原 1962 年末独立状态和 1963–1968 年气象，083 的 48 年物理失败不影响该六年实验。冻结 `roots_joint` 的第 730 步作为全部四站唯一权重，`daily_bundle.pack` 生成各自独立的数值包，仅含原数值 `case/initial.npz`、天气、最低限度配置、同一权重和冻结授权元数据。未打开训练标签、验证、测试、确认站或任何重训练。原冻结授权 SHA-256 `90adee60e6b46fb60fb88f2846846153dadb57942f985449a7404695990b45be`。

| 训练站 | VCMAX25 | 呼吸斜率 C | ALLOC_MIN | residence（年） | 变动乘数 VCMAX |
| --- | ---: | ---: | ---: | ---: | ---: |
| 021.0-111.0 | 66.1801803 | 0.0012653 | 0.350546 | 14.188788 | 1.01 |
| 189.0-093.0 | 69.8766075 | 0.2 | 0.3756445 | 88.9673068 | 0.99 |
| 083.0-113.0 | 62.8681259 | 0.0024557 | 0.3974366 | 31.7304891 | 1.02 |
| 025.0-109.0 | 40.4395995 | 0.0091976 | 0.375 | 9.0033957 | 0.98 |

## 计算入口与独立性

`hybrid_batch.py` 接收多个独立 `--bundle` 数值包及共同完整年 `--years`，每个 `--scale` 对应一个站的四维乘数。包的源、权重、天气、初态和日历通过原 `daily_bundle.validate` 及 `compact_package.load`。要求所有包的候选和最小 weight receipt 完全一致，再用一次权重加载和共享年度气象编码可执行图跨站/跨年复用。各站独立的 `site`, `initial`, `params`, `encoded` 为动态输入，指定公共前缀时保留各站原始时钟。若省略 `--years`，取输入包共有的最长完整同年历前缀。相同形状和数据类型的逐站调用共享一个编译；异形站可按签名各自复用顺序图，`vmap` 要求可堆叠的同形站。

两种运行均调用原 `hybrid_observe.functions` 的四向 JVP 及 `trajectory`，完整跨年递推使用原始状态，保留原暖土 USDA2 数值包准入、`rooted_model.scan` 的根支持检查以及原 C3/STOMATE 诊断。顺序路径循环调用同一个编译所得的函数。批路径使用 `jax.vmap(matrix, in_axes=(0,0,0,0,0,None,None))`，外层只映射独立站点，固定网络 p 与 norm 共享；内部仍是原四向参数 JVP，未将站点状态混合。前向和导数均由 `compile_checked`/`execute` 实行原 checkify 和同步。若批图不支持原检查，保存失败信息，顺序入口依旧可执行。单测覆盖合成跨年完整导数、跨站隔离、JIT复用以及顺序单站失败与批检查失败保留。

每站六年 72 月输出 `GPP, NPP, AGB, BGB, resp_maint, resp_growth, Ra`，其中月均日通量单位 g C m⁻² d⁻¹，库存取各月最后一日 Mg dry matter ha⁻¹；Ra 为维持与生长呼吸之和。每站输出形状 `(6,12,7)`，Jacobian `(6,12,7,4)`，原物理单位导数为乘数导数除实际本站基准参数。四站共 2016 个月变量量、8064 项每参数 Jacobian 元素。实际参数依次为 VCMAX25（µmol CO₂ m⁻² s⁻¹）、MAINT_RESP_SLOPE_C（K⁻¹）、ALLOC_MIN（fraction）、RESIDENCE_TIME（yr）。

首先计算各站自己的基准 `q0=(1,1,1,1)`，然后逐站改变表中 VCMAX，其他参数和 ARJV 固定。只有 021 改动、其余三站各自 q0 的隔离试验比较首站与其变动臂、其余站与其各自基准结果。对完整观测、四向乘数 Jacobian 及原物理单位 Jacobian 使用既有模型前向的一致性容差 `atol=1e-9, rtol=1e-10`，同时报告逐元素完全相等判据和最大绝对差。每种执行路径及每个 q0/变动态先执行一次，再计三个热执行同步样本；记录编译 lowering/compile/XLA temp bytes、气象预编码等准备、热调用时间、完整站组 CPU/wall、单站中位核秒及峰值内存。未读取任何训练目标用于挑选或调整个别站。

## 实测结果

两种可执行路径在原四站及三组输入（q0、各站不同 q、单站扰动）均 4/4 通过原门控。重复热样本的每组 12 个站点实例（3 次 × 4 站）的输出、乘数 Jacobian、物理 Jacobian 均与本路径首次结果完全逐元素一致。不同路径的比较如下。

| 输入组 | 两路一致站/总数 | 月 7 量最大绝对差 | 乘数 Jacobian 最大绝对差 | 物理 Jacobian 最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| 原参数 q0 | 4/4 | 2.487e-14 | 2.487e-14 | 2.274e-13 |
| 各站不同乘数 | 4/4 | 3.197e-14 | 2.842e-14 | 2.558e-13 |
| 仅 021 改动 | 4/4 | 3.197e-14 | 2.842e-14 | 2.558e-13 |

两路的差异在 float64 舍入量级，全部通过预定容差。只改变 021 的 VCMAX 乘数后，在任一运行路径中，021 的月序列确有变化，且与其各站不同 q 实验的本站结果逐元素相等；另外三个站的全部数值和两种单位 Jacobian 与各自 q0 逐元素完全相等。由此验证在同批四站中没有从一站调用或参数变动传递到另一站的状态。

四个 2190 日包由 `daily_bundle` 成功生成，打包合计 10.89 核秒、单进程峰 304.55 MiB。完整包校验、加载、年度编码及准备为 3.94 核秒、29.37 墙钟秒。年度共享编码只构建一次（lower 0.031 + compile 0.359 核秒，XLA temp 20,183,040 bytes），24 个独立年块共用此可执行图。

| 编译/首次执行 | 循环逐站 | 跨站 vmap |
| --- | ---: | ---: |
| JVP lowering（核秒） | 2.297 | 3.141 |
| JVP compile（核秒） | 6.828 | 8.281 |
| 可执行图 XLA temp bytes | 4,757,200 | 133,739,112 |
| q0 首次同步核秒（不含编译） | 3.359 | 3.109 |
| q0 首次完整核秒（含编译等） | 12.547 | 15.594 |
| q0 首次完整墙钟秒 | 17.044 | 18.814 |
| 该路径结束时的进程累计峰 MiB | 672.55 | 985.87 |

两种方式随后均无新的 JIT 构建；热执行中位及三样本如下。每个核秒值涵盖四站各 6 年完整 504 月观测值及每值四向导数，单站为四站平均。

| q 组和执行方式 | 三次热核秒 | 热中位核秒 / 四站 | 中位核秒 / 站 | 执行墙钟中位秒 / 四站 |
| --- | --- | ---: | ---: | ---: |
| q0 循环 | 3.438, 3.453, 3.609 | 3.453 | 0.863 | 3.565 |
| q0 vmap | 2.984, 3.031, 2.922 | 2.984 | 0.746 | 3.045 |
| 不同 q 循环 | 3.969, 3.906, 3.734 | 3.906 | 0.977 | 3.994 |
| 不同 q vmap | 3.141, 3.438, 3.281 | 3.281 | 0.820 | 3.473 |

实测 4 站组 vmap 在本单逻辑核的 q0、不同 q 热核秒比（loop/vmap）为 1.157、1.190。该路径的首次编译稍长，XLA 临时分配估计约 28 倍，完整进程峰内存增加。额外包含每次资源检查和 Python 调度的组墙钟也分别记录在日志，loop 的每站检查与 vmap 整组一次检查的额外开销不同；上述吞吐比仅基于原同步数值计算核秒。更大的站组及不同硬件需独立量出峰内存与吞吐，四站单核结果不足以外推全球规模速度或 GPU 性能。任何其他源准入条件不因批量化而松动。

整个评估进程 87.89 核秒、165.78 墙钟秒，打包 + 评估共 98.78 核秒，最高进程峰 985.87 MiB。启动 FreeVirtualMemory 为 20,003,840 KiB，实际执行中原 10 GiB 门控均通过。两项轻量单测通过（CPU12，3.26 秒，峰 247.01 MiB），Ruff check/format 通过。没有模型失败。完整结果路径 `outputs/research/monthly_coarse_graining/shared_20261219/independent/batch4/compare`，`run.json` SHA-256 `479a8c4e6851e56ac8aba738260ff83bc92fe3f9c0ee7a527b13ba5f7284aeb9`，与 `complete.json` 一致，`hybrid_batch.py` SHA-256 `a20384989c81dcaa9938c24e4b158f031a801c86682f87bf825022fbdff8f1a5`。四包共享原 730 步权重 SHA-256 `bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065`。

## 复现

研究树 `research/efficient-differentiable-hybrid`，起点 `687e70cff84e45b43107a97c1ae5d676f4d0afd3`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。ORCJAX Python 导入指向该 checkout。CPU12 单逻辑核、float64，BLAS/MKL/OMP/PJRT 均 1，每次运行前 `FreeVirtualMemory` 超过 10 GiB，峰限制 2.2 GiB，合计含数据打包预算 500 核秒。只使用已存在的研究树 `tmp/horizon_20261219/cache`，未删除共享缓存。以下路径若已存在须指定新输出，包的冻结元数据不变。

```powershell
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$x="$base/shared_20261219"
$out="$x/independent/batch4"
$cache=(Resolve-Path 'tmp/horizon_20261219/cache').Path
foreach ($site in @('021.0-111.0','189.0-093.0','083.0-113.0','025.0-109.0')) {
    conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.daily_bundle pack --root 'E:/ORCHIDEE-MAN-JAX' --cache $cache --cpu 12 --freeze "$x/decision/frozen.json" --case "$base/compact_20261219/panel/cases/$site" --fit "$x/cohort/roots_joint" --backend rooted --output "$out/bundles/$site"
}
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.hybrid_batch --root 'E:/ORCHIDEE-MAN-JAX' --cache $cache --cpu 12 --output "$out/compare" --years 6 --repeats 3 --prior-cpu-s 10.890625 --bundle "$out/bundles/021.0-111.0" --bundle "$out/bundles/189.0-093.0" --bundle "$out/bundles/083.0-113.0" --bundle "$out/bundles/025.0-109.0" --scale 1.01 1 1 1 --scale .99 1 1 1 --scale 1.02 1 1 1 --scale .98 1 1 1
```

仅用已有独立包时，无需 `--fit`、`--panel` 或冻结清单路径。可用 `--mode loop` 单独运行逐站复用，在同一共享权重及相同参数布局下适用于批编译不兼容的数值包。默认 `compare` 两种都测，`--mode vmap` 单测跨站图。未给出 `--scale` 时沿用每个站自己的 baseline q0。`run.json` 保留每次失败、编译与执行计时、源及包摘要；`*.npz` 保存所有站点、月份、参数、乘数/物理单位梯度和 `valid` mask，失败站用显式无效 mask 表示，不能将占位数值当作预报。`complete.json` 绑定运行报告字节。
