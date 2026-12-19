# 48 年日混合模型的完整参数导数

本入口 `long_gradient.py` 用于量出一次完整 48 年四参数导数矩阵和标量反向梯度的单核成本，并检验模型自身 AD 与有限差分的一致性。使用已在空间训练组完成的冻结最终权重及既有 48 年物理基准。参数定义沿用 `daily_inverse.py` 的四个乘数坐标，ARJV 固定，1962 年末初态固定。三个物理可用训练站均已完成整条轨迹的自动微分和有限差分。第四站保留物理失败记录。

## 48 年连续推演的实测结果

下表仅针对 29 个训练站的 joint 末步 730，权重摘要 dfae9df2664c4912e5f566a77704ea83d73c9474bd312b5b6e91dcd7771ba300。按 021、313、189 顺序，每站单独启动一个 Windows ORCJAX 进程，逻辑核 16，CPU x64。前三项为独立完整预报、单独天气编码、缓存编码后的预报，来自两种不同分块。JVP 为全部四列，VJP 为一个标量对四个参数的完整反传。执行核秒不含编译和装载，进程核秒含全部准备、编译、16 次差分和核验。

| 站点 | 独立预报含天气 | 编码 | 缓存后前向 | JVP | VJP | 进程核秒 | 峰值 MiB | 正反向最大绝差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 021 | 8.80 | 5.03 | 6.28 | 41.83 | 28.06 | 246.38 | 964.34 | 5.33e−15 |
| 189 | 9.13 | 5.27 | 6.44 | 42.08 | 28.53 | 203.89 | 943.70 | 3.55e−15 |
| 313 | 9.42 | 5.28 | 6.56 | 42.69 | 27.41 | 203.23 | 942.78 | 3.89e−16 |

每日六量和完整终态与公开预报对齐，活体碳最大日残差 7.52e−12 g C m⁻² 以内。气象编码固定后，同站改变物理参数可以复用。单次测量受并发任务及缓存影响，未计全局训练和优化。这些数据说明 CPU 上 48 年求导的可行性。是否节省反演总时间还取决于每次拟合调用数和回代质量。

每轴 1248 个观测分量的中心差分未通过数如下，顺序为 VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME。门变化与误差均按原始程序记录。报告所有轴和两种步长。

| 站点 | 步长 1e−4 | 步长 1e−6 | 加权矩阵条件数 | 最弱方向 |
|---|---|---|---:|---|
| 021 | 1201 / 294 / 0 / 598 | 294 / 0 / 0 / 294 | 97.66 | 维持呼吸斜率 |
| 189 | 764 / 928 / 0 / 0 | 0 / 0 / 0 / 0 | 34.93 | 停留时间与分配的组合 |
| 313 | 1132 / 933 / 0 / 0 | 92 / 0 / 0 / 0 | 28.53 | 停留时间与分配的组合 |

三站均为名义观测权重下局部满秩 4。021 的最弱方向在呼吸斜率轴上的绝对投影为 0.99988，该乘数的局部线性标准差约 0.255。满秩不足以保证参数恢复。313 在较小步长下，VCMAX25 上调一侧第 16261 日的出步供水开关发生变化，翌日影响光合条件。021 的同档微扰则未改变第一轮探针记录的门。后续[逐日周转追踪](LONG_EVENTS.md)发现 1999 年 10 月 22 日第二叶龄组跨过 365 天的原周转阈值，说明需要并列报告局部导数与有限参数扰动。不同站的其余差异不能直接归为同一原因。

本机目录 shared_20261219/long_gradients 下的 run.json 摘要为

- joint-021　a52f440bf15bb893b97f10e8770bd8c5c5d5a3fe120b45857b8fb4f27dfc8259
- joint-189　e478aae15f5ab442a8fec6872c886f2f5cae092e10401c76ab93f598882b66b0
- joint-313　3d75a1f954c12c19017f594fcb36f4329e65473f5dfc42f8671eb38bd6743852

## 样本、模型和前向复核

固定分母沿用 [LONG_SHARED.md](LONG_SHARED.md) 的四站：021.0-111.0、189.0-093.0、083.0-113.0、313.0-079.0。前三个可用的 48 年基准为 021、189、313；083 原始 48 年和预定 20 年的物理准入失败保留为 `physical_failed`。`--sites` 仅可指定 021、189、313 的任意非重复子集，默认 021。未请求的物理可用站记为 `not_requested`。用 `long_shared.fixed_physics`、`fixed_training_candidate` 再核冻结物理树、完整训练组 32 计划/29 准入站、最终 checkpoint、协议、源代码和训练报告摘要。只读这些训练站的物理 base 和原训练评估 base，不读取验证、测试或其他干预的科学结果。

`long_shared.verify_and_load` 读取源气象、原物理初态和原始参数，并核查完整物理 base 与前六年训练证据。先由原公开 `shared_assess.Daily` 或 `rooted_assess.Rooted` 入口连续独立预报 48 年（16 个 1095 日块）。对齐旧训练评估的前六年、全部 17520 日及终止 source clock，再与本入口 8 个 2190 日块的独立前向比较。全部日输出字段在 `shared_gradient.compare_forward` 的 `atol=1e-9, rtol=1e-10` 下对齐，离散字段和零 GPP 日期逐项相等，终端完整 carry 另对齐。保留原 `daily_run.audit` 活体碳及 NPP 闭合门；未通过前向复核的站记录失败，不进入求导。

## 完整导数和资源度量

- 一次构造 Day-1 原状态，气象编码在六年块内分别计算并仅缓存固定天气与常权重的 `Atmosphere`。它独立于四参数变化。初始、天气编码编译、八块同步执行和组装时间分开记录，所有干预使用同一气象缓存。外层 `lax.scan(jax.checkpoint(advance))` 连续推进八块，内层保持原 `module.scan(..., remat=True)` 日更新。完整 live state、hidden memory、root support、温湿记忆、年度 inundation 和 clock 原样传递。没有截断 carry 的 AD，年度 firstcall 由源日历自然触发。
- 复用 `daily_inverse.observe` 在各完整六年块聚合 12 个每年 GPP 月日均值、12 个自养呼吸月日均值及 AGB/BGB 年末值，拼为 48 × 26 = 1248 维。与整段聚合相同。`daily_inverse.normalize` 按完整 48 年物理 base 产生 nominal sigma；这些尺度未估计真实观测噪声。乘数 q 初始均 1，实际参数为 `q * case.params`。
- JVP 为四个单位向量的连续 48 年全轨迹导数，在一次编译同步调用中用 `lax.map` 串行四方向控制峰值，输出 `1248 × 4` 矩阵。逐方向 primal 均与独立基准对齐。固定非零 cotangent 为 `linspace(0.5, 1.5, 1248)/(1248*sigma)`。VJP 对同一完整前向的加权标量求 `value_and_grad`，检验标量与观测收缩，以及 `J.T @ cotangent` 的四维向量与反向梯度（`rtol=1e-8, atol=1e-9`）。两段导数均含全部跨年、跨六年块影响。另输出每原始物理单位的导数，即按基准参数除对应乘数导数。
- 每轴在 q=1 的 ±1e-4、±1e-6 做普通独立中心差分，共 16 条完整 48 年轨迹。使用原 `shared_gradient.events` 比较预测发射供水门、实际滞后供水门、C3 活动条件、根支持、分配限制、零 GPP 日，另加维护呼吸截断、负半小时数及根系版逐层 wet gate。记录每侧事件变化数、变化日数、首日（从 1963-01-01 起 day1）。两个扰动都无已观测门变化才标记 `fixed_observed_gates`，否则标记跨门或失败。对所有差分、仅固定已观测门差分分别报告 `shared_gradient.fd_agreement` 原容差下的未通过项、最大尺度误差和每项至少一步通过；跨门差分同时报告首变更年的前完整年份误差。未记录的内部阈值并不能由上述事件排除，故该分类是所观测条件的判据。跨门有限差分本身不等价于 AD 错误。
- `run.json` 分阶段记录 lowering、compile、XLA temp bytes、每次同步单核核秒/墙钟、峰值 RSS Windows peak_wset；独立前向、编码、完整 JVP、完整 VJP、16 个 FD 臂等分开计时。每个阶段编译与执行后检查 2.5 GiB 峰值门控，预计临时分配超过门控时不执行该编译图。正式运行数值和成本需实际单核实测，不从合成测试推算。失败记录阶段、异常和原分母，不选择替代站。运行入口无等待资源循环。

数组归档为各站的 `base.npz`、`jvp.npz`、`branch-base.npz`、逐扰动 `fd-*.npz` 和最终 `derivatives.npz`，摘要见 `run.json`。后者包含乘数/物理梯度、普通差分及 `finite_valid` 布尔 mask，失败项用 0 存储并通过 mask 标记无效。`complete.json` 绑定报告实际字节。`status=ok` 表示完整计算完成且 JVP/VJP 内积通过，差分精度与已观测门变化单列判定。48 年求导结果用于该混合模型自身的可微性检查，不提供同一轨迹 Teacher 48 年 AD 的精度凭证。

## 复现命令

研究 checkout `research/efficient-differentiable-hybrid`，起点 `929770b739b9b2acb622f36b8c7a3c0cfd25a193`，Teacher 树 `6219279e75803ed1d36847771e56e18689a55001`。ORCJAX Python 已确认 `C:/Users/admin/.conda/envs/ORCJAX/python.exe`，导入 `jax_orchidee` 指向该研究 checkout。固定 CPU16、单线程和 x64。以下指向已有完整 joint 权重及其冻结 train 评估，输出须是新目录，缓存须在输出子目录之外。

```powershell
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$x="$base/shared_20261219"
foreach ($s in '021.0-111.0','313.0-079.0','189.0-093.0') {
    conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_gradient --root 'E:/ORCHIDEE-MAN-JAX' --panel "$base/compact_20261219/panel" --physical "$x/long_panel" --fit "$x/cohort/joint" --training "$x/train/joint" --output "$x/repeat/long_gradients/joint-$($s.Substring(0,3))" --cache tmp/horizon_20261219/cache --sites $s --cpu 16
}
```

轻量单测用两段各 365 日的合成递推，检查第二段的 JVP 含第一段贡献、VJP 与 JVP 收缩一致，并核对已观测门、跨门前年份及块边界上一日输水的传递。无实际模型或教师阵列参与这些单测。

## 冻结入选版本的独立核验

保持上述三站、CPU16、初态、四参数坐标、观测和步长，只将训练权重与评估目录中的 joint 换为 [roots_joint](SPATIAL_FREEZE.md)。运行时 HEAD 58020d616f18399536d5c5474ce5480390e07c76，研究模块版本见各 run.json 的 source。三站均完成 48 年连续前向和所有差分，独立前向和终态复核通过。活体碳最大日残差不超过 4.54e−12 g C m⁻²。

| 站点 | 独立预报含天气 | 编码 | 缓存后前向 | JVP | VJP | 进程核秒 | 峰值 MiB | 正反向最大绝差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 021 | 9.14 | 4.34 | 6.73 | 42.28 | 27.59 | 243.20 | 981.54 | 3.55e−15 |
| 189 | 8.20 | 3.94 | 5.75 | 38.48 | 24.98 | 189.78 | 960.95 | 3.55e−15 |
| 313 | 8.66 | 4.03 | 5.88 | 40.88 | 28.77 | 197.53 | 966.44 | 1.24e−14 |

| 站点 | 步长 1e−4 未过 | 步长 1e−6 未过 | 加权矩阵条件数 | 最弱方向 |
|---|---|---|---:|---|
| 021 | 1166 / 0 / 28 / 434 | 48 / 0 / 0 / 0 | 96.25 | 维持呼吸斜率 |
| 189 | 840 / 920 / 0 / 0 | 0 / 0 / 0 / 0 | 37.21 | 停留时间为主 |
| 313 | 1242 / 1082 / 0 / 0 | 0 / 0 / 0 / 0 | 29.47 | 停留时间和分配 |

021 的两侧 VCMAX25 小步扰动分别在第 4588 和 10032 日改变了一次层湿度判断。该条件变化与 joint 版本在叶片周转阈值附近的发现须分开解释。目前能支持的是混合模型在当前分段内正反向一致，并且小扰动普遍比大扰动更接近局部导数。真实物理干预和优化后回代仍需单独验证。三个 run.json 的 SHA-256 为

- roots_joint-021　abcedb306cc2c358ff20458db073862d77c8b8237a6eefdda7b7c7081e1b89d6
- roots_joint-189　77407473eb6df6804832f23f49f1e0533da98cfe341cd494dd48cd70700d9dde
- roots_joint-313　c6427e5898dbd9a8db79f0a2c6db61895770734877fbeaf56d740954ad00feb1
