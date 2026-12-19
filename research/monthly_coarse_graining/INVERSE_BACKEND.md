# Rooted 与 Flux 日模型接入共享反演

2026-12-19 · [共享反演](shared_inverse.py) · [冻结协议](SHARED_PROTOCOL.md) · [适配程序](inverse_backend.py)

**结果**　Rooted、Flux 的独立三年预测分别与自身反演入口逐项对照。三个参数向量的 78 项投影最大绝差分别不超过 1.42e−14、1.07e−14，全部六份 78×4 导数矩阵有限。试验读取一个训练站的数值初态、原参数和气象及两组已完成权重，未执行正式反演。

## 接口和来源

`inverse_backend.Rooted` 与 `inverse_backend.Flux` 实现共享反演要求的 `name`、`sources`、`provenance(folder, step)`、构造和 `prepare(case, days)`。它们对应公开预测入口 `rooted_assess.Rooted` 和 `flux_assess.Flux`，使用各自相同的权重及归一化载入器，候选 fingerprint 的名称和源码摘要保持一致。

每个后端通过自身 `model.begin` 初始化一次日状态，通过 `model.encode` 编码整段天气。参数建议使用四个原始参数乘数。每次建议调用同一个后端的 `scan`，将实际参数 `q * params` 和独立完整状态传入，日轨迹的六项输出经 `daily_inverse.observe` 组成 78 项三年投影。四个方向的 JVP 复用 `daily_inverse.matrix` 和 `shared_inverse.Executables`，checked 执行、shape/dtype 编译缓存规范与原日模型一致，参数、权重、气象和站点均作为运行时数值输入。缓存只保存 executable，`prepare` 返回的调用持有该次站点输入。Flux 仍使用其自身 signed 日通量记忆及完整状态交接。

正式入口 `inverse_backend.run(args, backend)` 调用原 `shared_inverse.run(args, backend)`。正式反演仍由原协议决定分区、训练来源、冻结选择、试验臂、误差尺度、参数边界、求解次数、独立物理回代和续跑条件。适配器代码身份单独绑定，不进入原评估 fingerprint。运行前写一个不可变的同级 `<output>.inverse_backend.json`，记录输出地址、后端、预测源码摘要、协议摘要和适配源码摘要。续跑先核对此收据并调用原续跑门。完成后写一个由 `run.json` 摘要命名的关联收据，同一次运行结束的 `complete.json` 也必须绑定该原始运行。此方式保留中断前收据，不改共享反演源码或进程全局配置。

正式调用方法留给已通过选模及冻结门的研究计划。这次没有执行任何正式反演。

```powershell
conda run -n ORCJAX python -B -c "from research.monthly_coarse_graining import shared_inverse as s, inverse_backend as b; b.run(s.options(), b.Rooted)" <原shared_inverse参数>
```

Flux 使用 `b.Flux`。所有选项及分区门来自 `shared_inverse.options()` 和 `run`。

## 训练输入上的接口核验

本次只从训练点 `021.0-111.0` 的原数值包读取初态、原参数和前三年气象。训练收据的 group、已完成 checkpoint、selection 摘要、训练 prefix 次序、站点 admission 和气象 hash 均核对。只读取训练 metadata 和相应数值 case，未读取任何目标标签数组、混合留出组、验证或测试科学数据。用 `shared_assess.provenance` 核对权重来源，分别用实际公开预测和反演入口计算同一投影。

固定三个乘数向量 `(1,1,1,1)`、`(1+1e-5,1,1,1)`、`(1−1e-5,1,1,1)`。检查每次投影 shape 为 78，导数矩阵 shape 为 78×4，全部有限，和公开预测对应投影的最大绝差小于 1e−8。另算单轴中心差分，记录与基准 JVP 差异。这个小扰动可能跨越离散活动分支，因此保留差值作为局部诊断。

### Rooted

训练收据 `pilot/roots_joint8/run.json` SHA-256 为 `cd5ba11c0e937bdc4c506d8a297564beee0064d4bb03feb91c3e9983685fab32`，使用已完成第 210 步权重 `fc1dc2baa5d5ffd8b03d8168b64b4fdc02d8423867ce766316dfd4332e337cf0`。环境为本地 Windows、ORCJAX、JAX CPU float64、固定 CPU6 单核、PJRT_NPROC=1、BLAS/OMP/MKL=1。

| 乘数 | 投影与公开预测最大绝差 | 同步四方向 JVP 核秒 | 公开预测热执行核秒 |
|---|---:|---:|---:|
| 基准 | 8.88e−15 | 0.438 | 0.234 |
| VCMAX +1e−5 | 1.42e−14 | 0.438 | 0.219 |
| VCMAX −1e−5 | 1.42e−14 | 0.438 | 0.250 |

三次均生成 78×4 有限导数，使用同一个编译反演图。单轴中心差分与 JVP 最大绝差 7.79e−6，RMSE 1.57e−6。天气 lowering/编译/执行核秒分别为 0.047/0.406/0.078，反演 lowering/编译核秒为 2.406/0.266，整次核验 9.25 核秒、9.92 墙秒、峰值 585.5 MiB。这是此前已经编译过的重测。较早启动的 Rooted 原测试为 19.16 核秒、20.14 墙秒、峰值 606.4 MiB，整次结果的数值归档与重测字节摘要一致。公开预测热执行成本与完整输入及导数的同步执行统计分别报告。

输出 `outputs/research/monthly_coarse_graining/shared_20261219/inverse_backend/rooted_smoke_v2`：

| 文件 | SHA-256 |
|---|---|
| `run.json` | `0f06d2d9aa9e768f519988f807514f54b3a1c3472025df3b3169f5c7e38e9d50` |
| `projection.npz` | `ffff25637e14a9e27e4683c64340fec3d1111543c599c5164a0d91f0fc501eb7` |

首次核验路径 `rooted_smoke`，首次 `run.json` 摘要 `d3e7106bea51a48edb83f9a09b0790286b02fb14d8bc957485344b6f0ba6e893`，当时的适配源码 SHA-256 `1264ac18cf66c049e6f79d6cea5d4d6871ba9a761d222fe1f523a4d74cf6b0ab`。两后端完成最终重测时的共同适配执行源码 SHA-256 为 `ef1e094064665a47ed79a1ff79df08125398bea4640daaecd9d072b596cc7681`，物理树 `6219279e75803ed1d36847771e56e18689a55001`，物理 Python 包摘要 `b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`。

### Flux

训练收据 `pilot/flux_w1/run.json` SHA-256 为 `f4aebd8b65e3a55206dc21478dde1505c90f529665b5c7802dd9992ab86709c8`，使用已完成第 210 步权重 `ec971042f929fd5aa63266f5672062ea848bb10a9a22ae30a0862e34f40cfb79`，同一训练站、三年天气、CPU6 和误差门限。

| 乘数 | 投影与公开预测最大绝差 | 同步四方向 JVP 核秒 | 公开预测热执行核秒 |
|---|---:|---:|---:|
| 基准 | 7.11e−15 | 1.313 | 0.375 |
| VCMAX +1e−5 | 8.88e−15 | 1.422 | 0.328 |
| VCMAX −1e−5 | 1.07e−14 | 1.344 | 0.328 |

三次均生成有限导数，单轴中心差分与基准 JVP 最大绝差 1.75e−6，RMSE 2.61e−7。天气 lowering/编译/执行核秒为 0.016/0.453/0.078，反演 lowering/编译核秒为 6.359/11.297，整次 32.84 核秒、34.39 墙秒、峰值 782.2 MiB。两后端的编译缓存冷热不同，也在不同时刻测量，整次成本不可直接比较为模型加速倍数。

输出 `outputs/research/monthly_coarse_graining/shared_20261219/inverse_backend/flux_smoke_v2`：

| 文件 | SHA-256 |
|---|---|
| `run.json` | `a0feae88b112bfd5b683a253e9c82f55778fbefa83a6c126d088be766a0cd804` |
| `projection.npz` | `50d24646be29e5221915da9d18033a7228d5f6774ab0342e6605024320d1c3d0` |

早先 Flux 首试时公开 `flux_run.load_weights` 已更新为带 `p`、`norm`、`receipt` 和 `contract` 的具名记录，适配器仍按三元组解包，载入权重后退出。对应原日志与不完整报告保留在 `flux_smoke.log`、`flux_smoke/run.json`，没有预测输出。适配器随后与公开入口一致地读取具名属性，新增隔离测试，并同时对 Rooted 和 Flux 以同一最终源码重测。

## 轻量测试

`tests/test_monthly_inverse_backend.py` 四项通过。合成线性日模型验证了公共 26 项年度投影的四方向导数、相同抽象形状复用编译且不同站点值保持动态输入、连续调用保持每个站点的原输入。两个后端均保持公开预测的名称及源码集合，并校验 Flux 的具名权重回读。模拟反演入口验证了不可变适配器收据在启动前存在、共享全局源码集合保持原样，续跑检测到收据篡改时拒绝启动。Ruff 检查及格式通过。

复算 Rooted 训练输入 smoke，指定新输出目录，并使用项目共享 cache。

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$x="$root/outputs/research/monthly_coarse_graining/shared_20261219"
$env:PJRT_NPROC='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.inverse_backend --backend rooted --root $root --cache "$PWD/tmp/horizon_20261219/cache" --panel "$root/outputs/research/monthly_coarse_graining/compact_20261219/panel" --fit "$x/pilot/roots_joint8" --site 021.0-111.0 --step 210 --cpu 6 --output "$x/inverse_backend/rooted_repeat"
```

这些小样本核验验证的是反演入口及三年公开预测的数值一致性。参数的物理可辨识性、合成或真实观测的拟合能力、其他站点的分支可靠性仍需各自的科学检验。
