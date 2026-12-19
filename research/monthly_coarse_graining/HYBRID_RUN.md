# 109 独立全年运行与跨年重启核验

`hybrid_inputs.py` 从既有可信 2001 年末检查点导出运行包，包含初始状态、参数 deck、manifest、origin，学习分支还包括已完成训练的冻结权重。`hybrid_run.py` 只使用运行包及项目实际配置、逐年气象和 CO₂ 输入。第一天调用原生年初入口以完成 DIM2 和 STOMATE 年初初始化，日后续部分调用 `hybrid_block.admit` 和 `hybrid_block.evaluator`。B28 运行每个 28 天编译块内部的模型状态自行向前传递，输出块末完整 packet 进入下一个块。`retained_joint.block` 负责构造原生编译日输入，`hybrid_run.section` 对气象、日期和气象编码切片，`hybrid_block.evaluator` 验证每一天的完整源时钟并运行同一物理 driver，学习权重通过 HYDROL 替换接口进入实时计算。

本次核验只读取可信本地运行记录，对应研究树 `56eeeec6c1b289c45e9195db02a08cf87693cd1c`，物理树 `6219279e75803ed1d36847771e56e18689a55001`，物理 Python 源文件摘要 `b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`。代码图对研究文件无覆盖且登记版本滞后，过程和调用依据来自对应实际源码。

## 文件、输入及钟表约束

`roll_audit.py` 核验并记录整个证据链。它校验 bundle 文件、原始可信检查点、阈值试验 receipt、训练 receipt 和权重、源脚本、每年 forcing 文件、deck、run 和 year manifest、逐日 ledger、final pickle 的 SHA256。只有可信本地 pickle 且文件哈希符合证据后才读取状态。使用 `delivery_capture.digest_state` 按字段重新计算 restart 数组摘要，并检查每一个版本化 packet 的本地和源时钟映射及全年 handoff 必需字段。参考年度记录也与原生阈值试验完整 365 行逐日记录逐行核对；101 日反馈参考的批次 manifest、计划、试验状态、权重及代码摘要同时通过。

两种 2002 运行初态一致，源累计步从 718320 进入 735840，365 个日状态、每日日末 48 个半小时。2003 前 29 日从 735840 进入 737232，最终本地步 1391，源 clock 锚点 local 0、source 735841。2002/2003 的实测年度 CO₂ 分别为 371.93、374.39 ppm，与项目年度输入相同。2003 B28 连续运行与单独原生日驱动的第 1 天状态摘要完全一致，进入 2003 时共同使用 2002 反馈运行的相同状态和相同文件摘要。

| 对象 | SHA256 |
|---|---|
| 2001 初始检查点 | `25b3e3d8a684ff862123f52432e9dd8c6e67c17c5751ae4af156a413f5fa26f1` |
| 2002 forcing | `5349e9aa6afd438c3ea4cb3ac160cda691def02501096b0925a7d511752e4a38` |
| 2003 forcing | `7b4dd181bee0d2ebbc3c1e6733ded1a2911cf46d80483f5ec78549c7735057ff` |
| PFT14 deck | `97c828ebb95a6a49ae9266adfc948eb7dea51ecfe5a20114989ddc1047a9c95f` |
| Control bundle manifest | `1005818ed88b15dde051d7862d266c25d2ffb4a4c8343fc1fb770b208ae36f94` |
| Feedback_17_C bundle manifest | `6abf33f5690b2859ebd88915c774fd43dc6cf1169c825f3fe5a420e464096d91` |
| Feedback_17_C 冻结权重 | `5ba4f6f248710fcf6f1d30da1121194409f3860a5e8bd62ca27b7c0846bcef42` |
| Feedback_17_C 训练 receipt（360 次训练更新） | `49b4a141240b09095ed8fa793709f61b33a47f1fff3f66e4d7074925ed935483` |
| 2002 反馈末年状态字段摘要 | `31098fb40c1ec9751d737078046cef4ec2720db8b69cc27f1f42e837d4feae09` |
| 2002 反馈末年状态 pickle | `c88472cd5effbc6c902374ae4798694bc4c7dd5ea1138185e92954749570779c` |
| 审计脚本 | `cc8de76e49b9aa83d0d21fe164226995f8f7c5c01ecb084f60c1a9719edca762` |
| 审计 `report.json` | `6dc73aacf4d4e8d6aaf518bc1ac9023bd988879d1b97bdf6109a86e3215e0459` |

## 实测逐日与跨年状态

下表比较同步原生或原生日 hybrid 日驱动与 B28 的所有共同逐日输出。浮点审核比较使用 `rtol=1e-10, atol=1e-8`，整数及布尔字段要求严格相等。三组的第 1 天状态字段摘要与各自 reference 相等。

| 逐日量最大绝对差 | 2002 原生 Control 365 日 | 2002 Feedback_17_C 前 101 日 | 2003 Feedback_17_C 同源重启 29 日 |
|---|---:|---:|---:|
| GPP | 3.759e-11 | 9.170e-14 | 4.591e-14 |
| NPP | 2.699e-11 | 6.578e-14 | 3.303e-14 |
| AGB | 1.460e-12 | 5.329e-15 | 1.776e-15 |
| BGB | 1.732e-12 | 5.329e-15 | 1.776e-15 |
| Maintenance respiration | 2.471e-13 | 4.718e-16 | 1.388e-16 |
| Growth respiration | 1.050e-11 | 2.560e-14 | 1.286e-14 |
| Biomass | 1.330e-10 | 3.411e-13 | 2.274e-13 |
| `co2_to_bm` | 0 | 0 | 0 |
| `bm_to_litter` | 4.940e-15 | 2.082e-17 | 6.939e-18 |
| `turnover_daily` | 2.685e-13 | 4.441e-16 | 1.110e-16 |

GPP、NPP、呼吸及碳转移为 g C m⁻² day⁻¹，`AGB/BGB` 为 Mg dry matter ha⁻¹，biomass 为原生 STOMATE 内部碳量。`report.json` 记录逐字段最大差所在日期、精确相同日期数量、累积差及终点差。Control 全年日末逐日差通过。反馈全年自身轨迹 365 日完整，其中只有前 101 日存在同权重独立原生日 hybrid reference，余下 264 日为自主运行及碳闭合证据。2003 29 日另有以同一 2002 保存状态启动的独立 `--block 0 --resume` 原生日 hybrid reference。

| 独立运行 | 总 GPP | 总 NPP | 末日 AGB | 末日 BGB | 末日 biomass | GPP=0 的日数 |
|---|---:|---:|---:|---:|---:|---:|
| 2002 Control | 77.07849695 | 2.30171982 | 12.30768714 | 6.05423535 | 918.40370843 | 68 |
| 2002 Feedback_17_C | 21.76330056 | -26.60327881 | 11.99505418 | 5.79356730 | 889.49060797 | 130 |
| 2003 Feedback_17_C 29 日 | 7.58474900 | 3.31120524 | 11.97755815 | 5.77560476 | 887.77077313 | 7 |

反馈权重在全年自推中产生较原生更低的 GPP、更多 GPP 为零的日及负的年 NPP。这是实际预测结果和训练模型的限制，前 101 日的高精度比较验证的是两个执行入口的一致性。重新计算四个年段记录的每日 NPP 等式残差最大为 1.11e-16 g C m⁻²，活体碳收支最大残差为 4.55e-13 g C m⁻²。完整 2002 反馈年度缺少独立水量/能源逐半小时对照和相同权重后 264 日轨迹。

年度 Control 参考保存了最后半小时物理诊断，因此可以进一步比较末日的 12 个同步水/热量，而非完整 reference 末年 packet。最大含水率差 3.05e-12，动态根权重完全一致，`us`、`humrel` 各 2.29e-11，beta 6.40e-11，截留水 2.89e-14 mm，土壤温度 2.84e-11 K，`soilflx` 1.29e-10、`soilcap` 7.91e-8，`qsurf` 完全一致。12 量均在审核容差内。`surface_temp` 的参考采集源是 `orchestration.py:6950` 的本步入口旧温（299.030503 K），packet 中是 `orchestration.py:3818` 已更新的温度（298.394815 K），相差 0.635687 K，二者时点不同。审计记录它为不可比项并保留两值。

## 2003 重启 packet 全字段

两种运行的 2003 日 29 最终状态有 7 个组件、346 个命名字段和 369 个嵌套数值叶。组件、字段路径、叶形状、dtype、允许的 NaN 位置和字段来源全部相等。261 个叶的数值和字节完全相等，108 个有舍入量级差异且全部落在审核容差内。最大绝对差为 `thermosoil_previous_step_state/pcapa_en` 的 6.52e-9，HYDROL `mc/mcl` 1.56e-15，根权重 2.78e-17，`humrel/us/limit` 精确相等，土温 `ptn` 1.71e-12 K，地表出口新温 7.96e-13 K。`report.json` 保留全部 369 个叶的逐项统计。

完整包字节级相等检查未通过，因为浮点值存在上述差异且 `SourceClockRuntime.binding.run_id` 和因此派生的 `binding_key` 不同。数字钟表精确相等，其他 binding 字段与全部来源信息完全相等。`jax_orchidee/driver/source_clock.py:639–646` 的 native-run id 生成公式包含实际输出 `used_run.def` 路径。在 `orchestration.py:13324–13333` 的新年内存重绑定路径上，还包含上一年的 binding key 与累计源步。审计用相同输入公式分别重建两个路径的声明身份，两个运行的 `run_id` 均精确匹配内存重绑定公式。数值、来源及钟表条件通过，完整 identity 的差异清晰保留。

## 实际成本和已完成范围

以下是原运行的真实 wall 秒和进程 CPU 秒。B28 的 2002 日 2–365 共 13 次块调用，2003 前 29 日的第 2–29 日一次块调用。`hybrid_check.build` 分别记录 lowering 和 compile 时间，后续调用时间包括等待结果。实际 run 的单核固定位置均为 CPU6，Windows ORCJAX、JAX 0.10.1、float64、`PJRT_NPROC=1`、单线程 BLAS/OpenMP。

| 执行段 | 准备 | 原生首日 | Admit | Lower | Compile | 后续调用 | 年段 wall | 年段 CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B28 2002 Control | 7.48 | 46.01 | 13.39 | 20.34 | 136.87 | 26.63 | 253.29 | 236.41 |
| B28 2002 Feedback | 9.66 | 38.45 | 13.35 | 15.47 | 68.04 | 13.55 | 159.83 | 152.64 |
| B28 2003 Feedback 29 日 | 4.89 | 38.24 | 0.76 | 16.57 | 73.43 | 1.19 | 136.05 | 121.75 |
| 原生日驱动 2003 Feedback 29 日 | 9.16 | 39.09 | — | — | — | 11.32 | 60.32 | 59.14 |

2002 Control 完整进程 wall 255.58 s / CPU 238.16 s / 峰值 5976 MiB。2002+2003 Feedback B28 完整进程 wall 298.70 s / CPU 276.44 s / 峰值 6040 MiB。2003 单独原生日驱动完整进程 wall 63.21 s / CPU 61.38 s / 峰值 3224 MiB。B28 编译器报告临时分配为 5,153,864（Control）及 5,453,568（Feedback）字节，这与进程包含编译器和其他状态的峰值 RSS 是不同测量。原物理全年带观察器参考运行的记录为 CPU12、wall 1162.75 s、CPU 836.875 s、峰值 5211 MiB，耦合参考前 101 日为 CPU4、wall 148.96 s、CPU 101.67 s、峰值 3334 MiB。核心、编译缓存、观测开销和区间不同，不能由这些原始时间推出跨核或跨硬件加速倍数。

`B28-109-feedback_17_C` 的早期尝试留有 run manifest 和 2002 参数文件，其 `years` 为空且无完成日表/重启输出。该目录未被验收。`B28-109-feedback_17_C-v2` 的 run manifest、365 和 29 日完整 year manifest 验证通过。早期失败的确切报错在这一证据目录中不可得，审计不从缺失文件推断失败原因。本次审计没有重跑任何模型，也未涉及跨年自动微分或第二年全年预测。

## 复现审计及证据位置

实际已完成的运行目录为 `outputs/research/monthly_coarse_graining/roll_20261219/`。`B28-109-control`、`B28-109-feedback_17_C-v2`、`native-109-feedback_17_C-resume` 的 `run.json` 中有原始精确命令、每段执行记录和完整源脚本 SHA256。`bundles/109-control/origin.json` 与 `bundles/109-feedback_17_C/origin.json` 保存导出命令。控制参考为 `annual_horizon_20261219/109-boundary`，反馈参考为 `coupled_horizon_20261219/verified/109-feedback/feedback_17_C`。

从原研究 checkout 运行本次只读审计：

```powershell
conda run -n ORCJAX python -m research.monthly_coarse_graining.roll_audit --root E:/ORCHIDEE-MAN-JAX --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/roll_20261219/audit
```

证据输出 `audit/report.json` 保存上述所有路径和 SHA256（包括原始 851,746,768 字节年度气象文件）、命令、环境、逐日对照、全年末态读数、跨年 packet 全字段以及运行实测成本。审计本身使用 CPU16、ORCJAX、JAX x64、`PJRT_NPROC=1`，wall 4.51 s，峰值 336 MiB。`tests/test_monthly_roll_audit.py` 4 项轻量测试通过，覆盖哈希与钟表篡改、逐日同源比较、NaN 掩码及嵌套 checkpoint 字段比较。Ruff 检查和格式校验通过。
