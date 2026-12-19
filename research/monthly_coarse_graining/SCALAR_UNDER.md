# 总水量推断 HYDROL 欠残余门

在指定暖 USDA2 矿土、`dz[0]=0`、单活跃土块、无冰及无额外水源、源再分配深度 2 m 的范围内，总水给出源门的**实数算术关系**。但它不与浮点源实现逐位等价：本次构造的混合剖面在阈值附近实际出现了布尔反例。因此 `scalar_under.flag` 是标量诊断，不能未经独立处理直接替换原物理的严格 `under_mcr` 硬门。

## 推导和 API

源积分权重 `w[i]=(dz[i]+dz[i+1])/2`，最后的 `dz[i+1]` 为零；`W=Σw[i] mc[i]`，`R=MCR Σw[i]`，`MCR=0.057`。`hydrol.f90::hydrol_soil_smooth_under_mcr` 7663–7732 的向下和向上传贷按相邻权重比传递亏缺。实数算术下，如果最后顶层仍缺，则其余节点已达 MCR，顶层剩余亏缺 `E=max(MCR−mc_top,0)` 满足 `max(R−W_before,0)=w[0] E`；源门是 `E>1e-8`，所以入平滑判据为 `R−W_before > (dz[1]/2)×1e-8`。源随后在 7734–7745 行将顶层补额按固定 2000 mm 深度均摊回所有节点；因此出平滑判据为 `R−W_after > (dz[1]/2)×1e-8×Σw/2000`。两式都保持严格大于，不裁剪总水。

`flag(total_mm, dz, *, after=False)` 接受标量或数组总水及 11 节点 `dz`；默认传**入平滑前**总水，`after=True` 传**平滑后**总水。形状会检查；调用者必须确认上述物理范围及固定深度，函数没有在 JIT 内验证土壤类型、`dz[0]`、掩膜或是否冻结。它返回按浮点运算得到的估计门，而不是数值误差界内的源判定。

## 随机、边界与真实轨迹

固定种子产生 17,097 个正含水剖面，其中 5,097 个均匀或混合湿干剖面的总水紧邻阈值。与 `hydrol_soil_smooth_under_mcr` 比较，入平滑标量门有 9 个布尔不一致，出平滑门有 6 个；最大距离各自阈值均约 `2.15e-14 mm`，距离超过 `1e-10 mm` 的随机样本无不一致。例如一个样本入平滑总水 `114.00000004277885 mm`，源计算 `excess_top=1.0000003367e-8` 因而为真，标量门为假。差异源于水量归约、逐层转贷和比较的浮点顺序；无论样本数量如何，不能将远离门的观察扩大为所有输入的逐位等价。随机样本的源 `excess_top×w[0]` 与 `max(R−W_before,0)` 最大差 `5.69e-14 mm`。

该网格的 `Σw=2000.000000922 mm`，并非浮点意义上正好 2000。极干随机剖面平滑前后水量最大差 `3.87e-8 mm`；源末步再分配预测的差 `E×w[0]×(1−Σw/2000)` 与实测最大相差 `5.69e-14 mm`。所以不能把源的固定深度除数悄悄替换为权重和，也不能声称浮点水量严格不变。

| 固定训练站，首年 base | 半小时数 | 源门为真 | 出步标量门不一致 | 距阈值最近 | 源门假但供水关闭 | 负湿通量步数 |
|---|---:|---:|---:|---:|---:|---:|
| 249.0-111.0 | 17,520 | 6,487 | 0 | `3.94e-6 mm` | 1,568 | 1,223 |
| 313.0-079.0 | 17,520 | 0 | 0 | `0.01242 mm` | 2,103 | 408 |

249 的出步总水低于均匀 MCR 基准最多 `0.03435 mm`，最低节点含水 `0.0569828272`；313 的首次年份没有 `under` 真值。负湿通量是源能量结果，未夹零。两站同一物理源码 `compact_model.advance(trace=True)` 从各自初态连续重新运行，所得入步供水、逐步湿/裸/蒸腾、土壤湿度、增长及日 GPP 与原训练标签的最大绝对差分别不超过 `4.64e-10`、`2.05e-9`；逐日源时钟均一致。这是浮点复算容差内的轨迹，不是标签逐位重放。

原模型在 `under` 为真时将根层 `us`、`humrelv` 和 `soil_wet_ns` 清零（`hydrol.f90::hydrol_soil` 6699–6722），后者进入 `shumdiag`；裸土限制另外在 7159–7162 强制为零。注意该段注释提到 `vegstressv`，但实际代码没有在此处按 `under` 直接清零 `vegstressv`；生长胁迫仍由层水和根分布计算。真实 249 源门为真的步骤里 `h`、growth、`shumdiag` 和 limit 均为零；这是该轨迹的观察，不应把 growth 是否为零归因于一个未执行的直接赋值。门为假也不能推出有供水、正生长或非零湿度：上表两站合计有 3,671 个源门为假但供水关闭的步骤。

使用**源的同一逐步剖面、入步根和原能量边界**，分别用源门和标量门重算后续诊断：两站 `h`、growth、`shumdiag` 最大差均不超过 `5.56e-16`，limit 差为零；以候选上一时步供水和源的入步蒸腾计算的实际总根吸最大差 `1.12e-16 mm`，供水门差异为零。这里源与标量门在真实轨迹上完全相同；上述微小残差也出现在用源门独立重算的零变化控制中，不能归因于标量门。每步保留源/候选总水、门、阈值余量、`h`/growth/`shumdiag`/limit 及误差、入步与实际根吸、裸和湿通量；这是条件单步比较，不是用标量门独立自由运行的新轨迹。

## 证据和复算

研究工作树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX` 的 `research/efficient-differentiable-hybrid`，运行 HEAD `37d1fd69a9c5a014ea17dcccd98dfc45e29df7e7`、物理树 `6219279e75803ed1d36847771e56e18689a55001`。Windows、ORCJAX Python 3.11、JAX CPU x64、单逻辑 CPU 18、`PJRT_NPROC=1`、OMP/BLAS 线程数均 1；运行前 `FreeVirtualMemory` 高于 9 GiB，墙钟 93.68 秒、进程峰值 787.18 MiB。只读取上述训练站 base；未读取验证、测试或留出臂科学值。

结果目录 `outputs/research/monthly_coarse_graining/shared_20261219/canopy_bridge/training-year-exact/scalar_under/final/` 中 `run.json` SHA256 `c4f3b8d49cf76f5e7826a298aaab57a6bbad8996f632e9b812c9378f5ec6d534`；逐步文件 `249.0-111.0.npz` 和 `313.0-079.0.npz` 的 SHA256 分别为 `f38e7ac8dc918675e3abbc49ba93e23004ac615f5a4986441d1a9ddf76bde3b1`、`777a74703201e6327cfddfd96d53a790b288c8a27589e7b40a68c87b79391b54`，已重新核验。`random.json` 保留阈值反例；固定种子和生成代码使剖面可复算。`run.json` 记录训练选择与标签收据、所有相关研究源码哈希、环境及每站源计算成本；源码运行前后哈希一致。源 `hydrol.f90` SHA256 `39fa6d4bf4385c89a4370d75d314b07adf43fc1462b0c003d61d4c4dc3f20577`，JAX `hydrol.py` SHA256 `af61e86ab7ce5e29bdefb325fbba210b936289cc857959e770c20848d03a3b81`。

设置上述环境变量后，在研究工作树运行 `conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.scalar_under_check --root E:/ORCHIDEE-MAN-JAX --panel E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel --cache tmp/horizon_20261219/scalar-under/cache --output <尚不存在的新路径> --cpu 18 --days 365`。脚本限制只允许上述两个训练站及前 365 日。单元测试覆盖远离门的随机剖面、阈值两侧、未裁剪负总水和 `under=False` 但无根供水的反例。
