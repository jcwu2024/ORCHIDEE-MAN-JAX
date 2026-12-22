# B23b　交替使用成对浓度的物理监督

执行[登记条件](BRIDGE_ENRICH_PROTOCOL.md)，输入为[成对物理标签](BRIDGE_ENRICH_REFERENCE.md)独立读回后的签收结果。使用 B10 的 M48 网络和联合目标，仍以日为单位递推。实际运行没有新增神经参数、分支、额外的 C3 计算或教师依赖。

## 可比性

- 两种子分别从相应历史 M48 第 1450 步出发。冻结 B10 joint 每种子最终报告的 SHA-256，重建名册、权重和初始优化器，保留其原参数倍率、归一化、两项系数、学习率、裁剪和完整梯度。232 次更新对应 4 轮，每次同站 5 臂，合计 9840 站臂年，按原 8 个长站及 50 个短站分配。
- [训练入口](bridge_enrich_fit.py)按 B18 的原 38 站位置给每个合格站分配两个高浓度轮次。资格按零改动通过、原六年及 1.20 C 全部五臂均可用确定。失败站保留原浓度，之后站的次序不变。至少 30 站合格才运行。若 38 站均合格，76 次高浓度更新、2280 站臂年。其余 20 站的增量浓度只用于[响应评价](BRIDGE_ENRICH_RESPONSE.md)。
- 原五臂顺序的哈希不变，另存每个轮次、站、实际倍率的摘要。每步在传入原联合目标前，核对所有实际半小时的 CO₂、参数、时钟、离散门、同站初始态及物理标签。原气象其他通道不变。对新标签以同一份变动后的 Days 生成神经条件和物理 C3 驱动。重算并核验每步实际浓度。所有更新走同一 [station](bridge_pair_fit.py) 前向和反向，基准臂接收其余四臂对差值的导数。以最终 232 步为唯一待评价权重。
- [等价控制](bridge_enrich_control.py)重放 B10 原前五次更新。每一步从同一权重和 Adam 状态分别走原入口和带浓度记录的原浓度入口，比较逐日预测、监督、统计、损失、两侧导数、各臂和总体梯度、更新权重、优化器及范数。继续真实更新，同时核对原 B10 已存的全部数值指标和样本分量。旧档案只存首个和定期权重，前五步逐权重比较用现场重放。补足前五步未覆盖的窗口长度，再从初始状态重复一次高浓度五臂对照。用 NumPy 独立重算损失和伴随，离散精确、连续绝差不超过 10⁻⁸。控制中的五个原浓度批次单独计费，不进入训练。

## 运行与读回

从研究工作树用 ORCJAX CPU 单进程双精度，沿用原 [B10](BRIDGE_PAIR_PROTOCOL.md) 运行环境。各路径相对 `E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf`。两个种子各先运行 `bridge_enrich_control` 至 `enrich/control/<seed>`，通过后再运行 `bridge_enrich_fit` 至 `enrich/fit/<seed>`。两者命令均为 `conda run -n ORCJAX python -B -m research.monthly_coarse_graining.<模块> --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --output <完整路径> --cpu <核> --seed <43 或 71>`。需新目录，训练从中断点恢复另传 `--resume <旧路径>` 并核验合同、完整已存历史和检查点。

合成测试 [test_monthly_bridge_enrich_fit.py](../../tests/test_monthly_bridge_enrich_fit.py) 覆盖两个种子、失败不重排、五臂输入一致性、原标签保留、浓度与离散统计篡改检查。真实评价另见[普通过程](BRIDGE_ENRICH_PROCESS.md)、[条件响应](BRIDGE_ENRICH_RESPONSE.md)、[开发与时间外推](BRIDGE_ENRICH_ASSESS.md)。
