# B24b 训练与核对

[登记的唯一新增训练项](BRIDGE_LEAF_PROTOCOL.md)只读模型真实的日初叶面积和对应物理标签。网络输入、站内五种参数、权重起点、重置 Adam、训练轮次、365 日年钟，以及正式预测时的原 C3 和日碳程序都与 [B10 joint](BRIDGE_PAIR_PROTOCOL.md) 一致。所有候选仍能独立预报。

## 日初叶面积的导数

[观测和损失](bridge_leaf_objective.py)在原 `signed_rooted.advance` 上取进入当天的 `state.plant.lai`，整个循环没有目标变量输入。额外保存第七列，前六列顺序和单位不变。对重启、后一日 LAI 和前一日末叶碳 × 0.0153 的关系分别在模型和输入标签中检查。源时钟、六碳量、根区和光合收支检查沿用 B10。

- 物理 y 决定层宽。层间距直接读各站原始 `lai_light.laitab`。层界取右边，表的最后一个值是最上一层的上界。精确错层日数作为附带统计。对离散光合计算的反向传播没有手工调整。
- 五条轨迹完整反传。原参先做一次无标签前向。记扰动臂相对原参的叶面积误差除以物理原参层宽为 u。对于 `leaf_pair`，另外四臂对原参 LAI 的导数之和为 −5 × mean(clip(u,−1,1)) / (天数 × 原参层宽)，平均只跨四条扰动臂。原参重算时把它和原 B10 六个碳量导数一起反传。最终全部梯度按五臂平均，再裁剪和更新。乘五在此抵消。所有臂的直接损失都参与各自梯度。
- [训练器](bridge_leaf_fit.py)复用 B10 的五臂调度。历史记录中 `loss` 仍为 B10 小计，`leaf.objective_value` 是训练总损失。辅助传导原参梯度的内积不计入总损失。每一步都用 NumPy 的 `searchsorted` 和独立的 Huber 公式复算新增量、错层日、原参新增导数和总损失。保留原 15 项损失与 A、B、D，新增各臂的层宽损失、日 LAI 绝差、响应损失、错层日数与导数检查。
- [零权重控制](bridge_leaf_control.py)用真实六年及 24 年同站五臂，对未修改的 B10 内核及其原数据读入程序。两种新增目标都检查同样参数下的轨迹与标签、原碳导数和实际更新。正式训练前校验同一种子控制收据、起点、训练顺序、协议和源码。该检查只说明当前计算图内的导数以及与原计算的关系。有限改参和物理回代须另验。

## 运行

在独立的工作副本与新的证据目录复算。ORCJAX 单进程单逻辑核，`--cache` 指向工作副本内的可写缓存。示例用 43，另一种子为 71。所有原资料的注册位置和指纹须与报告一致。运行器拒绝覆盖已封存记录。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$b = "$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf"
$common = @('--root', $root, '--cache', 'tmp/bridge_traces/cache', '--cpu', '8', '--seed', '43')
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_leaf_control @common --output "$b/leaf/control/43"
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_leaf_fit @common --name leaf --output "$b/leaf/leaf/43"
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_leaf_fit @common --name leaf_pair --output "$b/leaf/leaf_pair/43"
```

只读取已验证的第 232 步，经[登记入口](bridge_trials.py)分别进行[日初与分配](BRIDGE_LEAF_PROBE.md)、[原五臂过程](BRIDGE_TRIAL_PROCESS.md)、[开发与长期](BRIDGE_TRIAL_ASSESS.md)、[十六站](BRIDGE_TRIAL_TRANSFER.md)预报和独立读回。仓库保存小表及方法，完整 run.json、逐日重放和检查点放在输出根目录。
