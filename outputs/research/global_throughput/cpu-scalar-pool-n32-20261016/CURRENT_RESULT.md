# n32四worker模型pilot：完成

job15897520在ibc11b09n32以4allocated CPUs完成，COMPLETED0:0；Start2026-10-16 12:40:46、End13:36:57（UTC+8），完整父3371秒。执行pin `bae03d9ef78726f00987737cdc58eac705a922ae`，终态clean，单次授权submission1/remaining0已关闭。

实际exact4物理核门通过、4独立B1 workers各编译一次，64真点连续Days2–8接9–15，每次完整896 point-days/760原生输出叶。CPU内部strict和reset各760叶PASS；GPU61/64通过、3点有限容差失败保留，exploratory/scientific_acceptance=false。

| 指标 | 实测 |
| --- | --- |
| first core | 35.332382988秒 |
| first wrapper | missing；原harness无独立该timer |
| 5warm core中位/范围 | 35.202923892秒 / 35.013742601–35.274336006 |
| 5warm wrapper中位/范围 | 36.553777376秒 / 35.735560860–36.671327081 |
| wrapper吞吐 | 24.511830632 point-days/s |
| warm core/wrapper busy-core中位 | 3.737708/3.738971（4CPU归一93.442704%/93.474277%） |
| pool ready recorder elapsed | 2919.881854875秒；四worker各真实cache MISS，无hit |
| sampled aggregate RSS峰 | 33.643074036GiB；逐worker Linux HWM约19.616GiB，不相加当同时RSS |
| 完整模型父 | 3.745555556核时；未核实费率0.05/0.07→CNY0.187277778/0.262188889，仅计一次 |
| 完整父CPU利用 | TotalCPU4435 CPU-s（01:13:55）/3371秒=1.315633 busy cores，4CPU归一32.890834%；包含串行编译，与warm分开 |
| warm wrapper单位费用情景 | CNY0.000002266479/0.000003173071每point-day；不另加到父费用 |

独立n24诊断15895364另为COMPLETED0:0/6秒：同job allocation `[18,64,74,81]`仅3个sysfs物理keys；cores/none准入FAIL，selector blocked。其父0.006666667核时、CNY0.000333333/0.000466667单列，不合并模型父。全机hwloc编号映射捕获，但内部Slurm/plugin机制仍未独立证明。

核心证据：[模型结果](model-result.json)、[诊断结论](diagnostic-causal-analysis.json)、[模型source manifest](model-source-manifest.json)、[诊断source manifest](diagnostic-source-manifest.json)、[完整模型sacct](model-receipts/model-terminal-sacct.psv)、[唯一模型父行](model-receipts/model-terminal-parent.psv)、[模型registry终态收据](model-receipts/model-registry-terminal-receipt.json)、[artifact核验](delivery-verification.json)。19份诊断+26份模型原始metadata逐bytes/SHA核验；科学数组未下载/反序列化，旧参考未重算bulk hash。

远端模型输出保留在 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/server-benchmark/cpu4-15897520`，包括完整raw和sealed stage。生产源码diff0，原物理/精度/科学硬门不变，既有14/18/81检查与参考加载15866448复用。两个独立自身registry记录分别关闭，其余52无关记录保持；无重试、延长、改资源或新增job。

本次896真point-days与GPU B1024背景28672重复lane-days不是同总量比较；没有48worker驻留或吞吐结论，不线性外推，不承诺192GB容纳48worker。本结果不授权任何新paid提交。正常commit/push由主管最终验收后处理。
