# D3　独立运行一份冻结的混合模型

**五套权重已全部导出。** 目前建议先试全批 M96，M48 留作对照。021 站 50 年的五次独立重放均完成。每次只打开输入与权重两包内的七个项目数据文件。复用气象后，六项逐日输出与独立评估的最大绝差为 9.95 × 10⁻¹⁴，GPP 零值掩膜完全一致。标准投影及四轴倍率导数与单独计时程序的最大绝差为 1.65 × 10⁻¹⁴ 以内。这次核验使用有符号入口和原始参数，并未测试所有站和参数。[重放记录](LARGE_RUNTIME_MANIFEST.json) · [模型表现和局限](LARGE_RESULTS.md)

[运行入口](large_runtime.py)使用同一个研究工作树和 ORCJAX 环境。只需一份模型包和一份数值输入包。模型包提供网络权重和训练归一化尺度。输入包提供站点、四个原始参数、ARJV、1961 起始空碳库和建群材料、逐年 CO₂、盐潮以及由原六小时气象按原驱动准备的半小时时钟。50 年是连续的一次推演。切换参数重新从首日开始。无需先跑两年物理模型，也不要求读取物理轨迹、教师标签、优化器或训练目录。

这里的独立性指可以独立推演和求生态参数梯度。显式光合及碳库等物理部分仍然使用本项目代码。当前支持已核实的暖区、无雪、USDA 质地 2 的 PFT14 过程。水热量为网络近似，守恒检查覆盖活体碳，不代表全生态系统水、热、碳均已闭合。固定网络能否代替原模型反演参数取决于后续专门检验。

## 文件

- 运行根路径为 `E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/large_f660541f/standalone`。输入样例 `021.0-111.0` 取自已验收的训练站。目录中只有 `initial.npz`、`forcing.npz`、`manifest.json` 和 `sha256.txt`。输入摘要为 `ffcaf3e4c3302830793954b04a8dceb62443ef08f94758d43349f0261d7f65ca`。导出后重新打开并核对全部输入。若有其他站的等价输入，可直接构造 `large_runtime.Case`。
- 第一批的目录名为 `P1-m48`，全批按架构命名为 `P3-m48`、[P3-m96](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/large_f660541f/standalone/P3-m96)、`P3-wide`、`P3-lstm`。模型目录包含 `network.npz`、`manifest.json` 和 `sha256.txt`。可以只带一份模型和一份输入。导出时核原检查点、所有权重和归一化逐项一致。带 `-reuse` 后缀的目录保存每次核验输出，无需随包携带。
- 本地只读检查文件内容摘要。可以用 `--model-pin` 和 `--input-pin` 额外传入独立保存的清单摘要。不要把权重、逐日结果或气象放入 Git。

## 命令行

从研究工作树执行。下例复现全批 M96 的独立重放，输出到新目录。若需按严格入口审核，去掉 `--signed`。只在显式传入该项时允许负日总光合在活体碳收支中扣减。任何未通过的严格轨迹都应单独保留。新调用使用新的输出位置。

```powershell
$env:JAX_ENABLE_X64 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:PJRT_NPROC = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$pkg = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/large_f660541f/standalone'
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.large_runtime `
  --cpu 8 --model "$pkg/P3-m96" --inputs "$pkg/021.0-111.0" `
  --model-pin 55bac7d4a42e8969a96a8387f9271d6c40cc88b32b848b0678bdb3e000421a0e `
  --input-pin ffcaf3e4c3302830793954b04a8dceb62443ef08f94758d43349f0261d7f65ca `
  --output "$pkg/example-m96-01" --signed --gradient --reuse-weather
```

`forecast.npz` 中的 `daily` 为 18,250 × 6，按 GPP、NPP、AGB、BGB、维持呼吸、生长呼吸排列。通量为 g C/m²/日，生物量为 t 干物质/ha。`annual` 为 50 × 6，按年末 AGB、年末 BGB、全年 GPP、全年 NPP、全年维持呼吸、全年生长呼吸排列。`run.json` 记录输入与模型摘要、执行信息和可选梯度。

## 在优化循环中反复调用

```python
import numpy as np
from pathlib import Path
from research.monthly_coarse_graining import large_runtime, large_speed

pkg = Path("E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/large_f660541f/standalone")
model = large_runtime.Model.load(pkg/"P3-m96", pkg/"021.0-111.0", signed=True, reuse=True)
daily = model.forecast()
q = np.array([1.1, 1., 1., 1.])
perturbed = model.forecast(q)
value, dq = model.value_and_grad(q, large_speed.projection(model.years))
dtheta = dq / model.nominal
```

- 倍率顺序为 VCMAX25、维持呼吸温度斜率、分配下限、驻留时间。ARJV 固定。举例只改变光合参数，实际可用参数范围还要检查科学约束与该配置下的支持分支。梯度对倍率求导，除以本站原始参数得到对实际物理参数的梯度。
- `--gradient` 使用[统一计时](LARGE_COST_PROTOCOL.md)的标准投影，属于导数诊断。Python 入口可以传入任意长度为 26 × 年数的有限权重向量。每年依次排列十二个月的平均 GPP、十二个月的平均自养呼吸、年末 AGB 和 BGB。若权重向量取为某个目标对这些输出的梯度，`dq` 即链式法则得到的参数倍率梯度，返回的标量仍是线性投影。这里没有设定观测误差或完整同化算法。
- `Model.load(..., reuse=True)` 或 `--reuse-weather` 为可选的[固定气象复用](LARGE_INFERENCE_PROTOCOL.md)入口。适合在同一进程上多次改变生态参数。首次需编译，单次命令退出后不会跨进程保留缓存。改变气象、站点、初态、权重、归一化或入口时重建对象。若跨阈值导致复用与原路径不一致，以不复用的结果为准并留下记录。
