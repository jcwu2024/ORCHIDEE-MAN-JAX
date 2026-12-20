# 第二轮全长反传资源测试输入

本轮资源测试的旧开发站固定为 021.0-111.0 和 189.0-093.0。每站只生成
原物理参数（base）的 1963–2010 年共 17,520 个连续日、54 个字段的教师标签。
该输入只提供资源测试的同源目标，不进入训练、归一化、超参数选型或正式独立评估。
尤其禁止将 1987 年及以后数据用于上述模型选择和训练。

## 重现

在研究工作树 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`
的 `research/efficient-differentiable-hybrid` 分支运行。起始版本
`dbca2c43a9b1e5f2ebfc28dc5549997f6372ad99`，固定物理树
`6219279e75803ed1d36847771e56e18689a55001`。两站分别使用独立 CPU8 进程，
强制 CPU、双精度和单线程。原气象、1962 年末状态、四个原参数及配置来自旧
已通过 48 年物理校验的病例。重用物理标签入口 `daily_labels.simulate`，
求解过程及校验阈值与旧标签一致。

```powershell
$base = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$panel = "$base/compact_20261219/panel"
$physical = "$base/shared_20261219/long_panel"
$labels = "$base/shared_20261219/long_labels"
$output = "$base/scaling_round2_dbca2c43/bench_inputs"
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($site in @('021.0-111.0', '189.0-093.0')) {
    conda run -n ORCJAX python -B -m research.monthly_coarse_graining.scale2_cases --root 'E:/ORCHIDEE-MAN-JAX' --panel "$panel" --physical "$physical" --labels "$labels" --output "$output" --cache tmp/scale2/cases --site "$site" --cpu 8
}
```

`bench_inputs/labels/<site>/run.json` 保存代码、环境、参数、重启点及气象的来源和哈希，
编译与运行的 CPU 秒、实际经过时间和峰值内存，同时提供校验明细。
`base.npz` 保存完整 54 个数值字段。`bench_inputs/manifest.json` 固定两站分母并
记录完成状态、输出字节数与文件数、收据及标签的 SHA-256。

新输出首先与原 1963–1968 年和 1963–1986 年 base 标签比较全部 54 个字段，
再与原 48 年物理对照比较全部 33 个日输出字段及完整最终状态，各字段数值
绝对误差门限为 1e-8，离散值和零值条件、供水开关及 GPP 符号条件必须完全一致。
原物理校验还包含逐日时钟、碳收支及水热守恒、原年度配置和强迫，且执行
`daily_fit.labels` 读回逐数组相等验证。

资源测试通过 `scale2_cases.load_benchmark(folder, physical, site, ident)` 读取，
并取得与 `long_fit.example` 同结构的输入、初态、参数、逐日气象和
`daily_joint.Target`。仅接收上述两个已固定站和通过全部校验的 base 收据。
