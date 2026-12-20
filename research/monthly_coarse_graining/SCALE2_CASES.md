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
已通过 48 年物理校验的站点算例。重用物理标签入口 `daily_labels.simulate`，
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

## 实测结果（2026-12-20）

两站各连续积分 17,520 日并成功读回。运行在 Windows ORCJAX 的 CPU8、float64
环境。原标签入口和 compact 物理过程各源码的 SHA-256 完全匹配，物理 Git 树固定。第一站的运行提交为
`91549efd86d61197b7f7312d51173691c90b8d35`，第二站为
`60c109e2850a376ea6d0258892a732c1ce205780`。
新增脚本的运行文件 SHA-256 在两站均为
`c40e26ba299eac762c2b0f8890fd86594c36254745c2f3606509c778ce4f8222`。

| 站点 | 编译 CPU 秒 | 积分 CPU 秒 | 完整 CPU 秒 | 完整经过秒数 | 峰值 MiB | base 文件字节数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 021.0-111.0 | 16.22 | 150.22 | 184.53 | 213.82 | 1191.19 | 129,938,886 |
| 189.0-093.0 | 20.08 | 138.91 | 176.86 | 203.92 | 1208.59 | 113,101,166 |

下表各行的分母为每站数值数量，按原数组逐值比较。两站的数值全部完全相等，
四项比较和全部相关离散判据均通过。

| 对照 | 字段数 | 每站数值数 | 两站最大绝对差 | 两站不一致数 |
| --- | ---: | ---: | ---: | ---: |
| 原首 6 年教师标签 | 54 | 3,644,160 | 0 | 0 |
| 原首 24 年教师标签 | 54 | 14,576,640 | 0 | 0 |
| 原 48 年物理日输出 | 33 | 1,559,280 | 0 | 0 |
| 原 2010 年末完整物理状态 | 45 | 444 | 0 | 0 |

两站的起始时钟均为 35040，末日时钟 876000。零 GPP 天数分别为 211 和 0。
两站的逐日活体碳收支残差最大绝对值分别为 4.90×10⁻¹² 和 3.52×10⁻¹² g C m⁻²。
各项水量和能量检查均通过原门限，分项明细保存在各站收据的 `closure` 字段。

`daily_fit.labels` 对两站 54 字段逐数组读回完全相等。CPU8 另以公开入口
`load_benchmark` 实际读取了两站全部 8 个目标数组，全部数值有限，检查了参数、
初始和末日时钟及目标维度。六项观测为 (17520, 6)，其余目标数组对应日内 48 步和
11 个土层。轻量单元测试 7 项通过。

| 站点 | 标签 SHA-256 | 运行收据 SHA-256 |
| --- | --- | --- |
| 021.0-111.0 | `ff746e30075159d65518e1b486f0bcd52c733b18ce87a9321a6396a831fb5067` | `d0cec593b4f385f663943e2c9120bdc52655d3692085165b8ea8b69d76e1554f` |
| 189.0-093.0 | `ac51f32b165a49706e70916db2f1360f4ac6cfd705be477fae02a65ddb6eeb21` | `479fac4d6e30b1b09f7a54075afc62b1b7c3bd0554113edc4de593b32d27897f` |

资源输入总目录含 5 个文件共 243,315,545 字节，完成清单 `manifest.json` 的状态为
`ok`，SHA-256 为 `263723c892b07e160a947fb6c76394178fe94c5277d3f20817fb55eb5e813eed`。
专用缓存目录在运行结束后为空，已清理。
