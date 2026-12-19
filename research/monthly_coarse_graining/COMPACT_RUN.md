# 独立运行的 PFT14 物理对照与早期水文网络

## 适用范围和用途

这一组程序把暖区、无雪冻、单一已建群 PFT14、USDA 2 矿质土、非动态植被情形的活跃列提取出来。保留 48 个半小时的光合、能量、水、地表与热过程闭环，日末推进植被碳库。物理对照用于核对交付模型、生成新标签和回代参数。可选的旧网络仅替换水文子过程。这个范围不包括独立求解全部土壤碳、凋落物分解或异养呼吸。

[逐过程追溯](COMPACT_TRACE.md) 记录了源文件、行号、离散分支和逐半小时实测。两站的两日检查在站点 359 发现三帧地表热增量超出一般门限，按原式核对可由两边温度和热容量舍入差解释。一般门限结果保留。[逐日核验](COMPACT_AUDIT.md) 另用交付驱动程序原账本比较十个量及零 GPP 日。物理包对应 `055207b5` 的 `jax_orchidee` 树 `6219279e75803ed1d36847771e56e18689a55001`。

## 复现

在研究工作树根部运行。下例读取现成的 109 站气象和年末重启包。替换站号可运行 359。每份结果均写到新目录。气象、运行包导出只做一次。当前工作树运行 `compact_run` 只需数值包、对应物理代码和环境，不读取逐日教师轨迹或可执行 pickle。导出阶段只接受可信本地重启。

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$b="$root/outputs/research/monthly_coarse_graining"
$c="$b/compact_20261219"
$r="$b/roll_20261219"
$m='research.monthly_coarse_graining'
$cache=Join-Path (Get-Location) 'tmp/horizon_20261219/cache'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$env:PJRT_NPROC='1'
$s='109'
$common=@('--root',$root,'--cpu','10','--cache',$cache)
conda run -n ORCJAX python -B -m "$m.compact_package" @common --weather "$c/met-span/$s" --bundle "$r/bundles/$s-feedback_17_C" --output "$c/repeat/cases/$s"
conda run -n ORCJAX python -B -m "$m.compact_run" @common --case "$c/repeat/cases/$s" --output "$c/repeat/span/$s" --repeats 3
conda run -n ORCJAX python -B -m "$m.compact_run" @common --case "$c/repeat/cases/$s" --output "$c/repeat/learned-span/$s" --learned --repeats 2
conda run -n ORCJAX python -B -m "$m.compact_score" --physical "$c/repeat/span/$s" --candidate "$c/repeat/learned-span/$s" --output "$c/repeat/score/$s"
```

- `compact_driver` 逐年按原 DIM2 时钟和强迫文件绑定大气，包含年度 CO₂。准备一次实测 109 九年 60.89 核秒，359 四十八年 268.88 核秒。参数优化时复用同一大气。
- `compact_package` 对初态、有效参数和站点配置的 135 个字段及所有强迫逐值回读。打包了旧网络的算例默认运行物理对照，显式加 `--learned` 才读权重。
- `--scale` 是 VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME 对各自实际参数的乘数。固定年末初态，首日光合使用继承下来的实际冠层。只改参数不会倒推初始碳库。
- `--days` 选取连续天数。后一次用 `--resume` 指向上一次输出，条件是运行包、源摘要、模型和参数不变。109 旧网络在第 367 天、359 物理对照在第 365 天写盘再读，拼接后的 33 个日字段和 45 个最后状态字段均与一次完整运行逐元素相等。
- `run.json` 保存环境、完整命令、源文件摘要、原始重启与气象身份、参数和分项成本。运行时研究树的部分新增脚本尚在提交前，应按逐文件摘要复核。每次调用后都同步设备，执行检查和日账复核。CPU 为本地 Windows ORCJAX 单核 x64。独立核验结果位于 `$c/audit`，原始年账位于 `$r`。

## 已归档的连续轨迹

结果目录为 `$c/{span,learned-span,score}/{109,359}`。GPP、NPP 为全期累计 g C m⁻²，AGB、BGB 为最后一天的原生物量单位。表内核秒仅计已编译前向，包含该分支在模拟内执行的网络计算。下列四批在不同核心与负载下分别执行，不据此报告配对加速比。

| 站点、年段 | 模式 | GPP | NPP | AGB | BGB | 零 GPP 日 | 各次前向核秒 |
|---|---|---:|---:|---:|---:|---:|---|
| 109，2002–2010 | 物理 | 2812.69 | 1178.39 | 21.37 | 9.19 | 226 | 24.86 / 23.38 / 21.25 |
| 109，2002–2010 | 旧水文网络 | 881.55 | 356.86 | 13.22 | 6.18 | 1031 | 13.02 / 11.92 |
| 359，1963–2010 | 物理 | 77796.44 | 44499.61 | 152.41 | 59.37 | 3 | 120.31 / 112.78 / 123.38 |
| 359，1963–2010 | 旧水文网络 | 78967.24 | 43555.23 | 147.42 | 57.88 | 0 | 117.94 / 118.48 |

所有轨迹的活体碳收支最大残差小于 7.2e−12 g C m⁻²，水分量及能量残差通过各自门限。109 网络多报 828 天零 GPP，漏报 23 天，累计 GPP 偏低 68.66%。359 网络累计 GPP 偏高 1.50%，但维持呼吸偏高 14.36%。这说明只检查守恒或长期 GPP 可能遗漏严重的生理偏差。旧权重仅用作对照。
