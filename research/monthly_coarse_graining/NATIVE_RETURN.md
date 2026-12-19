# 日混合模型反演参数回代完整物理驱动

2026-12-19 · [原反演](DAILY_INVERSE.md) · [日模型](DAILY_MODEL.md) · [紧凑物理逐日审计](COMPACT_AUDIT.md)

**结果**　两个预选案例各完成六年完整交付物理驱动。围绕同一个原始年末状态，原样回代四个反演参数再逐日核对既有未加速紧凑物理，359 站六项最大绝差 4.85e−12，109 站为 5.63e−11，两站零 GPP 日分类完全相同。359 的联合目标由 108.02 降至 0.048，留出三年 GPP 偏差 −0.070%。109 的联合目标由 531.86 升至 1032.90，留出三年 GPP −8.24%、期末 AGB −4.03%。359 的参数回代改善和 109 的反演失败均在完整交付物理中得到核验。本次只覆盖这两个无噪声合成观测案例。

## 设计与数值来源

从原日混合模型无噪声反演中预先选定 359 站 A 组和 109 站 B 组（`mixed_lo-noise0` 与 `mixed_hi-noise0`）。两站分别从 1962 和 2001 年末原始状态启动，连续积分 2190 天。前三年为反演窗，后三年为留出窗，中间不重置状态。被选定的参数为原记录的 `physical_parameters`，核对原物理参数逐元素乘以优化器最终乘数，保留 float64 的全部有效数字。

| 站点 | VCMAX25 | MAINT_RESP_SLOPE_C | ALLOC_MIN | RESIDENCE_TIME |
|---|---:|---:|---:|---:|
| 359 原配置 | 63.292943 | 0.0296371 | 0.2323072 | 12.6732218 |
| 359 反演 | 60.01948770594963 | 0.03242299542559121 | 0.22088753588372426 | 13.686148748730917 |
| 109 原配置 | 65.1264312 | 0.0022861 | 0.2865736 | 73.7213699 |
| 109 反演 | 62.65482629881507 | 0.0019409448188229081 | 0.28675076776494124 | 77.86155640236807 |

ARJV 在 359 为 2.45495497223，在 109 为 2.41047489333。

回代脚本 [native_return.py](native_return.py) 从已归档的控制运行包读取相同检查点，仅替换四个 PFT14 的 deck 数值，沿用原始 forcing、年 CO₂、时钟、配置和不联动的 ARJV。每年用 `delivery_capture.prepare` 和 `transition` 完成原生年初，然后用既有 `hybrid_run.later` 执行完整半小时物理的 28 日编译块，学习权重为空，物理乘数为全 1。同一年度 context 的两个实际参数 payload（`_compiled_stomate_parameter_values`，`_compiled_diffuco_parameter_values`）在年初前后分别逐值读取并核对，后续块从该 context 同一函数读取有效参数（`retained_joint.py:176–196`）。

Fortran 来源位于 `fortran_source/ORCHIDEE`。

- `src_parameters/pft_parameters.f90::config_pft_parameters` 3234–3252 读 VCMAX25/ARJV；`config_stomate_pft_parameters` 4165–4170、4222–4227、4533–4539 读其余三个参数。
- `src_stomate/stomate_vmax.f90::vmax` 319–355 通过 VCMAX25 与叶龄效率计算之后使用的实际冠层 Vcmax；`src_sechiba/diffuco.f90::diffuco_trans_co2` 2460–2467 通过独立 ARJV 与生长温度计算 Jmax/Vcmax 比。初始冠层仍来自原年末 packet。
- `src_stomate/stomate_data.f90::data` 162–164 对应呼吸温度系数三项；`src_stomate/stomate_resp.f90::maint_respiration` 292–293 使用系数；`src_stomate/stomate_alloc.f90::alloc` 623–630 用 ALLOC_MIN 控制年龄依赖分配；`src_stomate/lpj_gap.f90::gap` 225–235 通过 RESIDENCE_TIME 计算死亡率。
- `fortran_run_scripts/paper_250919/Job0_bio` 315–322 移交三个原生 restart 文件。对应完整交付驱动的 `paper_1961_driver_restart_year_start_day_result` 13228–13440 及 `_paper_compiled_forcing_day` 11670–11745 每年按实际检查点、气象和累计源半小时钟转接。

原生年度收据保存首日状态、源时钟、CO₂、强迫文件和首日 14 个强迫字段的摘要、实际参数、日账、前后状态摘要和年度重启文件。校验脚本 [native_return_audit.py](native_return_audit.py) 读取反演、标签及原生日账的原始归档摘要，检查每年连接和历法，逐日比较六个回代观测，另外读取基准十量。采用原紧凑审计门限绝差 1e−8、相对差 0，严格检验零 GPP 分类。与干净合成目标对比时使用原来 78 项观测、同一误差尺度和原始物理目标，留出通量累计和期末库存也在日账计算。合成干净目标来自未加速紧凑列。

原反演回代 NPZ 只有六个观测，死亡量、周转和总活体碳等额外字段只能从完整驱动本身检验闭合，基准/干净标签 NPZ 则提供十项。所有结果路径位于 `E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/native_return/`。

## 零改动控制

359 站 1963 年前七日使用完全普通的逐日交付驱动和原配置重算，通过完整的原生整年归档核验。窗前和第一日状态字段摘要完全相同，六项第一日观测逐位相同。七日十项最大绝差 1.14e−13（活体碳），没有零 GPP 分类不一致。最大 NPP 及活体碳日闭合残差分别为 2.22e−16、2.73e−13 g C m⁻²。

本地 Windows ORCJAX Python 3.11.15、JAX 0.10.1 CPU float64，CPU8 单逻辑核，`PJRT_NPROC=1`，BLAS/OMP/MKL=1。七日控制额外设置了 XLA_FLAGS，冷编译日志出现 algebraic simplifier 循环优化提示。控制自然完成，处理器时间为 274.58 秒。回代开始前根据原对照环境清除额外 XLA_FLAGS 以匹配归档缓存。初始控制脚本在运行中已经读入，之后修正了读取旧对照中 29 日短段的筛选及回代编译环境，控制执行源码保存在 `control-359/native_return_at_start.py`，SHA-256 与其原始执行收据相同。

## 359 站 A 组完整六年

359 的 1963–1968 连续 2190 日完整原生回代与紧凑回代的六项观测，全部符合绝差 1e−8 的门限。六项最大绝差如下，两者零 GPP 日均为 0，首个数值差为第 1 日 GPP 的 +8.88e−16 g C m⁻² day⁻¹。原配置基准在相同六年内的原生与紧凑十项最大绝差 5.91e−12。源钟从 35040 累进至 140160。回代 NPP 分解及活体碳日闭合残差最大值分别为 6.66e−16、8.35e−13 g C m⁻²。

| 逐日观测 | 回代绝差最大值 |
|---|---:|
| GPP | 4.85e−12 |
| NPP | 3.48e−12 |
| AGB | 3.91e−14 |
| BGB | 4.97e−14 |
| 维持呼吸 | 2.01e−14 |
| 生长呼吸 | 1.35e−12 |

78 项相同观测的标准化目标从原生基准 108.024270152292 降至原样回代的 0.0482779724417029，与原紧凑回代一致。干净真值后三年累计 GPP 为 2924.16731468，回代为 2922.12502290 g C m⁻²（−0.0698418%）。原配置基准偏差为 +20.6175%。后三年 NPP 累计偏差 +0.0153028%，第六年末 AGB +0.2074412%、BGB −0.2044432%，后三年维持/生长呼吸累计分别为 −0.2280825%/+0.0153028%。

前三年原生连续进程耗时 360.84 核秒、380.32 墙秒至第三年完成截至当时的收据，峰值 9251.4 MiB。观察到年度编译缓存使进程 working set 逐年增长。1965 完整年度重启落盘后终止这次进程，保留当时的根报告 `run_before_split.json` 与刚创建的未完成 1966 目录 `1966-interrupted-before-annual-receipt`。用 [native_return_split.py](native_return_split.py) 每个新年度开启一个独立进程，核对原参数、同一代码摘要、年末重启原文件 SHA、字段摘要和源钟后交给相同的 `simulate`。留出期没有改变初始碳或水热状态。每次执行前检查至少 9 GiB 可用虚拟内存。后三年单年进程成本分别为 160.78、154.98、151.59 核秒，峰值分别为 7332.7、7334.3、7330.4 MiB。六年累计 828.20 核秒、871.57 活动墙秒，不包括等待下一进程启动的空档及停止后的片段。

| 文件 | SHA-256 |
|---|---|
| `359-mixed_lo-noise0/run.json` | `76c1519022692788cecc57a37492219424aa6717d71dd685254b40d15635fc16` |
| `359-audit/report.json` | `ee09a1fb93e025373cb730094145766ae3e3802823d897c723bf6f96134ff9b6` |
| `359-audit/daily.npz` | `1472918ed4a738bc625f4e2f75ffd8669f2937ce3be85989582f0bee5ab4ad16` |

## 109 站 B 组完整六年

109 的 2002–2007 连续 2190 日全部符合同一绝差门限，两者零 GPP 日数均为 213，零值日期完全一致。首个数值差为第 1 日 GPP 的 −2.07e−14 g C m⁻² day⁻¹，原配置基准同源十项最大绝差 8.30e−11。源钟从 718320 累进至 823440，ARJV=2.41047489333。回代 NPP 分解及活体碳日闭合残差最大值分别为 6.66e−16、8.85e−13 g C m⁻²。

| 逐日观测 | 回代绝差最大值 |
|---|---:|
| GPP | 5.63e−11 |
| NPP | 5.27e−11 |
| AGB | 8.74e−12 |
| BGB | 1.04e−11 |
| 维持呼吸 | 1.71e−12 |
| 生长呼吸 | 1.59e−11 |

前三年 78 项相同观测的标准化目标从原生基准 531.858383957746 增至原样回代的 1032.904833610969（+94.2%），重现原反演的失败结果。三年累计 GPP 对干净真值偏差由 +6.1921% 变为 +2.9330%，月通量和库存组成的联合目标显著恶化。干净真值后三年累计 GPP 1139.00518548，回代 1045.14658998 g C m⁻²（−8.2404011%），原配置基准偏差为 −10.86686%。后三年回代 NPP 累计 −13.2129157%，第六年末 AGB −4.0342305%、BGB −3.6934100%，后三年维持/生长呼吸累计分别 −3.7183967%/−7.3885443%。第一留出年累计 GPP 偏差 +15.10%，两年合计 −7.00%，三年合计 −8.24%。

109 六年每年分别开启原生独立进程，通过年末快照文件、状态摘要和源钟接续。各年度活动 CPU 秒依次 153.59、127.27、126.69、138.36、155.88、194.83，合计 896.61 核秒、1001.75 活动墙秒，峰值 7342.66 MiB。末年系统负载及可用虚拟内存波动较大，编译和同步块的实测墙钟增加。本次执行条件与 359 的前三年连续进程有差异，成本不直接用于两个站点之间的速度比较。

| 文件 | SHA-256 |
|---|---|
| `109-mixed_hi-noise0/run.json` | `7beb718d3f04e664403c9de9530b089c924c8a78d4c10f4b3d74b521a218c0a2` |
| `109-audit/report.json` | `12d7ef6ca8e9c93f03f06110618eadf3cfde0e84096d52b4ed35fe2be8587d8d` |
| `109-audit/daily.npz` | `2747fa526519564ad695dfb4999fbab2cb2b0a084c43af1a5bfd03a1ef849e6d` |

本次回代将参数送回完整的水、热和碳物理，六个回代可比输出逐日证实原来紧凑回代的两个结果。干净合成目标仍由同源紧凑物理生成，未对目标参数本身另做完整驱动六年积分，未用真实观测，完整水热收支逐半小时审计和其他 PFT/站点也不在本次范围。

## 复现

在研究工作树原物理树 `6219279e75803ed1d36847771e56e18689a55001` 下运行。入口记录脚本摘要、Python 路径、实际物理源码摘要、参数、bundle 和反演归档。所有运行目录指定为新路径，逐年接续使用该运行自己的上一年重启文件。下例可从原始起点逐年分进程复算 359；109 将站点和年度区间改为 109、2002–2007。

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$out="$root/outputs/research/monthly_coarse_graining/shared_20261219/native_return/repeat_359"
$cache="$PWD/tmp/horizon_20261219/cache"
$m='research.monthly_coarse_graining'
$env:PJRT_NPROC='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($year in 1963..1968) {
  if ((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory -lt 9437184) { throw 'Available virtual memory below 9 GiB' }
  conda run --no-capture-output -n ORCJAX python -B -m "$m.native_return_split" --root $root --cache $cache --site 359 --year $year --cpu 8 --output $out
  if ($LASTEXITCODE -ne 0) { break }
}
conda run -n ORCJAX python -B -m "$m.native_return_audit" --root $root --site 359 --run $out --output "$out-audit"
```

本地轻量核验 `tests/test_monthly_native_return.py` 三项通过，分别检验只改动指定的四条 deck 行且保留原 ARJV、逐日门限统计和零 GPP 分类、固定 no-leap 自然月聚合。Ruff 检查与格式检查通过。
