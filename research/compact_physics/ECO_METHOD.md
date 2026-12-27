# 生态参数导数复核方法

本轮从 `research/compact-physics` 的 `80a1e43aadaf0ec2dcae00e0846072ab2aefc2b9` 接续。保持 `jax_orchidee` 树 `6219279e75803ed1d36847771e56e18689a55001`、`research/monthly_coarse_graining` 与统一物理入口不变。仅两站、四个站点与参数组合。取数依据见 [协议](ECO_CASES.json) 和 [D7 原参交接](ECO_HANDOFF.md)。本轮结论见 [ECO_GRADIENTS](ECO_GRADIENTS.md)。

## 先复算，不运行模型

在独立 Compact 检出根目录使用本机 ORCJAX。输入位于 E 盘项目主目录。按 [批次索引](ECO_RUNS.tsv) 逐个锁定成功报告及失败尝试。脚本不解包、不加载 pickle、不生产训练数据。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
conda run -n ORCJAX python -B -m research.compact_physics.checks.readback_ecograd_20261227 $root
```

[回读脚本](checks/readback_ecograd_20261227.py) 从 SHA-256 钉住的日量、半小时记录与单步包复算表格，逐字节核对 `outputs/research/compact-physics/20261227-ecograd/tables`。用 `--export <新目录>` 可写新副本。D7 的复核读取已核验摘要的报告中的原批次指纹、用途预算、带符号碳账和教师替换敏感性。需要重新读取原缓存时单独执行 `eco_handoff`。历史零改动、年包、配置和开关证据按各级摘要回读。已有结果的 SHA-256 不授予新站或新用途资格。

| 复算表 | 使用方法 |
|---|---|
| `frozen`、`scores`、`onsets` | 冻结四方向原门限复核，各引擎自己的 JVP、左差、右差、中心差与按原阈值归一后的误差。只有 `sweep` 是原冷启动前缀。每日首超、任意前缀首超和首次绝差 > 0.001 仅定位时间 |
| `day_scores` | 关键日期的当日日量、正负扰动、左右斜率、中心差与 JVP。原冷起、首日末重启和次年重启均沿用从 1961 年开始的日序，不把当天通量混入窗口平均 |
| `decisions` | 原参实际活动数与检查元素数。多层限制类别按非零计数，取值的改变另由逐侧比较核验 |
| `paired`、`daily` | 相同窗口的两组独立重启，先比较各自差分，再报跨引擎的轨迹与响应差。跨列最大值用于查找位置，各指标单位沿用协议 |
| `controls`、`inlets`、`switches` | 加观测前后差异、三类单日入口和实测发生变化的查表索引。索引从 1 起，源步为全程时钟。查表行的 `now`、`next` 为该侧相对原参的当步、下一步绝差，矢量取最大 |
| `carry`、`transfer` | 141 累计第 389 日起的每侧一阶余量，以及植株、环境与参数对日量导数差的局部传递。1–28 日均通量包含首日零通量 |
| `intervals`、`feedback`、`source_times`、`exchange`、`evaporation` | 日内误差分解、各出口状态分量、发生时次和接收时次分开、地表交换局部检查及裸土蒸发诊断 |
| `tile_events`、`tile_comparison` | 同一重启窗口内，各自对原参比较后的实际水力系数分档变化，以及两引擎半小时场逐元素对照。humrel 在这里取步末值，下一步才参与光合 |
| `event_controls` | 事件当天的中心差。`observation_shift` 为有采集减无采集对照，`window_shift` 为无采集对照减原窗。249 的截短窗若与原窗前缀逐位相同，就直接用原窗作对照，此时不区分两种效应。是否另跑同长对照见 `controls.same_shape_recheck`。导数检验仍只用原窗无采集的 JVP 与差分 |
| `resources` | 成功尝试进程时钟、墙钟、峰值工作集。建图和执行为其中的分项，编译缓存可能命中，不能据此比较生产速度 |

## 只读提取第三方对照

在已按上面命令复核的本机资料上，可以直接挑一组相同时钟的物理响应。下面的例子使用 141 第 366 日末固定入口，扰动维持呼吸斜率，对照第 390 日 GPP。每个引擎须独立生成自己的入口，始终使用同一模型传播。表中 `first_day` 是施加倍率后的第一日。各日量的倍率分母均为无量纲 h，不能再除一次原参数。若对物理值 p 求导，需以 `dY/dq = p₀ × dY/dp` 转换到本表的口径。

```python
import csv
from pathlib import Path

tables = Path("E:/ORCHIDEE-MAN-JAX/outputs/research/compact-physics/20261227-ecograd/tables")
with (tables / "day_scores.tsv").open(encoding="utf8", newline="") as f:
    rows = [r for r in csv.DictReader(f, delimiter="\t")
            if r["site"] == "141" and r["parameter"] == "MAINT_RESP_SLOPE_C"
            and (r["first_day"], r["day"], r["goal"]) == ("367", "390", "GPP")
            and float(r["h"]) == 1e-6]
assert sorted(r["mode"] for r in rows) == ["january", "reference"]
for r in rows:
    print(*(r[k] for k in ("mode", "jvp", "left", "right", "central", "scaled")))
```

`sweep` 是统一 Compact 从建群前冷起。`local` 与 `native` 是 Compact 与完整 JAX 从第 1 日末重启，`january` 与 `reference` 为对应两版从第 366 日末重启。换成 `scores.tsv` 与 `last_day` 可取整窗通量均值与末日库存。只有协议中的 141.0-075.0 和 249.0-113.0 使用三位站号缩写。后续加入同前缀站时应改用全名。

## 需要重新跑物理时

使用独立检出和新批次，避免覆盖既有输出。不能在其他线程任务上改环境或缓存。复用本机可信的 D6 `expand_837c9fb5`、D5 `multisoil_631620da`、D7 `joint_ac0e292d`、Compact `20261226-unified` 和这些报告明确引用的站点、年包、驱动及论文参考。检查点只从核验过摘要的可信来源读取。多分支检出共用原数据，重启绑定原绝对路径。完整 JAX 的 141 首个 JVP 大图单进程峰值约 10 GiB，建议预留充足的系统提交额度与物理内存。以下各命令按需串行运行。记录的 CPU 20 是本机逻辑处理器编号。开始前核对解释器、包路径与 [协议](ECO_CASES.json) 的版本和环境，保持 XLA_FLAGS 未设置。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$dest = "$root/outputs/research/compact-physics/replay-ecograd-$([guid]::NewGuid().ToString('N'))"
$tmp = Join-Path $env:TEMP "orc-eco-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $tmp -ErrorAction Stop | Out-Null
$env:TEMP = $env:TMP = $tmp
$env:JAX_COMPILATION_CACHE_DIR = "$tmp/compile"
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:PJRT_NPROC = '1'
$env:PYTHONUTF8 = $env:PYTHONDONTWRITEBYTECODE = $env:JAX_ENABLE_X64 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:ORCHIDEE_REPO_ROOT = $root
$env:ORCHIDEE_DATA_ROOT = "$root/data"
$env:ORCHIDEE_OUTPUT_ROOT = "$tmp/outputs"
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'expand_837c9fb5'
function Invoke-EcoTrial($module, $name, $site, $parent, $flag = '--candidate') {
    $params = @('--root', $root, '--output', "$dest/$name", '--cache', "$tmp/compile", '--cpu', '20')
    if ($site) { $params += @('--case', $site) }
    if ($parent) {
        $hash = (Get-Content -LiteralPath "$dest/$parent/complete.json" -Raw | ConvertFrom-Json).report
        $params += @($flag, $parent, $hash)
    }
    conda run --no-capture-output -n ORCJAX python -B -u -m "research.compact_physics.eco_$module" @params
    if ($LASTEXITCODE) { throw $name }
}
# D7 缓存仅为独立复核，不是物理试验的输入
Invoke-EcoTrial handoff d7-02
foreach ($site in '141.0-075.0','249.0-113.0') {
    $code = $site.Substring(0,3)
    Invoke-EcoTrial sweep "sweep-$code-01" $site
    Invoke-EcoTrial trace "trace-$code-01" $site "sweep-$code-01"
    foreach ($job in 'chain','probes') {
        Invoke-EcoTrial $job "$job-$code-01" $site "trace-$code-01"
    }
    Invoke-EcoTrial local "local-$code-01" $site
    Invoke-EcoTrial native "native-$code-01" $site
}
$site = '141.0-075.0'
Invoke-EcoTrial round round-141-01 $site trace-141-01
Invoke-EcoTrial gain gain-141-01 $site round-141-01
Invoke-EcoTrial bare bare-141-01 $site gain-141-01
Invoke-EcoTrial local january-141-01 $site trace-141-01 '--restart-trace'
Invoke-EcoTrial native reference-141-01 $site trace-141-01 '--restart-trace'
Invoke-EcoTrial parent mirror-141-01 $site january-141-01
Invoke-EcoTrial parent parent-141-01 $site reference-141-01
$site = '249.0-113.0'
Invoke-EcoTrial parent mirror-249-01 $site local-249-01
Invoke-EcoTrial parent parent-249-01 $site native-249-01
```

两次 141 局部试验均为 27 日，第二次固定 1962 年首日末的入口状态（时钟 17568），覆盖累计第 367–393 日。完整 JAX 复用自身 1961 年末源时钟绑定和 1962 年首日末检查点，Compact 读取自身原参冷起轨迹的第 366 个日末。参数仅在这个窗口内改变。249 的局部试验为 1961 第 2–365 日，分档观察只取第 2–89 日。

`eco_parent` 只做前向观察，沿用所给父报告的引擎和时钟。原参及两档的两侧共五个独立起点分别重复。完整模型每步按先后次序采集 HYDROL 的第 4 土块与驱动端返回的源时钟，逐层校验步末含水量相同。两版均检查半小时 GPP 的和等于日量。对照父报告的未采集日量，截短窗口若与原前缀有差异，增加等长不开采集的控制运行。时次和层号从 1 计。只把实际查表结果用作跳档证据，分档位置的一阶外推只对首次跳档前的局部分析有意义。

裸土蒸发的独立复算只用保存的正常和辅助求解结果。先转成精确分数重算相邻土层的线性积分，再比较储水量差。它没有用算出的高精度值替代轨迹中任何状态。`evaporation` 的 `original_gap` 是两侧未除以 2h 的局部余量。`gpp_via_aggregation` 和 `gpp_via_layer_residual` 均已除以 2h。上边界通量和水量预算的闭合对照必须同时看 `mask.retry`、`mask.ice`、`mask.under` 和截断标志。

按已封存的实际调用重建时，从 `run.json` 取 `commit`、`command`、`status` 和 `sources`。阶段性新脚本可能早于提交，按 `source-by-sha256/<摘要>/<文件名>` 还原到独立的同版源码副本，并逐项核对。新路径、时间和工具版本会改变报告摘要。表中各次运行以自己的提交和源码清单为准。保留失败尝试，不在原目录内重试。
