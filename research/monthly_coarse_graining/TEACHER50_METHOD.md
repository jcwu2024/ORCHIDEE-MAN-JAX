# D2 的可复核流程

[预登记](TEACHER50_PROTOCOL.md) · [阶段结论](TEACHER50_RESULTS.md) · [数据标识](TEACHER50_MANIFEST.json) · [逐轨迹验收](TEACHER50_CHECKS.tsv) · [工作量](TEACHER50_COST.tsv)

## 物理来源与范围

工作树 `research/efficient-differentiable-hybrid`，起点 `e5c0e4eb31d627ee8cd70248791342624c5f02d1`，验收协议 `afb217ff`，生成器 `278329ee`，验收和读取 `291e74a9`。与交付提交 `055207b5` 相同的 `jax_orchidee` 树为 `6219279e75803ed1d36847771e56e18689a55001`。每个运行目录的 `run.json` 记录当时的提交、源码摘要、环境、命令与输入摘要，`complete.json` 记录运行报告的 SHA-256。[汇总清单](TEACHER50_MANIFEST.json)固定 13 份报告及各站验收摘要。物理源程序、时钟、首日建群、年界重置及碳收支的子程序和行号沿用[冷起点审计](BRIDGE_COLD1961_METHOD.md)、[原点训练审计](BRIDGE_ORIGIN_METHOD.md)和[参数来源](TEACHER50_PARAMETERS.md)。

本轮长序列用受限的紧凑物理列。限暖区、无雪、单一 PFT14、第四土块、USDA 质地 2、无水文潮汐、无动态植被，保留盐度和通气调控。两个站都在训练区，且此前有过 24 年五配置成功记录。它们足以核对两种气象路径，不能用来估计 84 站通过率。独立空间及联合留出未参与。

1. [原始输入](teacher50_source.py)从论文运行配置和静态场重建首日。每站与历史配置比对 3,266 个键，仅非激活的 `VEGETATION_FILE` 路径不同，`IMPOSE_VEG=y`。不读 1962 年末重启状态。时钟为 0，初始活体碳为 0，首日末建群一次，外源碳 366.4086546092327 g C/m² 单列。每年 365 日，每日 48 个半小时，50 年 18,250 日。每组参数从首日独立生效。
2. [气象与输入身份](teacher50_store.py)按字节核对共用的 50 个年气象文件，逐站只提取两个登记位置。六小时保留九个原量和两个观测高度，另存经原 DIM2 时钟处理的半小时驱动。021 重新构造的 136 个初始字段与既有冷起点逐值相等，随后复用同起点气象。281 从原始驱动重新生成 50 年，后 48 年的 16 个气象数组及年度元数据与旧记录一致。该比较只借用旧气象。
3. [生成与恢复](teacher50_run.py)每五年保存 54 个字段和 45 个数值状态字段，首块另存建群首日状态。校验文件及块内收支后整目录发布。块绑定配置、代码、参数、输入、前一块摘要和时钟。异常写入该次尝试的 `failure.json`，未发布块留在尝试目录。强制终止可能没有失败收据，缺少完成标记的结果不得直接使用。新进程逐块复核后只从下一块继续。021 原参按协议在 1970 年末结束第一次进程，第二次完成所有年份和其余配置。[连续重放](teacher50_replay.py)与分块结果的 54 个输出和 11 份状态逐位一致，共 30,372,884 个值。
4. [物理对照](teacher50_reference.py)和[独立读回](teacher50_accept.py)按协议核验。281 完整驱动首日编译时 XLA 提示代数化简迭代达到 50 轮，最终退出码为 0。十个量最大绝差 1.73×10⁻¹⁸，44 个携带字段的 443 个数中有 345 个浮点差异，最大差异占混合容差的 0.41%，无越界。首步 `step1.pkl` 只作为原始证据保留，报告脚本只读字节核哈希。完整驱动与紧凑列的对照限首日。两站 50 年逐日对照的参照均为不采集训练标签的紧凑物理列，021 使用已有同起点对照。
5. [训练读取](teacher50_data.py)必须给出外部固定的整个验收报告摘要。训练索引只列前七或八个完整块。父报告带有全程校验元数据，训练样本和归一化只读前段数值数组。[读回试验](teacher50_smoke.py)在 NumPy 文件入口检查允许列表和读取次数。两个站各自从 35 年和 40 年窗口打开的数组文件数分别为 90 和 102，均未打开后期数组。每站五配置共 50 个归一化数值与历史算法比较，最大绝差 5.14×10⁻⁹ 以内。另在禁止调用生成器源码摘要及重新绑定函数时读回，与以上结果一致。未启动训练或保存归一化权重。

## 只读复算和读取示例

在上述研究工作树根目录使用既有 ORCJAX 环境。机器为 Intel Core i7-13700，Windows x64，Python 3.11.15，JAX 和 jaxlib 0.10.1，NumPy 2.4.6，Optax 0.2.8。单进程绑一个逻辑核，双精度。原始文件与结果目录在 E 盘，缓存可删。以下命令只核对已发布资料，不执行物理积分。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$w = (Get-Location).Path
$m = 'research.monthly_coarse_graining'
$env:ORCHIDEE_REPO_ROOT = $root
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$pilot = "$root/outputs/research/monthly_coarse_graining/teacher50_e5c0e4eb"
conda run -n ORCJAX python -B -m "$m.teacher50_inventory" --root "$root"
conda run -n ORCJAX python -B -m "$m.teacher50_parameters" --root "$root"
conda run -n ORCJAX python -B -m "$m.teacher50_report" --pilot "$pilot"
```

[报告入口](teacher50_report.py)核对当时的生成代码、13 份报告、100 个块、初始场、驱动、对照文件、两种索引、总文件数及字节。只读复算应在同一版生成代码下进行。在新网络分支上读数据按下例固定验收摘要，改解码器不需要重新生成物理轨迹。

```python
from pathlib import Path
import json
from research.monthly_coarse_graining import teacher50_data as data

d = Path("research/monthly_coarse_graining")
release = json.loads((d / "TEACHER50_MANIFEST.json").read_bytes())
base = Path("E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/teacher50_e5c0e4eb")
site = "021.0-111.0"
p = base / site
record = data.TrainingSite(
    site, p / "input01", p / "labels01", p / "accept01",
    release["sites"][site]["accept"], last=1995, with_raw=False,
)
sample = record.example("base")
joint = sample.item("joint")
assert len(record.days.end_clock) == 12775
```

`record.fields(arm)` 返回 54 个过程字段及实际四参数，`with_raw=True` 可选读六小时气象。联合输入与目标分开，`sample.item("conditional")` 用于条件阶段。`data.normalize(examples, last=1995)` 可以按轨迹流式合并相同窗口的统计量，不应把不同年限拼到同一批做归一化。上述示例只展示读取。正式多站训练可按站等权，额外参数组合应在采样前另定权重。

## 生成命令记录

以下为首次试跑的参数和依赖顺序，便于在**新目录**复现，执行时有计算开销。实际收据在 `teacher50_e5c0e4eb`。下面改用单独目录名，输出不可覆盖。沿用上面的环境变量及工作树，缓存可另选任务专属路径。各站可以并行，021 的两次生成必须依次执行。一次性试验无需重跑。

```powershell
$y = "$root/outputs/research/monthly_coarse_graining/teacher50_reproduction_01"
if (Test-Path -LiteralPath $y) { throw 'Use a new directory' }
$id21 = '021.0-111.0'
$id28 = '281.0-103.0'
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_store" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 6 --output "$y/files01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_source" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 6 --output "$y/$id21/input01" --site $id21 --files "$y/files01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_source" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 2 --output "$y/$id28/input01" --site $id28 --files "$y/files01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_reference" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 10 --output "$y/$id28/native01" --site $id28
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_run" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 6 --output "$y/$id21/generate01" --site $id21 --inputs "$y/$id21/input01" --archive "$y/$id21/labels01" --pause
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_run" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 6 --output "$y/$id21/generate02" --site $id21 --inputs "$y/$id21/input01" --archive "$y/$id21/labels01" --resume
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_reference" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 10 --output "$y/$id28/physical01" --site $id28 --inputs "$y/$id28/input01" --native "$y/$id28/native01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_run" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 2 --output "$y/$id28/generate01" --site $id28 --inputs "$y/$id28/input01" --archive "$y/$id28/labels01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_replay" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 14 --output "$y/$id21/replay01" --site $id21 --inputs "$y/$id21/input01" --archive "$y/$id21/labels01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_accept" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 6 --output "$y/$id21/accept01" --site $id21 --inputs "$y/$id21/input01" --archive "$y/$id21/labels01" --comparison "$y/$id21/replay01" --attempts "$y/$id21/generate01" "$y/$id21/generate02"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_accept" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 2 --output "$y/$id28/accept01" --site $id28 --inputs "$y/$id28/input01" --archive "$y/$id28/labels01" --comparison "$y/$id28/physical01" --attempts "$y/$id28/generate01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_smoke" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 6 --output "$y/$id21/reader01" --site $id21 --inputs "$y/$id21/input01" --archive "$y/$id21/labels01" --accept "$y/$id21/accept01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
conda run --no-capture-output -n ORCJAX python -B -u -m "$m.teacher50_smoke" --root "$root" --cache "$w/tmp/teacher50/cache" --cpu 2 --output "$y/$id28/reader01" --site $id28 --inputs "$y/$id28/input01" --archive "$y/$id28/labels01" --accept "$y/$id28/accept01"
if ($LASTEXITCODE) { throw 'D2 step failed' }
```

原始报告与复现报告会因时间、路径及 Git 提交不同而有不同的摘要。复现须比较过程数值和控制结果，禁止替换已登记的验收摘要。13 份运行都以 0 退出。早期 6 年与 24 年教师记录从 1962 年末状态起步，仅能提供设计和比对依据，不能补入本版轨迹。

## 扩展工作边界

当前入口只允许两个登记站和五个参数配置。准备批量生产时应另建名单和运行目录。先确认三处历史长期失败和未有旧归档的站的准入路径，不能靠削弱物理检查扩大样本。输入端需要支持缺少旧气象后缀时直接生成并用原驱动核验。生成端已支持按合法前缀恢复，验收端目前只认可登记的中断次序，正式运行还应核验任意失败重试的前缀来源。在 Linux 上还要替换 Windows 峰值内存采样、验证路径和物理包身份。未启动这些批量改动。

检查覆盖本轮四个测试文件和十一个既有相关文件，89 项通过。工作树中的任务临时目录由 pytest、Ruff 或编译使用，不是训练数据依赖。
