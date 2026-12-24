# 多土类首批对照的复核入口

[问题和结论](MULTISOIL_RESULTS.md) · [预登记](MULTISOIL_PROTOCOL.md) · [六种土的物理依据](MULTISOIL_PHYSICS.md) · [网络接口](MULTISOIL_NET.md) · [导数定义](MULTISOIL_GRAD.md) · [归档](MULTISOIL_BUNDLE.md)

## 数据身份

研究工作树为 `research/efficient-differentiable-hybrid`。以 `631620da86ce9f5815268d01675e321fd620b88f` 为起点，使用与 `055207b5` 相同的 `jax_orchidee` 树 `6219279e75803ed1d36847771e56e18689a55001`。新主线的后续工作未纳入本试验。研究树提供代码，E 盘项目根提供论文运行输入、气象和结果存放位置。配套证据如下。

- [逐步记录](MULTISOIL_RUNS.tsv)的 `receipt` 是对应 `sites/<站号>/<阶段>/run.json` 的 SHA-256。包括运行命令、源文件摘要、解释器、物理树、线程设置、核号、进程时间及实际读取的参数配置。`head_at_start` 是启动时的 HEAD，当时部分研究代码尚未提交。请按[源码清单](MULTISOIL_SOURCES.tsv)逐件回查，不能直接用启动提交代替。
- 每份计算收据内 `source` 字典逐件对应[源码清单](MULTISOIL_SOURCES.tsv)的 `source`、`revision` 和 `observed_sha256`。另查恢复监控脚本 `supervisor`。`as_committed` 用 Git 原始字节，`lf_to_crlf` 只将换行转换为 Windows 格式。`archive_panel.py` 和 `compact_audit.py` 属于后者。最早输入和跨年差分里用过 `ecd47e8e` 版 `compact_water.py` 或 `compact_model.py`。正式五组、直接导数及单列的 2 类绑定复算都保留各自脚本。完整 JAX 的物理树不变。
- [逐站摘要](MULTISOIL_PILOT.tsv)提供实际参数、ARJV、有效 deck 的摘要和九项土壤属性。[年度表](MULTISOIL_ANNUAL.tsv)中的 `native_year` 指向完整 JAX 对应年份的 `year.json`。该文件绑定逐年输入、时钟、首日和年末状态、十项逐日量。`link.json` 串接年度摘要。原始数据在 E 盘，成功批在 N 盘另有校验副本。
- 本机 Windows AMD64，i7-13700，ORCJAX Python 3.11.15、JAX/JAXLIB 0.10.1、NumPy 2.4.6，CPU float64，JIT 开启。单进程绑定一个逻辑核，多份重任务并发不超过两份。计时含各阶段记录到的编译和校验。脚本外排队、人工时间和中断损耗没有混入产能估算。

## 重新核表

在研究工作树的 PowerShell 下执行。以下只读取已验收或记录失败的六站试验，不会运行模型。选一个未使用的输出目录。本批的首份正式汇总目录为 `report-01`。复算结果的计时字段取自原始收据。设定的 262 GB 和 15 TB 仅用于固定预算情景。

~~~powershell
$repo = "E:/ORCHIDEE-MAN-JAX"
$run = "$repo/outputs/research/monthly_coarse_graining/multisoil_631620da"
$arc = "N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-multisoil-631620da"
$mod = "research.monthly_coarse_graining"
$dir = "$run/report-recheck"
$env:ORCHIDEE_REPO_ROOT = $repo
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:JAX_PLATFORMS = "cpu"
$env:JAX_ENABLE_X64 = "1"
$env:PJRT_NPROC = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = "1"
conda run -n ORCJAX python -B -c "import sys,jax_orchidee;print(sys.executable,jax_orchidee.__file__)"
conda run -n ORCJAX python -B -m "$mod.multisoil_results" --root $run --out $dir
conda run -n ORCJAX python -B -m "$mod.multisoil_provenance" --root $run --runs "$dir/MULTISOIL_RUNS.tsv" --out "$dir/MULTISOIL_SOURCES.tsv"
conda run -n ORCJAX python -B -m "$mod.multisoil_budget" --tables $dir --free-n 15000000000000 --out "$dir/MULTISOIL_BUDGET.json"
conda run -n ORCJAX python -B -m "$mod.multisoil_storage" --archive $arc --storage "$run/storage" --runs "$dir/MULTISOIL_RUNS.tsv" --deep --out "$dir/MULTISOIL_STORAGE.tsv"
~~~

[静态名册](MULTISOIL_ROSTER.md)和[参数方案](MULTISOIL_PARAMS_V2.md)另有独立重算命令。动态核表只调取已登记的站。`--deep` 会重新读完新归档的有效载荷。原历史归档未用作输入。

## 从原始输入到可训练的样本

完整命令、编号和临时缓存以各 `run.json` 的 `command` 为准。路径来自本机，不要把已有目录当作新目标。各步骤均要求独立目标。运行配置示例适用于新工作区的同一预登记站，不用于扩大名单。

1. `multisoil_input` 先回读论文原参数和全量有效配置，核实水热材料、驱动摘要、建群初值、首个时刻和 1961–2010 逐年时钟。`input-01` 包含初态、原始六小时量和插值后的半小时量。每年 365 日、每日 48 步，结束于 876,000。仅首日有建群碳转入。
2. `multisoil_physical` 生成无标签控制 `physical-02`。`multisoil_labels` 按 `params-final/core_plan.tsv` 给每站五条轨迹分别从原初态出发。传入 `--arms base` 加四个参数名及对应方向。`multisoil_control` 在原参上比较两种记录方式。2 类 021 使用 `labels-03/control-03`，其余使用 `labels-02/control-02`。正式版本固定 2 类的水力标量绑定，其他类按土图索引。旧 2 类索引版有 234 个标签或状态值绝差超过 1e-8，最大 1.002e-5，出现在截至 1980 年的 `gsmean`。保留初次结果，回归按[原有 D2](TEACHER50_STATIONS.tsv)的数值与位模式另核。
3. `multisoil_cache --packed` 按 `input/labels/control` 摘要写出静态包、两段气象和每条轨迹各两段的 15 个监督字段。每个 35 年前缀和 50 年全窗都与原五年分块生成的条件、联合样本逐值核对。按[批次台账](MULTISOIL_STORAGE.tsv)打包、校验、独立恢复，`multisoil_recover` 复查每臂的时钟、参数和守恒。压缩仅变更字节表示，保留 float64。
4. 同站另一条路径运行 `multisoil_native` 或 `multisoil_restart`，无网络权重，无紧凑列输入。首日用交付冷启动，翌年首日按交付接口接上自身状态，其余日为 13 段各 28 天。每个完整年份落盘并核验。`multisoil_pairs` 仅在两边计算完毕后检查配置、参数、驱动、时钟、首步 32 个和首日 44 个状态、各年首日 9 个状态、年末 44 个状态、每日 10 项碳量和 GPP 为零的日期。紧凑列的裸地蒸发 `AE` 按当日晨裸地面积换算到整格，仅在比较时映射。
5. 参数检查分别从时钟 0 和 48 开始，定义、阈值与方向见[导数说明](MULTISOIL_GRAD.md)。`multisoil_grad_native --days 364` 用原位 `native-01/1961` 的只读运行配置，源时钟包含其绑定。恢复站还要核对 `native-02/1961` 的年度摘要。`multisoil_localize` 和 `multisoil_roundoff` 只是诊断，分开存放。它们不修正自主主轨迹。
6. 各阶段名的选择由 [stages](multisoil_dossier.py) 显式定义。连续积分或恢复中若任一项指标不达标，以独立状态列记录。文件完整、物理自检通过、与完整 JAX 一致、梯度一致四者分别报告。

## 缓存的按需回读

`multisoil_stage_cache` 按已校验的索引直接定位选定成员，读取 `initial.npz`、相应年份的气象、参数臂及原始收据。取 1995 时不读 1996–2010 的数组。`metadata` 保存来源，`view.json` 只代表指定年窗与轨迹。每次调用 `load` 传入固定的站号、参数名、截止年与视图摘要。复核程序以原训练缓存为对照，分别验证历史前 35 年原参及全 50 年五臂，比较六小时气象、目标值、条件和联合样本的全部字段。不会训练网络。

~~~powershell
$site = "221.0-087.0"
$work = "$repo/tmp/multisoil-cache-631620da/recheck"
conda run -n ORCJAX python -B -m "$mod.multisoil_window_check" --root $run --archive $arc --work $work --out "$run/storage/recheck-$site.json" --site $site --cpu 18
~~~

`MULTISOIL_STORAGE.tsv` 中 `prefix_bytes` 和 `full_bytes` 是所读原始文件字节，不含另建的视图标记。`stage_s` 包含定位、复制、摘要和写回校验，`read_s` 为从本地解码为样本所用时间，后者不含与旧缓存比较。样本读取顺序会影响首次调用与缓存开销。

## 失败现场与重制条件

- 最初并发运行四个完整物理进程时出现 Windows 内存分配失败。1、3、4 类首个尝试各有未封存年份。随后按原地年包及摘要链恢复到新的 `native-02`，仅沿用已核验的 1961 和 1962，未完成的年度从上一个完整年重新计算。保留原始失败目录。核时对已继承年份仅计一次。监控脚本会等待可提交内存恢复。
- 1 类最早两次直接导数检查分别因重建目录改变时钟绑定和把日内盐度数组当标量而退出。按原路径加载已核实的首日运行配置并逐半小时核查盐度后完成。保留失败、不改物理和阈值。中途产生的 `pairs-03` 为短段核查或诊断，完整对照统一取 `pairs-02`。
- 物理树、论文配置、有效参数、建群和时钟、气象插值、土壤材料、植被或水热反馈有变化时，先检查输入及数值依赖。改变初态或前向结果的部分须从冷起点重制受影响的物理参照、标签和衍生缓存。若只改变网络或损失，优先复用匹配的物理轨迹。若新增训练目标，先检查已有原始标签，能重建的只重做缓存。仅改变反向导数仍需重新核对梯度与反演证据。正式训练前按来源与平台逐件确认，旧方法结果保留原版本身份。
