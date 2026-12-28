# D10 训练与复核入口

[训练登记](FORGE_PROTOCOL.md) · [补充核验](FORGE_CHECKS.md) · [制数接口](FORGE_TEACHER.md) · [D9 依赖及恢复](ATLAS_REPLAY.md)

本次工作树为 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支 `research/efficient-differentiable-hybrid`。只使用本机 Windows 的 ORCJAX 和已安装的 WSL Ubuntu-22.04 GPU 环境。保留 E 盘 D9 及其引用的历史输入。实验独立写入 E 盘的 `outputs/research/monthly_coarse_graining/forge_6cba639e`。下文的站年均为 365 日。

## 只读检查与重算

在上述 C 盘检出根目录运行。Windows 使用一颗逻辑 CPU 的进程亲和性，固定单线程数学库。`ORCHIDEE_HYBRID_CAMPAIGN` 仅用来打开 D9 读取器，D10 写入位置由 `forge_pool.OUT` 单独指定。目录名和所有输入摘要随交付保留。

```powershell
$project = 'E:/ORCHIDEE-MAN-JAX'
$evidence = "$project/outputs/research/monthly_coarse_graining/forge_6cba639e"
$env:ORCHIDEE_REPO_ROOT = $project
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'atlas_f5e254c1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:JAX_COMPILATION_CACHE_DIR = "$PWD/tmp/forge-verify/cache"
$mod = 'research.monthly_coarse_graining'
$dataset = 'c6150abfb27594248c306f55ac1171d746553644a6e30ffab0bfd74dd5dc19ac'
$initial = '15b665a899e5a3f4d7ee60a44268554d4432f2c9bf9522af3183440134f286d2'
git rev-parse --show-toplevel HEAD HEAD:jax_orchidee
conda run -n ORCJAX python -B -c "import sys,jax_orchidee; print(sys.executable, jax_orchidee.__file__)"
conda run -n ORCJAX python -B -m "$mod.forge_summary" --root $project --dataset $dataset --initial $initial --output tmp/forge-verify/recount
```

重算入口会核对 363 个训练身份、批次链、网络和 Adam 的文件摘要、站次与日数、两个网络的共同训练顺序、两个评价端点的逐日结果和 D9 开发参照。另对 CPU 和 GPU 更新后的向量重算误差。只在一个新的本机目录写出小表，可比对 `run.json` 与归档清单。图表不作为模型证据的输入。入口无需启动 GPU 或重新训练。

只拿到代码时，以下命令分别核对 Git 中的交付表并打印 15 项机器可读监督规格。打印规格无需本地数据。

```powershell
conda run -n ORCJAX python -B -m "$mod.forge_release" check
conda run -n ORCJAX python -B -m "$mod.forge_schema" --root . --describe
```

[forge_schema.validate_block](forge_schema.py) 可在新版教师转换为相同单位和时点后，逐块检查名称、形状、精度、有限值、首入口和跨日接续，返回下一块需要的两个入口。数据维护者仍要单独保证时钟、实际物理版本、参数、守恒及初态正确。`forge_schema --root $project --cpus 19 --dataset $dataset` 已在训练站 305.0-097.0 回读 10 个原始五年块并与完整训练张量逐块匹配，核实了 1995 年末时钟 613,200、2010 年末 876,000、六列碳量顺序及交换量跨块衔接。十块均有半小时 `transpir` 等七项诊断。这个抽查未核实其他站的额外字段。

## 新实验如何重放

以下为已用命令模板。旧实验已经签收，禁止清空重跑。复验时给空白输出树挂接同一只读输入，或用新的实验名在单独检出中登记，使用复验写出的新摘要。数据签收含机器、时间及路径，重放时应比较实际输入、归一化、初值、预测和更新向量。

1. `forge_prepare --root $project --cache tmp/forge_6cba639e/cache --cpu 14` 从 D9 第七轮逐站读 1961–2010。按站核实原索引和联合训练张量。按 P 的洗牌顺序流式计算尺度，保留双精度均值、标准差、精确顺序和哈希。两年短窗缓存含冷起、驱动和目标，条件及联合入口都与全记录前缀逐张量比对。P、F 仍由 D9 提供全 50 年。没有从 730 日短窗推导后续历史，也没有生成新教师。
2. `forge_start --root $project --cpus 14` 写共同初库。P 每个网络从对应初值起跑。J 的正式初值为同网络 P 最后一批的权重，J 的初库仅用于设备基准与零改动检查。`forge_controls --root $project --cpus 12 --attempt 1` 和 `forge_validate --root $project --cpus 12 --initial $initial --attempt 1` 核实原入口、坏输入拒绝、非首年衔接、零残差与原评分。所有 Python 模块均用 `conda run --no-capture-output -n ORCJAX python -B -u -m` 加完整模块名启动。
3. 对 `m96` 与 `intraday` 分别执行以下阶段。P 与 J 每阶段每站仅遍历一次。只使用阶段末步，不按开发表现选择。有监督的 J、F 会在损失里使用对应时点目标，模型在推演中只能读取气象、站点固定属性、物理参数和自己的历史。J 的训练时间只有 1961–62，P 的归一化和水热目标已用过全时段。
4. `forge_eval` 仅接收已完成整轮的 P、J 端点。每个开发站独立保留严格与带符号两个原入口、首次失败及日序列。`forge_score` 在四端点全部冻结后才与历史物理参照对齐。六站 `forge_process` 只检验训练站的水热过程及降精度敏感性。

```powershell
$arm = 'm96'   # 另一组为 intraday
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_train" --root $project --cpus 14 --dataset $dataset --arm $arm --stage P --initial $initial
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_eval" --root $project --cpus 12 --dataset $dataset --arm $arm --stage P
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_train" --root $project --cpus 14 --dataset $dataset --arm $arm --stage J
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_eval" --root $project --cpus 12 --dataset $dataset --arm $arm --stage J
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_train" --root $project --cpus 14 --dataset $dataset --arm $arm --stage F
# 两组完成后
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_score" --root $project --dataset $dataset
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_process" --root $project --cpus 14 --dataset $dataset --attempt 1
```

- `fit/<arm>/<stage>/batch-NNN/run.json` 含输入站序、样本时窗、分段、尝试、拒绝、成功更新、损失、计算时间、控制状态和前一批的摘要。`state.npz` 同时保存权重及 Adam。进程中断后运行同一命令，逐批复核顺序、上游、代码、参数树、Adam 步数和摘要后从上个完整批次恢复。当批从冷起重放，未签收目录不复用。只要存在拒绝，该批缺少有效起点的后续时窗都会列为未尝试。`progress.json` 仅供观察。
- P 每 73 天截断一次反传，段间接续根权、供水和网络记忆。每 365 天按 5 个等长段平均后更新一次，更新前生成的年末状态继续用作下一年初值。J 和 F 在 365 天截断，跨年继续用真实时钟、植被碳库、边界状态和记忆。除物理规则要求的元旦根权重置外不纠偏。一个更新间隔内权重固定，平均后再裁剪、更新。J、F 逐年损失取平均，没有跨年反传。F 只核验首批长程更新，`probe` 下的签收无法作为开发权重加载。
- [NeuralPOM 第 2.3 节](https://arxiv.org/html/2611.02460v1#S2.SS3) 和 [附录 B.5](https://arxiv.org/html/2611.02460v1#A2.SS5) 的可借鉴处是分阶段学习和分开设定前向、反传、更新间隔。本文保留每段内部所有日步的梯度并对多段求均值。论文长程阶段只在每日最后一次修正跟踪梯度。这里的年、73 日、批量、损失和 Adam 设置均为本研究的选择。

## 如何复用多轮训练入口

已执行的 D10 使用上面的冻结入口，每臂 P、J 各一整轮，F 只做首批。另有 [forge_epochs](forge_epochs.py) 供后续新实验复用。它读取同一训练池和共同初库，在与 D10 并列的 `forge-replay-<名称>` 里独立写入。当前版本只支持这版教师和这两种架构。换教师后必须重新建立输入、归一化和初库，不能把旧站点表当作新版本准入。

以下是未来命令的格式示例。**本轮未据此追加开发训练。** 这里的 2、1、1 分别给出 P、J、F 总轮数，两个网络共用一份计划。每次只执行该网络下一整轮或续完其中断的轮，完成计划后只复核。每阶段末轮为该阶段预定端点。

```powershell
conda run --no-capture-output -n ORCJAX python -B -u -m "$mod.forge_epochs" --root $project --cpus 14 --name example --arm m96 --epochs 2 1 1 --dataset $dataset --initial $initial
```

每轮重新按登记种子洗牌，每站从 1961 冷起。阶段内接续权重和 Adam，跨阶段只接续权重。新轮 F 按 90 个四站批和一个三站尾批执行全部 363 站。每批在 50 年末做一次更新。已签收批次逐个验证，不完整轮无法作为下一轮的父记录。训练和读取使用同一批处理内核。冻结的 D10 开发入口仅认原 D10 端点，后续新实验应另行绑定评价入口，不能覆盖或改指当前评价。多轮调度测试用小张量和真实 Adam 模拟中断、恢复及损坏拒绝。实物核查用两臂现有 P、J 批次及 F 探针，不能据此宣称已经完成整轮 F。

## 设备与耗时

每次设备微基准都从同一数值初库及空 Adam 进行一次真实更新，重复时丢弃上一次结果。两端签收须绑定同一数据、站序、时窗、归一化和源码。`bench` 的单段计时不计读取、打包、设备传输和编译，已等待梯度、检查及 Adam 完成。`interval` 的计时含打包、传输、连续状态、逐段反传及一次 Adam，读取另列。使用三次热跑的中位数，保留每次原值和向量。P 两年缓存加载时间仅用于设备测量，整轮 P 读取 50 年原件。不能给两者混加。

- `forge_bench` 用 `--initial $initial --stage P --arm m96 --batches 1 3 4 8 16 32 --name cpu-p02`，首年联合作业对应 `J / 1 3 4 8 / cpu-j02`，亲和 14。补充大批量 CPU 使用亲和 12。GPU 增加 `--control` 指向相应 CPU 记录。单独的进程记录单独的批量和显存池历史。
- `forge_accum` 加 `--initial $initial --stage P --name cpu-P-1` 或相应 J 记录。`forge_precision_bench` 加 `--initial $initial --batch 8 --control cpu-p02 --name cpu-8-1` 或 32 站。GPU 使用 `gpu-p02` 作为双精度镜像参照。CPU 对照亲和 12，其他后端设置与训练相同。
- WSL 从同一 C 盘检出 `/mnt/c/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX` 运行，用 `/mnt/e/ORCHIDEE-MAN-JAX/runtime/envs/hybrid-gpu-wsl/bin/conda run -p /mnt/e/ORCHIDEE-MAN-JAX/runtime/envs/hybrid-gpu-wsl --no-capture-output python -B -u -m`。项目根目录设为 `/mnt/e/ORCHIDEE-MAN-JAX`，`ORCHIDEE_BENCH_GIT` 由 Windows 侧检出版本传入。`--platform gpu --cpus 16 18 20 22`，设置 `JAX_PLATFORMS=cuda`、`CUDA_VISIBLE_DEVICES=0`、`PJRT_NPROC=1`、`JAX_ENABLE_X64=1`、`XLA_PYTHON_CLIENT_PREALLOCATE=false` 和单线程数学库。`XLA_CLIENT_MEM_FRACTION` 依作业在 0.20–0.25。临时编译和 JAX 缓存均为本次专用。运行命令、库版本、显存初末状态和资源上限在每个原始记录的 `runtime` 字段中。
- 两个系统的 OS、驱动、缓存与主机调度不同。GPU 峰值按 JAX 进程的活动内存和已申请池分别统计，后测形状继承进程高水位。另有驱动、显示和其他进程占用。CPU 是一核实际耗时。并行站数决定一次求值给几个站算梯度，累积段数决定一份权重走多远再更新。改变站批会改变总更新次数。
- 同平台补充检查仍用 WSL 环境，设置 `JAX_PLATFORMS=cpu`，不显示 GPU，`forge_bench --platform cpu --cpus 20 --stage P --arm m96 --batches 8 32 --name wsl-p02 --control cpu-p02` 另附相同根路径和初始摘要。`forge_timing` 同时核对 Windows 单核、WSL 单虚拟 CPU 及 GPU 的输入和更新后向量。权重更新相对差按两套更新后权重的差向量二范数除以双精度实际更新量的二范数计算。

## 存档及恢复

NAS 新批次为 `N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-forge-6cba639e`。`forge_archive` 逐包做双端摘要和逐成员解压回读。`prefix` 三包各 121 个站，原件和全 50 年训练依赖沿用历史 D9 链。`close --root $project` 对当前本机和 N 盘重复核查。`restore` 使用压缩包旁的 JSON 收据、交付清单中的收据摘要和新建的空闲路径。不要写入现有目录。恢复某站短窗只需该站所在的前缀包。恢复推演端点还需要数据尺度、上游签收与对应训练链，单独网络数组不等同于整套可续训状态。

恢复抽检选前缀包 `prefix-3` 中的 `prefix/305.0-097.0.npz` 和 `fit` 包中 `fit/m96/J/batch-091`、`fit/intraday/J/batch-091`。在不同新路径恢复前缀和检查点后，用 `forge_release recovery --root $project --dataset $dataset --cpus 19 --prefix-root <前缀恢复根目录> --fit-root <状态恢复根目录>` 核对实际条件、联合训练张量、权重、Adam 状态和步数。该命令用于首次签收恢复证据，避免重复写入。

绘图使用 ORCJAX 与 Python，设置 `PYTHONPATH` 指向 nature-figure 的 `scripts`。`forge_figure --root $project --summary <tables 摘要> --output <新目录>` 读取已签收的表。`forge_release export --root $project --summary <tables 摘要> --figures <figures 摘要> --output <新目录>` 会再次核实本机原件、归档覆盖、NAS 数据包和图表后导出 Git 小表。对应的两个摘要在 `FORGE_MANIFEST.json` 的 `pins` 内。测试时请显式提供未占用的目的目录。

交付分阶段提交。首批程序的 `runtime.git` 可能为写入时的父提交。以签收的实际文件 SHA256 为准，对应源码见 `ff35df03`（数据）、`e6c4439c`（方法与检查）、`106648b2`（共同初库与批训练）、`e6322f12`（开发入口与指标）、`9f2523fa`（归档）、`a034d046`（精度与过程）、`ad2d188c`（完整更新计时）、`2d8587e5`（多轮入口、恢复实测时的版本）。数据签收后一次性写入脚本仅做格式整理，重放旧写入过程用原签收版本，读取器另行逐项复核实际提供输入的源码。

打包阶段仅在 Git 小表用 `""` 显式表示末列为空，避免版本管理工具删除末尾制表符。原始表不变。按制表符和标准 CSV 引号规则回读，逐行逐列核对一致后才签收。`FORGE_MANIFEST.json` 的 `original_tables` 记录 E 盘原表的摘要，`tables` 记录 Git 副本。F 阶段没有进入首批的 359 站为空，不能当成训练失败或观测值为零。
