# D3　数据、训练与自主推演的复算方法

[教师登记](TEACHER_BULK_PROTOCOL.md) · [训练规则](LARGE_FIT_PROTOCOL.md) · [评分细则](LARGE_EVAL_METHOD.md) · [结构与论文](TEACHER50_NETWORK.md) · [独立运行](LARGE_RUNTIME.md) · [计时](LARGE_COST_RESULTS.md)

## 运行身份和原始输入

研究分支为 `research/efficient-differentiable-hybrid`。D3 从 `f660541f` 的[两站试点](TEACHER50_RESULTS.md)继续。物理代码树为 `6219279e75803ed1d36847771e56e18689a55001`，与 CPU 交付 `055207b5` 相同。核准范围、Fortran 文件和过程出处沿用[冷初态和日历](BRIDGE_COLD1961_METHOD.md)、[建群和损失](BRIDGE_ORIGIN_METHOD.md)、[试点方法](TEACHER50_METHOD.md)与[参数来源](TEACHER50_PARAMETERS.md)。D3 没有改动原物理包。

本机 Windows x64，Intel Core i7-13700，已有 ORCJAX，Python 3.11.15、JAX/jaxlib 0.10.1、NumPy 2.4.6、Optax 0.2.8。研究作业单进程单逻辑核、CPU 双精度。各进程的具体命令、提交、源码和输入摘要、核号、时间与峰值在各自目录的 `inputs.json`、`run.json` 或 `failure.json`。批队列另存 `events.jsonl` 和子进程日志。时间按相应阶段统计，不把并发进程各自的墙钟时间相加当成等待时间。

- 训练前复用历史 `f898282a` 的通用合成运行检查。首次临时归档缺少一个接口清单，未进入真实模型。按原提交补齐依赖后通过，报告为 `runtime02/runtime.json`，另存来源和命令。运行检查与 021 实际站的[成本和梯度门槛](LARGE_COST_PROTOCOL.md)分开。
- 气象以原论文实际日历和六小时驱动为准。共用文件在 `files-01` 登记。对应的物理初态、输入、时钟和核验过程见 [teacher_bulk_inputs.py](teacher_bulk_inputs.py)。可复用的旧站仅复用校验过的外源气象。1961 从原时钟零和空碳库进入，禁止倒填 1962 末状态。四组新增单轴变化在最早积分前依[抽样设计](TEACHER_BULK_DESIGN.md)固定。
- 每个新站先核完整原物理驱动的第一日，再做没有训练标签的 50 年紧凑物理列对照，另从相同起点生成带标签的各配置。首日、33 项连续逐日原参输出和 54 个标签字段的证据作用不同。没有将原驱动对照扩大解释到完整五十年。保留每个不支持的配置和未能完成的候选站。
- 试点 021 和 281 的五个配置由原验收摘要直接纳入。101 是 D3 首个九配置检验。在 [teacher_bulk_batch.py](teacher_bulk_batch.py) 中，批内同时运行多个站点，先处理有额外配置的长任务，训练排序保持登记次序。后批要求前批各站已结束且无技术中断。每五年封存独立状态与标签，块头绑定站点、参数、前一块、源码、输入及日历。技术恢复需新目录，物理失败不能用恢复来跳过。
- 每次正式训练先在整批完成后生成一次独立发布收据。报表程序逐个核对各阶段、首日携带状态、物理门限、分块归档、标签、训练索引和读取结果。附加四配置与基础五配置分别整组验收。接受名单只依赖预先设定的物理和技术门槛。通过的短站在 1966 年处独立截断，训练读取不能打开含 1967–1970 的完整块。

## 四种模型改了什么

沿用[原过程与混合过程对照图](HYBRID_ARCHITECTURE.md)的分工。D3 也计算首日建群，改用 1961 起点和下列四套水热网络。旧图中的 1963 重启和六年训练设置只适用于旧试验。

| 网络 | 日内宽度 | 跨日状态 | 天气编码 | 初始映射 | 日记忆更新 | 日内解码 | 日末辅助 | 总参数 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| M48 | 24 | 48 维门控 | 5,115 | 2,304 | 22,032 | 4,522 | 539 | 34,512 |
| M96 | 24 | 96 维门控 | 5,115 | 4,608 | 57,888 | 6,826 | 1,067 | 75,504 |
| 加宽加深门控 | 64 | 160 维门控 | 34,115 | 7,680 | 184,800 | 33,058 | 1,771 | 261,424 |
| 多任务 LSTM | 64 | 两层各 112 维隐状态及 112 维细胞状态 | 34,115 | 21,504 | 251,328 | 35,234 | 1,243 | 343,424 |

表中五部分按 [large_boundary.initialize](large_boundary.py) 的实际数组元素计数，含偏置，不含归一化常数和四个待估生态参数。M96 只改变跨日宽度。加宽加深门控同时增加两类宽度和一层残差解码。LSTM 每天更新两层记忆，并把 11 层湿度诊断、地表比湿、11 层土温分成三个预测分支。后两组各自同时改变多项设计，单次比较无法分离每一项的贡献。

从[日内编码](daily_boundary.py)到[自主推演](large_model.py)可以沿下面三步复核。

1. 各站共用一套权重，不输入站号。当天 48 × 13 个气象和时钟输入经四层滞后映射和三组时间权重汇聚。日初有 8 个冠层和环境量、11 个根权及其非零标志和上一步供水。仅起点从 47 个物理初值初始化记忆。
2. 记忆每天更新一次。解码同时估计当天 48 个时段的水热条件。每时段输出 22 个数表示 11 层湿度是否为零及非零时的大小，另给一个比湿修正和 11 个土温。日末 11 层含水量仅作辅助监督。根系沿 48 个时段逐步更新供水。光合读上一时段的供水与比湿，跨日首步使用上一天末值。混合模型没有逐时段将真实蒸腾耗水反馈给当天剩余时段的水热预测。
3. 显式光合、呼吸和植被碳过程推进日碳库，所得冠层和根系状态影响后续预测。四个生态参数保留原量纲进入物理过程。改变参数后从头重新推演，网络通过实际冠层等输入接收影响。水量和能量没有整套原方程的闭合保证。需要用未入训的参数变化专门检查水热误差会不会导致误调。

## 学习过程

[预备步骤](large_run.py)在正式更新前核对训练名单和全部拟入训样本。[快速读取](large_data.py)验证整块摘要，只解压需要的字段。与原完整读取逐数组严格比较后才能复用。归一化在每站每配置内按时间取矩，再按同站配置等权、各站等权合并。气象、地表比湿差和温度分别处理。训练归一化只看已准入的早期窗口。

1. 根据同一[确定性顺序](large_schedule.py)，每轮各站各更新一次，每站按无放回方式轮换配置。每种结构从头初始化，在各批最终归一化下重做两年正反向和中央差分核验，丢弃测试更新。保留 [M48、M96 原路径及新增网络](large_boundary.py)。网络负责日内气象编码和水热边界估计，每日递推自身记忆，显式计算根权、供水、C3 光合、呼吸、建群和活体碳过程。没有把六小时驱动当成训练递推步长。
2. 条件训练 18 轮。教师给晨间冠层，跨日网络记忆和根权独立推进。十项水热与根系目标来自 [rooted_boundary.losses](rooted_boundary.py)，包括供水激活、分层湿润判别、供水、生长水分因子、地表比湿、温度和湿度剖面、湿层湿度、日末水量和根权。该阶段损失为十项均值。
3. 联合训练 9 轮。自主推演只接收站点、原始初态、建群输入、气象和该配置的四个实际参数。目标数组只参与损失和检查。按[原始损失](projection_fit.py)在十项均值上加五项碳误差均值，五项是日、月、年通量和每日、年末两库。详见 [daily_joint.carbon_terms](daily_joint.py) 和 [large_loss.py](large_loss.py)。所有权重参与反传。每次反传覆盖完整 35 年或 6 年，其中的日内计算和跨年递推均保留。前向允许带符号的负日 GPP 按[既定方法](negative_gpp.py)扣减。训练过程中保存每日碳收支最大误差和负日数。
4. [训练器](large_fit.py)采用 Adam，条件与联合阶段学习率为 0.002、0.00025。全局梯度范数上限为 1。阶段衔接严格继承条件末步网络，重置 Adam。每个阶段保存第零步、第一步、每 24 步、每轮末和最后一步。只读[训练复核](large_training_report.py)从固定末步反查前序，重建每次采样、损失组合、全部历史和检查点摘要，核随机初值与 Adam 重置。条件和联合损失定义不同，轮间样本配置也不同，损失曲线不能替代后期自由推演证据。

## 评价、重放和恢复

- [评价入口](large_eval.py)只取联合末步。每套都在相同的累计三批准入站上使用严格与有符号入口分别跑满 18,250 日。[独立检查](large_eval_report.py)从日记录重算年值和参数扰动评分。两套训练集和四套架构的比较规则见[细则](LARGE_EVAL_METHOD.md)。没有使用独立空间、时空联合、确认和原跨站开发数据。此处的时间外推比较用于研发。
- [运行包](large_export.py)另存模型和输入。端到端核验在新进程执行公开命令行，仅对原项目数据路径的 Python 文件打开操作登记，核对实际读取为两个包的七个文件。另把 021 的 18,250 日六量、光合零值掩膜、投影及四轴导数与独立评价和计时逐项比较。该证据仅覆盖已检验的入口和场景。
- Git 仅保存代码、协议及紧凑清单。物理数据保留 `teacher50_e5c0e4eb`、`teacher_bulk_f660541f`，训练与评价保留 `large_f660541f`。物理和扰动复核仍需历次归档。独立推演只需模型与气象包及本研究工作树。不要靠清理旧试验目录来回收未知依赖。

在研究工作树根目录用以下通用环境。命令用于完成对应阶段后的只读复核。训练和批处理命令以各次程序的实际收据为准。加载已完成结果时不附加 `--create`。

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$m = 'research.monthly_coarse_graining'
$env:ORCHIDEE_REPO_ROOT = $root
$env:PYTHONUTF8 = $env:PYTHONDONTWRITEBYTECODE = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
conda run -n ORCJAX python -B -m "$m.teacher_bulk_report" --root "$root" --cohort P3 --cpu 18
conda run -n ORCJAX python -B -m "$m.teacher_bulk_tables" --root "$root" --cpu 18
conda run -n ORCJAX python -B -m "$m.large_cost_release" --root "$root" --cpu 18
conda run -n ORCJAX python -B -m "$m.large_results" --root "$root" --cpu 18
```

若某份拟合在登记条件下失败，需用 `--models` 明列完成的子集，另核失败证据。未跑完的架构保留缺失记录，不可以中间步骤代替。可用 [large_runtime_check.py](large_runtime_check.py) 的 `--compare` 复核已输出的独立重放结果。

## 提交前的联合回归

本机逻辑核 14，已有 ORCJAX 环境，在 `large_f660541f/checks-01` 的 `tests.txt` 中列出 40 份文件，覆盖四种网络、教师验收、冷启动、反传、独立运行和评估。运行耗时 638.29 秒，194 项全部通过，无跳过。运行日志为 `run.log`，JUnit 记录 `results.xml` 的 SHA-256 为 `c58a5cbe8e68e166e0572268039f2fbd4cfeef0111341400d044e14575b41c18`。该批未包含随后单测的制图文件。代码与运行正确性检查和实际拟合精度分开判定。

```powershell
$tests = Get-Content "$root/outputs/research/monthly_coarse_graining/large_f660541f/checks-01/tests.txt"
conda run --no-capture-output -n ORCJAX python -B -u -c "import psutil,pytest,sys;psutil.Process().cpu_affinity([14]);sys.exit(pytest.main(['--durations=10','-q','-o','cache_dir=tmp/teacher_bulk/regression-cache',*sys.argv[1:]]))" @tests
```
