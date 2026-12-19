# 候选参数交付原模型前的补充统计

[预先约定的补充检验](TRANSFER_CHECK_PLAN.md) · [统计脚本](transfer_check.py)

该程序独立使用已有六年物理日表的前三年复算质量复核，同时原样保留原反演和物理回代结果。脚本没有求解或调用物理模型。由调用方另外进行真实三年计时和后 42 年复核。

## 决策规则

```python
from research.monthly_coarse_graining.transfer_check import decide

result = decide(base, candidate, observed, sigma)
```

四个输入都是 78 个实数值的一维向量，`base` 与 `candidate` 为原物理模型使用原参数和候选参数各自从同一初态运行三年的观测空间预报，`observed` 为求解器实际收到的观测，`sigma` 为该观测的名义尺度。输入必须有限且 `sigma` 各项为正。观测空间每年依原日历包含 12 个月日均 GPP、12 个月日均自养呼吸总量及年末 AGB、BGB。

返回 `S_base`、`S_candidate` 为两个逐项名义标准化残差的平方和（原联合损失的两倍）。`threshold` 固定为自由度 78 的卡方分布第 95 百分位 99.61692732428385。二者比较以及原配置 S 与阈值的比较用原 `shared_transfer.direction`，绝对和相对等价带均为 1e−10。两个必要条件为 `baseline_above_threshold` 和 `candidate_lower`，同时满足时 `accepted` 为 `true`。`reason` 为 `accepted`、`base_within_threshold` 或 `candidate_not_lower`。此纯函数只有四个输入，无内部估计、隐含参数或未来量。

## 原有证据复核

两个轮次的 CLI 独立接受各轮已完成的两个反演目录及相应已经写出的审计报告。首轮原审计 SHA-256 固定为 `1f6dad95c604642e5a2db0cd945d604548cb63cc3097345499940cb1ba65cdc0`。第二轮核对既有审计源码、选择、标签及输入库存身份、完成反演原合同和报告内原反演摘要。确认库存的完成签收、空间站的原序号和真实六年源钟均使用现有相应读取器核验。每个候选原物理回代的 NPZ 摘要和 2190 日源钟逐值核对，二轮额外核对 NPZ 内有效物理参数和四乘数；首轮回代只有 `obs` 与 `clock`，相应四乘数由已签收原反演和既有审计核验。原配置和真参数标签按各轮独立方案及物理参数校验。两方法同站同目标保存的观测和尺度必须一致。

每个成功目标只从原物理日表前三年投影出两组预报，再把它们和原反演保存的观测、尺度送入决策函数。生成决定后用预定真参数的干净真值核对该目标的原名义尺度、噪声种子和带噪观测、原物理联合损失与后三年碳量审计值。保留两套原始结果及决定后实际交付结果，拒绝时交付原配置四个乘数。原表记录的优化器实际调用及同步六年回代费用与审计数据核对。未成功、物理不可用或缺少目标均保留原目标身份，决定为 `null`。若有审计确认的失败优化器工作，仍计入已知实际费用。

## 输出

- `report.json` 保存每个 `methods.main.experiments`、`methods.metric.experiments` 的目标 `site`、`tag`、`arm`、`noise`、`status`、`decision`，及成功目标的 `parameters_base`、`parameters_original`、`parameters_selected` 和对应 `*_multipliers`。例如 `decision.accepted` 为 `false` 时，选择原配置；原物理回代曲线保留在 `original`。
- 每个成功目标的 `baseline`、`original`、`selected` 包含干净目标联合损失（前三年）、标准化 RMS、前三年和后三年的六量统计。`full_six_year` 保存对应完整六年累计通量、期末库存、日误差和零 GPP 判定。各量百分比原基准分母为零时为空。`parameter_error_*` 以原试验锁定真乘数计算有符号百分误差。
- `methods.*.groups` 分列全部、改变参数及不变对照，各自含 `all`、`noise.noise0`、`noise.noise1`。每个子组保留目标和站的分母、成功数和缺失数、采纳/拒绝/实际保持原参数数、决策理由以及三个版本的联合损失、绝对参数误差、后三年绝对百分误差和逐日 RMSE 分布，另报原始和复核后的改善/退化/持平数，以及被拒的原本有益解和被拦住的原本退化解。
- `paired.targets` 保留同站同目标的两方法状态、采纳、原始及复核后联合损失。`paired.stations` 分列站内改变及不变目标，并列无噪和加噪的共同成功分母和两方法共同目标上的站内中位数；`paired.equal_site_medians` 从完整共同站的中位数进行等权空间汇总，保留缺失和部分共同站数。同站多个目标分别计入目标统计，站间统计每站只取一个中位数。
- `methods.*.actual_original_cost` 保存原反演进程总时间、原准备及编译时间、原配置实际六年基准回代数及累计时间（每站已有记录计一次），以及全目标的优化、其包含的实际函数/JVP 评估、六年候选物理回代、已审计调用数和未核验调用/回代记录。优化和评估时间存在包含关系。完整保留这些实际六年费用，真实三年物理基准及候选检验时间由另外的同核实验报告。
- `complete.json` 记录 `report.json` 的 SHA-256 和轮次。

## 复现命令

在研究工作树、ORCJAX 中指定新输出目录。以下两条命令分别读取各轮独立完成的原表和审计。第二轮须待两种估计器完整终止且审计报告已写完才执行。

```powershell
$root='E:/ORCHIDEE-MAN-JAX'
$b="$root/outputs/research/monthly_coarse_graining"
$x="$b/shared_20261219"
$env:PJRT_NPROC='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.transfer_check --round first --panel "$b/compact_20261219/panel" --audit "$x/test_comparison/hybrid/report.json" --main "$x/test_inverse/roots_joint" --weighted "$x/supplement/metric" --output <新首轮输出目录> --cpu 18
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.transfer_check --round confirm --panel "$x/confirmation/panel" --audit "$x/confirmation/audit/report.json" --main "$x/confirmation/main" --weighted "$x/confirmation/metric" --output <新确认轮输出目录> --cpu 18
```

## 合成核验

八项合成测试覆盖固定卡方阈值、原数值等价带、候选虽超阈值但改善、异常输入、两轮真实回代 NPZ 字段差异、决定与干净真值评分的调用顺序、不变对照及缺失分母、拦下有益与退化解、配对站统计、篡改的科学分数及源钟、失败成本、原反演完成收据。ORCJAX、CPU18、单线程，pytest 八项通过，3.44 秒，峰值工作集 108.89 MiB，未加载 JAX。此次实现验证只使用合成数组和临时文件，未运行原物理模型或反演，也未读取第二轮数据。

## 实际三年费用核对

[计时程序](transfer_check_cost.py) 限定首轮事先选定的两个站、两个方向和两种噪声。每站一条原参数轨迹，两个估计器各四条候选轨迹，共 18 条。物理参数仅取自已封存的四乘数，原站初态和气象只取前 1095 日。逐条直接执行未学习的 `compact_model.integrate`，并保留 `compact_run.start`、原 checkify、`compact_run.audit` 和与六年存档同一前缀及 GPP 零日对照。前缀只在计算后用于检查。每个目标重做决定，与原统计脚本逐值核对。

```powershell
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.transfer_check_cost `
  --root "$root" --cache tmp/horizon_20261219/cache --panel "$b/compact_20261219/panel" `
  --audit "$x/test_comparison/hybrid/report.json" --check "$x/transfer_check/first" `
  --main "$x/test_inverse/roots_joint" --weighted "$x/supplement/metric" --cpu 6 `
  --output "$x/transfer_check/timed"
```

`sample` 是同步物理执行时间。另列各次建图、编译和缓存复用，`cpu_s` 与 `wall_s` 还包含准备及检查。以相同逻辑核测全部新三年调用。提议耗时用各自原始优化记录，普通版来自 CPU6，加权版来自 CPU10，不混称为同一核。单目标基准已备、同站四目标共享基准、逐目标计入基准三种核算均在 `totals`，最后一种为重复计费口径。六年科学验证费用不与前三年物理检验相加，内部评估费用已包含在优化器内。
