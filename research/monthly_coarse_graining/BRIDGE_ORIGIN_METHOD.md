# D1 三站起点对照的复算说明

[事前登记](BRIDGE_ORIGIN_PROTOCOL.md)在第一次实际积分前提交于 `dbda4cd7`。教师与冷起点损失对应 `e7e73568`，数据、优化和计分对应 `7ec220a1`，推演、梯度与读回对应 `220ac728`。各次运行以收据中的源码摘要为准。部分门限检查及数据生成发生在相应脚本入 Git 之前，故收据中的 HEAD 可能早一个提交。主模型树为 `6219279e75803ed1d36847771e56e18689a55001`。没有修改已验收的物理代码。

## 比较的对象

只用 021.0-111.0、189.0-093.0、313.0-079.0 三个训练站。cold 表示从 1961 年首日建群开始训练，warm 表示从旧 C108 的 1962 年末重启训练。评估时每份权重分别在两种起点独立运行。同一行内只和同气象、同参数、同起点的紧凑物理列比较。使用紧凑物理参照的依据，以及先前完整驱动与紧凑列在 313 站出现的两个约 1.16×10⁻⁸ 通量差异，见[原始入口与逐项来源](BRIDGE_COLD1961_METHOD.md)和[既有结果](BRIDGE_COLD1961.md)。旧 B15 的 58 站权重用于标明既有性能，不能作为三站配对训练的一组。

1. 从空碳库和真实初始根权开始。首日首步沿用原时钟和风速处理，日末只建群一次。初始根权和按年重建的根权采用各自的检查精度。具体的 Fortran 过程、分支和对应行号见上述入口审计。本轮沿用 `bridge_cold_model.establish`，没有另写建群公式。逐日检查活体碳与 NPP，物理列另核土壤、冠层、蒸发和能量。网络输出是水热过程近似，不据此宣称水量或能量完全守恒。
2. [教师入口](bridge_origin_teacher.py)用[首日标签](bridge_origin_labels.py)同时核对 78 个首日输出和终态字段。其后由原 `daily_labels.simulate` 生成 364 日和逐个 365 日的连续块，跨块只传上一步状态。每站原参数前 9,125 日与此前独立 50 年模拟比较 33 个逐日字段。所有配置先核时钟、碳账和标签再写入，在新目录读回逐值核验。两项联合扰动单独做六年，不进训练。
3. [训练读取](bridge_origin_data.py)先按摘要检查旧 24 年归档并切出 23 年。两组完整气象在 1963–2010 年逐字段相等，元素级核对四参数及 ARJV。训练最后一日时钟为 438000。每组的归一化仅使用本组前三站五配置的初始六年。原参数及两个单独光合扰动、两个慢参数扰动的乘数见 [ARMS](daily_labels.py)。
4. 采用 34,512 参数的 M48，种子 43，日内宽度 24，日间记忆宽度 48。先在教师冠层下拟合水热和根权 20 轮，再从第 160 次更新的全部末步权重和原归一化开始，自主联合训练 10 轮。首年首次进入训练从真实根权开始，后续按年更新。联合训练只在损失端接触教师值。预测中没有重启、状态替换、教师冠层或真值水分输入。日内保留 48 个交换时段，显式碳库日递推，梯度贯穿全部年份。训练用已有符号日碳路径，严格入口和有符号入口分开评价。
5. 每轮三站五种配置均走一次，七个双样本批和一个单样本批。各阶段重新初始化 Adam，先平均梯度再按全局范数 1 裁剪，学习率分别为 0.002 和 0.00025。训练曲线按 15 条轨迹等权，不能将末尾单样本加倍。联合损失为五项碳损失均值加十项水热根系损失均值。两组联合训练共接触 3,750 和 3,450 个配置年。新组增加了两年数据，也换了初态、早年气象和归一化范围，这次无法单独归因。
6. [物理入参梯度与计时](bridge_origin_ad.py)只针对最终 cold 组的 021 站严格入口，正推包含天气编码和初始状态。复用 [B28 投影规则](BRIDGE_RUNTIME_PROTOCOL.md)，将 48 年延至 50 年。每年取月平均日 GPP、月平均日自养呼吸各 12 个及年末两种库存，合计 1,300 维。用同起点物理原参确定尺度，投影权重取 `linspace(0.5,1.5,1300)/(1300*σ)`。投影只用于训练结束后的计时核验。四轴正向导数与一次反向导数比较，允许绝差为 10⁻⁸ 乘以一加较大绝对值。各轴再对乘数 1 做 ±10⁻⁶、±10⁻² 的中心差分。报告按 σ 缩放后的向量相对二范数差和开关变化。首次调用及编译另计，热运行取后三次中位数。
7. [评分](bridge_origin_score.py)按预先固定的 1986–2010 年逐年末计算 AGB、BGB，GPP、NPP 为年度累加。误差方向为混合减物理。参数三选一只看 1961–1963 年的 78 个合成观测，选完回到对应物理轨迹，检查 1964–1966 年加权残差平方和的一半相对原参是否下降。shared 诊断把两模型起点残差设为同一个物理残差，保留各自对参数的响应。D 是六年内两种未入训联合扰动、六种输出相对原参的响应误差，分别按物理基准的尺度归一化后等权平均，详见 [shared_score](shared_score.py)。每站三配置中任一个严格失败即单列该站缺项，不替换。

## 运行和复核

沿用本机 Windows ORCJAX、Python 3.11、JAX 0.10.1、NumPy 2.4.6、Optax 0.2.8。单进程单逻辑核，双精度。先按项目历史门限，从日尺度提交 `f898282abb9b0b35f4e46b53bd6ecd5bacc94e7a` 的原文件在临时目录运行 `scripts/hpc/check_daily_training_runtime.py --backend cpu`。前两次缺少导入模块或配置，保留错误收据。第三次补齐同版本的 Python 文件和配置后通过。门限没有读取真实教师或做真实更新。[实际检查](bridge_origin_check.py)再用两年真实样本分别核两组两阶段的损失、正反向导数、中心差分和一次舍弃的 Adam 更新。

以研究工作树为当前目录。已有结果的摘要存于同目录结果清单。研究输入位于主仓库输出目录，`$root` 指向其根，`$x` 为 `$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/origin25`。以下为复算顺序。所有写入入口均要求目标目录不存在，已完成目录请只读。需要重做时用隔离的输出根，并保留原归档相对路径和既有门限收据。历史数据不随 Git 分发。

```powershell
$env:ORCHIDEE_REPO_ROOT = $root
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:PJRT_NPROC = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$cache = "$PWD/tmp/bridge_traces/cache"
$m = 'research.monthly_coarse_graining'
function Invoke-OriginStage([string]$stage, [int]$cpu, [string]$dest, [string[]]$options) {
    conda run --no-capture-output -n ORCJAX python -B -u -m "$m.bridge_origin_$stage" --root "$root" --cpu $cpu --cache "$cache" --output "$x/$dest" @options
    if ($LASTEXITCODE) { throw "D1 $stage failed" }
}
$sites = '021.0-111.0','189.0-093.0','313.0-079.0'
foreach ($site in $sites) {
    foreach ($kind in 'train','response') {
        Invoke-OriginStage teacher 6 "$($site.Substring(0,3))/${kind}01" @('--site',$site,'--kind',$kind)
    }
}
Invoke-OriginStage eval 14 control01 @('--group','control')
foreach ($g in 'cold','warm') {
    Invoke-OriginStage fit 6 "$g/check01" @('--group',$g,'--stage','check')
    Invoke-OriginStage fit 6 "$g/conditional01" @('--group',$g,'--stage','conditional','--previous',"$x/$g/check01")
    Invoke-OriginStage fit 6 "$g/joint01" @('--group',$g,'--stage','joint','--previous',"$x/$g/conditional01")
    Invoke-OriginStage eval 6 "$g/eval01" @('--group',$g,'--fit',"$x/$g/joint01",'--control',"$x/control01")
}
Invoke-OriginStage ad 10 ad01 @('--fit',"$x/cold/joint01",'--evaluation',"$x/cold/eval01")
Invoke-OriginStage report 18 report01 @()
```

实际独立进程可同时运行。以各自收据中的 CPU、命令、源码摘要和计时为准。成本表合计各阶段至程序写入统计时的进程 CPU，训练只统计到末步检查点，未含命令启动、最终重读、绘图、复核与旧物理参照生产。核时之和不能直接当作并发墙钟时间。

## 读取现有交付

在本机下列目录中，`$x/cold/joint01/weights-00080.npz` 与 `$x/warm/joint01/weights-00080.npz` 同时保存末步权重和各自的归一化参数。用 [fit.weights](bridge_origin_fit.py) 读取对应的训练文件夹，保留 `run.json` 和 `complete.json`。单独预测可将 `data.weather(root, ident, site, "cold")` 返回的首项作为 [forward](bridge_origin_eval.py) 的 `case`，四参数原值对应四个 1。用 `compact_run.compile_checked` 和 `compact_run.execute` 保留前向过程检查。推演只需要初值、站点、气象、参数和权重。这里使用的打包输入加载器仍依赖本地研究归档。

- [1961 年起训](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/origin25/cold/joint01) · [1963 年起训](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/origin25/warm/joint01) · [逐轴导数](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/origin25/ad01) · [原始汇总](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/origin25/report01)
- 复查时从原始逐日文件独立读取年末库存、用 `math.fsum` 汇总通量，逐项核对新推演和历史对照的全部 1,764 条模型站年。用独立的月份切片与代价算法复核 33 个可判选择及物理后窗，3 个缺项都来自对照组同一次严格扰动失败。原参数 50 年和六年轨迹的前六年另作一致性检查。原权重在新入口的 021 站 50 年重放与旧结果 27 个字段最大绝差为零。相关旧入口及本轮共 41 个测试通过。
- Git 版成本表去掉本机命令，缺少尾项的表调整列序，所有保留字段都和现场原表逐值核对。SVG 只清理行尾空白，验证路径指令、文本和图形结构不变。[绘图](bridge_origin_figure.py)使用 Python 和项目已有的字体、导出函数。将 nature-figure 的 `scripts` 目录加入 Python 搜索路径后可用 `--input "$x/report01" --output <新图目录> --audit`。图为三个预定站、一次训练种子的逐年实值，无跨种子误差条。六面板对齐、PDF 字号与碰撞检查通过。
