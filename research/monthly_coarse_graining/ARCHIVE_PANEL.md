# 固定空间面板的六年气象与数值运行包

## 选择、边界及准备目标

本流程只使用 C108 档案中原 1962 年末物理重启和对应物理运行参数、
源 DIM2 气象文件及有效的物理驱动配置。面板由
`panel/selection.json` 固定，经度/纬度名保留完整站点标识。
种子 20261219，56 个空间块分为训练 32、验证 8、测试 16，按冻结清单
的组内次序处理。清单 SHA-256
`9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1`。
原始 bundle 的建立与历史清单由独立的面板选择和 bundle 工序完成，
本流程只读取该证据。

每站从 1962 年末的源时钟 35040 出发，准备 1963–1968 年，
每年 365 天、每日 48 个原生半小时（2190 天 / 105120 步；末时钟 140160）。
完成的气象和初始状态数值包可直接交给
`compact_package.load(..., learned=False)` 供物理或日尺度模型后续运行。
输入准备过程不执行任何模拟轨迹，不接收日后教师状态或标签。

## 来源验证与优化

[archive_panel.py](archive_panel.py) 保留原有公开入口的物理判定逻辑：

1. 验证固定选择组的成员数、完整站名、次序及组间互斥，并在逐站处理时
   检查清单 SHA 保持不变。独立 bundle receipt 的完整站名、组别、选择
   SHA、actual manifest SHA、历史重启及原物理 deck 来源逐一核对。
   复核原参考 run.def 的 SHA、bundle 的参数值和 ARJV。
2. 原 [compact_driver.bundle_inputs](compact_driver.py) 检查物理源树、
   Python 包 SHA、当前配置与物理 run.def 的 SHA，恢复可信的原始
   年末 pickle 并验证 365 日年末时钟、driver handoff 无缺项及源时钟
   游标。物理 handoff 逻辑见
   `jax_orchidee/driver/orchestration.py:3209–3218`，
   原 `driver_year_handoff_state_gaps` 检查未改变。
3. 每站只调用一次 [delivery_capture.prepare](delivery_capture.py#L91)
   创建该站的有效初始 ctx 和逐参数读回。先以
   [compact_prepare.check_domain](compact_prepare.py)、
   [native_carbon_inputs.validate_deck 和 initial_state](native_carbon_inputs.py)
   验证全部原有物理分支，检查初始 PFT14、矿物 USDA texture 2、
   原生步长、雪/冻结、积水、潮汐模式、根深、截留、热、水、STOMATE 等配置
   与检查点条件。初始数值列仍直接通过原
   `compact_prepare.initialize(ctx, packet, start, salt, tide)` 创建，
   即该入口本身再次检查原有域条件和参数。
4. 六个年度 DIM2 原始 NetCDF 文件采取一次流式 SHA-256，同时记录绝对路径、
   文件大小、mtime、ctime、设备及文件标识；只要所有 stat 字段连续一致，
   各站共享同一原始文件指纹。每站年度开始和结束分别复核 stat，
   有效 cfg 指向的 forcing 文件必须与该年指定原文件一致。
   每年仍逐站重新读取原驱动的第一天，单独核对年度 CO₂、
   源时钟、所有 14 个第一日 forcing 字段 SHA。第一日原始数组在实际日序列中
   重用，相当于省去原入口首次场校验后又读取第一天的重复调用。
5. 每年使用 [compact_driver.rebind](compact_driver.py)
   建立原 DIM2 年度内存交接，覆盖每个站和每个年；
   `_paper_compiled_forcing_day` 原生驱动继续逐日生成半小时字段，
   见 `jax_orchidee/driver/orchestration.py:11670–11745`。
   不修改原插值、降水扩展、太阳几何和年内时间处理。
   每年校验气象合法性、有效 GCM drag 模式、静态盐度和 584 个潮汐值、
   `_validate_compiled_source_clock_series` 完整 365×48 源时钟与日历日期
   （`orchestration.py:3489–3536`），以及原
   [hybrid_run.check_year](hybrid_run.py) CO₂与年末时间戳检查。
6. 汇总天气数组后使用原 `compact_driver.validate` 完整检查时钟序列、
   逐年标志、浮点形状、数值域及全天无雪温暖气象条件；
   原字段 [compact_driver.Atmosphere](compact_driver.py) 与日气象派生
   保持原状。既有硬分支的域限制不会因采用新站点而放宽。
7. 每站写盘后独立读回完整 NPZ，与写盘前逐字段、dtype、shape 和数值严格相等。
   重新从已落盘的天气数组重构每年首日所有 forcing 字段 hash（静态场扩充
   为 48 行），验证完整 source hash 证据，再用原
   `compact_driver.load` 回读当前年和日信息。保存初始数值包、
   逐站用原 `compact_package.load` 验证其运行身份和全部 site、state、
   params、days 树与构造值精确相等。天气文件的原始和嵌入副本 SHA 一致。
   由此避免第二次调用原物理 ctx 初始化而保留同样数值入参。
8. 第一个成功构造的站点另走原未优化的公开
   `python -m ...compact_driver`、`python -m ...compact_package`，
   原始气象与数值参数包独立生成。比较两个入口的所有数值数组、dtype、
   shape、年度源 forcing 信息、bundle 与参数读回。该零改动控制通过后
   才把首站从 prepared 转为 admitted，控制证据永久保存在独立目录。

## 产物、调度和失败处理

- `panel/weather/<site>/{run.json,atmosphere.npz,used_run.def}` 为标准天气档案。
- `panel/cases/<site>/{case.json,initial.npz,used_run.def,export.json,weather/}`
  为标准物理输入包，天气内嵌副本供原加载器读取。
- `panel/receipts/forcing.json` 保存六年共同原文件 SHA 和 stat 证据。
- `panel/receipts/<site>.json` 保存站点终态、准备检查、案例、天气和
  初始文件 SHA、实际年内时钟、历史来源、用时和峰值内存。
  `panel/receipts/inventory.json` 随终态收集进度更新，并保留全部 56 站组别。
- `panel/receipts/public-control/<site>/` 保存第一站两组原公开输入产物，
  其零改动证据在 `panel/receipts/public-control.json`。
- 未完成工作和失败现场保留为 `panel/receipts/work/<site>/`，成功后移动
  已验证数值目录到最终位置，写入终态 receipt。严重来源或内存失败
  记录 failed；在原物理域、气象域或数值运行包校验中被拒绝的站保留 excluded
  和具体异常原因。既有站不按误差或后续域结果替换。

监督程序在一个时间点只启动一个独立站点进程，逐站使用 ORCJAX x64、
CPU14 单核亲和、`PJRT_NPROC=1`，共享持久编译缓存。
每次启动前查询 Windows FreeVirtualMemory，低于 8 GiB 时等待，
单个优化 worker 的峰值工作集限制为 3.5 GiB。优化 worker
的错误或内存限制触发不会使固定选择清单发生变化。
控制用两个独立的原公开入口进程，因而不累积两个 ctx 的占用。

## 复现

在研究工作树
`C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`
中运行：

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel'
$env:PJRT_NPROC = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.archive_panel supervise `
  --root E:/ORCHIDEE-MAN-JAX --panel "$b" --cache tmp/horizon_20261219/archive-panel/cache --cpu 14
```

监督流程读取已经固定的选择和终态 bundle receipts，按照组别顺序
等待尚未完成的 bundle，并处理已有的已封存站点。再次启动时，读取
已有终态 receipts，继续余下固定顺序站点。数值运行包的输出来源与
旧 C108 历史标签轨迹保持严格区分。

## 首站零改动控制（2026-12-19）

冻结训练组首站 `021.0-111.0` 完成 1963–1968 年，
共 2190 天。独立原公开入口与优化入口的全部 16 个天气数值数组及
135 个初始数值字段，在 dtype、shape 和逐元素数值上完全相等；
年度来源、first forcing hashes、CO₂、物理检查和 bundle 身份亦相等。
优化入口完整流程 CPU 72.09 s、wall 77.10 s、峰值工作集 3226.95 MiB；
普通公开天气步骤 CPU 75.53 s、峰值 3223.95 MiB，
普通公开初始数值包步骤 CPU 24.38 s、峰值 3245.71 MiB。
普通和优化两条入口共同证明首次输入准备优化保持原数值状态及天气。

- 优化 case.json SHA
  `d86ea72468c515683f8ee1536357590d1858ffb0b912497eacf18c8b5b7514ec`
- 优化初始 NPZ SHA
  `aaabaf5a6d6d06761a84c96ff0c86eea97ddef15171b49e9d6ba10888ab05c44`
- 优化天气 NPZ SHA
  `73082886c84264352297bb3b4f56ca2aaa9e7d9b4e13d68d70fa0f2e84ea3c12`
- 普通 case.json SHA
  `8cb24d3998fb4b671c464661b2c2a8ec6e340557c801aece0289d1d08131dc2b`

完整比较证据存放在 `panel/receipts/public-control.json`。
该站已发布 `panel/cases/021.0-111.0`，
终态 `panel/receipts/021.0-111.0.json` 为 admitted。

## 暂停节点（2026-12-19）

用户要求在最近完整研究节点停止，已在当前启动的第三个站完成后
暂停整个准备任务。监督父进程停止调度，最后一个站 worker
正常结束后确认父进程无任何子进程，再终止已暂停的监督进程。
未启动第四站。没有调整、替换或删除任何已冻结站点及输出证据。

| 组别 | 已验证 admitted | 待准备 pending | excluded/failed |
|---|---:|---:|---:|
| train | 3 | 29 | 0 |
| validation | 0 | 8 | 0 |
| test | 0 | 16 | 0 |

| 已完整准备站点 | 天数 | CPU s | wall s | 峰值 MiB | case.json SHA-256 |
|---|---:|---:|---:|---:|---|
| 021.0-111.0 | 2190 | 72.09 | 77.10 | 3226.95 | `d86ea72468c515683f8ee1536357590d1858ffb0b912497eacf18c8b5b7514ec` |
| 189.0-093.0 | 2190 | 71.41 | 78.21 | 3226.32 | `ebccc32d797316de3986b0001d3f8b5ffde33c53e0704f39c0611af16053599a` |
| 083.0-113.0 | 2190 | 66.63 | 69.05 | 3225.13 | `b78c2f643ff6cf7ffab8f243dffeb0a747afca90c401ad2ade65e6ea6ef43b2a` |

停止后独立重建 `panel/receipts/inventory.json`，`complete=false`，
三份站点终态 receipts、case.json、初始 NPZ、气象元数据、原气象 NPZ 与
案例内嵌气象副本的 SHA 均重新验证；其余 53 站保持 pending。
已完成三站的天气数值来自独立源准备且截至 1968 年末。
56 份原始 bundle 则已由 bundle 工序全部完成。

后续执行前文原 `supervise` 命令即可继续；
程序先核对原冻结清单与原文件 stat、跳过已有三个完整终态，从第四站
`025.0-109.0` 开始。首站既有公开入口零改动控制直接用于后续记录，
并且其原公开路径与两个证据包继续保留在 receipts 中。

7 项纯轻量测试在 ORCJAX/CPU14 下全部通过，覆盖固定组别的完整性、
次序和互斥、缓存 forcing 的原文件变更检测、静态场 48 行首日哈希、
bundle 选择/物理时钟身份及精确零改动数值比较。

`tmp/horizon_20261219/archive-panel/cache` 持久编译缓存和任务临时
运行目录保留供后续恢复，无继续运行的本工序进程。
