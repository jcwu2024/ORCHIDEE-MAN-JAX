# 日尺度 HYDROL 实际扣水

`daily_evap.split(ae, limit_in, fraction, bare, humrel, transpir)` 返回 `(actual_ae, actual_transpir)`，两者均为 `(48,)`，单位 mm/半小时。`ae` 是入日上一半小时实际裸土扣水标量，`fraction` 是当日 `1−veget` 标量；其他参数为 48 步入步裸限、有符号 ENERBIL 裸通量、入步供水和有符号蒸腾。下一日必须使用 `actual_ae[-1]`，并由调用者提供下一日的逐步入限和供水。这个接口本身不预测裸限、供水或土壤水。

首项严格复用 `compact_water.split_evaporation`：依上步 `ae > 1e-8`、入步裸限 `> 1e-8`、裸地比例 `> 1e-8` 选择原分支，保留原乘除顺序和负值，只有上一实际 `ae` 在日内 scan 中递推。源依据为 `hydrol.f90::hydrol_split_soil` 8677–8722。次项在 `humrel > 1e-8` 时保留有符号蒸腾，否则为零；这代表暖域单活跃 PFT、单土块、单位面积下的根吸总量。源根层分配见同一子程序 8737–8768 和 `flux_replay.uptake`；这里不输出 11 层分配，且根层浮点归一化求和可与输入蒸腾相差舍入量。多土块、冻土及其他源配置不能据此推广。

## 真实源逐步核验

只使用冻结训练站 `021.0-111.0`、base、1963 年 365 日和其数值初态；不读验证、测试或混合臂。由于原标签未保存每步裸限或 `ae`，从相同初态按 `compact_model.advance(trace=True)` 的原物理路径逐日重新计算，仅保存汇总：利用每步输出的原实际 `ae`、根吸总量，以及前一步的 `limit` 和 `humrel` 核对新接口。源轨迹的输入及 GPP 与归档标签最大差 `1.44e-11`，源时钟逐日一致；此数值差来自不同运行路径，不能说两个轨迹逐位相同。

17,520 步中，实际 `ae` 与同一步原物理路径**逐位相同**，根吸总量最大绝对差 `1.39e-16 mm`；两者零标记均无差异。日际 `ae` 接缝最大差为零；源裸通量和实际 `ae` 各有 253 个负值，原样保留。此站年内没有门关闭但蒸腾非零的步骤；合成测试另覆盖 `humrel` 恰为阈值、负蒸腾、负 `ae`、零裸限、零裸地比例及跨日保持。固定第一日边界，所有连续输入方向的 JVP/VJP 点积差 `1.39e-17`，两者有限；它验证的是所选方向和门的局部导数，并非门阈值处处可微的证明。

简单把 `actual_ae` 替换为 `bare` 在该年会有 1,473 个步骤发生浮点逐位差异，最大 `3.47e-18 mm`，零标记仍相同；这组数据并不能保证其他分支一致。测试给出实质反例：`fraction=0`、裸限关闭、入步 `ae=-0.1`、`bare=1` 时源分支保留 `ae=-0.1`，直接替换会输出 1。故本接口保留 scan；无法根据首年误差声称通用无状态替换安全。

## 成本和复算

Windows、ORCJAX Python 3.11、JAX 0.10.1、CPU x64、单逻辑 CPU 14、`PJRT_NPROC=1` 且 OMP/BLAS 各 1 线程。单步物理源函数 lower 3.29 秒、编译 13.89 秒；全年核验总墙钟 24.97 秒，进程峰值 721.75 MiB。单独预热的 `split` 在第一日输入上运行五组各 1000 次，每日中位墙钟 `0.01248 ms`，包含逐次 Python/JAX 调度与同步，不能当作完整日网络成本。

研究工作树为 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，运行记录 HEAD `20e5e8c73be1fb7332381078eaef574e07a33906`、物理树 `6219279e75803ed1d36847771e56e18689a55001`。`daily_evap.py` SHA256 `f3f26becc3584234993fdd6590eebb0382eee96a346ae460e90e75e2e029579c`；原 `hydrol.f90` SHA256 `39fa6d4bf4385c89a4370d75d314b07adf43fc1462b0c003d61d4c4dc3f20577`。固定面板和每臂标签、调用环境、相关源码及每个源日耗时记录在 `outputs/research/monthly_coarse_graining/shared_20261219/canopy_bridge/training-year-exact/daily_evap/year/run.json`，其 SHA256 为 `8377052cd3d4f9c0690a0e78c867a08c66dc8f55b4719d3ab932721fa4caf73a`；同目录 `first3/` 保留三日先行结果。

设置上述环境变量后，在研究工作树运行 `conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.daily_evap --root E:/ORCHIDEE-MAN-JAX --panel E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel --cache tmp/horizon_20261219/daily-evap/cache --output <尚不存在的新路径> --cpu 14 --days 365`。只保存摘要，不另存教师序列。`tests/test_monthly_daily_evap.py` 覆盖源分支、严格门、符号、跨日、反例和 JVP/VJP。
