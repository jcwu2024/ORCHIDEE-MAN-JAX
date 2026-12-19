# 从现有通量标签识别入步裸土蒸发限制

## 源过程与唯一识别条件

原 `src_sechiba/hydrol.f90::hydrol_soil` 7110–7156 从前后假设裸土
水量、底通量、实际裸地比例及蒸发潜势形成 tile beta，另经凋落物
湿度状态和 `is_under_mcr` 约束（7159–7163）。7349–7355 汇总
格点 beta；小于1e-3 时将相应 tile beta 置零后重新汇总。原暖域
单位面积单活跃土块的该 beta 则是后续半小时 DIFFUCO 的入步
`evap_bare_lim`，其域为0或[1e-3, 1]。

`src_sechiba/diffuco.f90::diffuco_bare` 1669–1685 在已算 INTER
截留系数 b2 和 C3 蒸腾系数 b3 后形成 `b4 = min(limit, 1-(b2+b3))`。
源 `diffuco_comb` 3126–3149、3157–3183、3212–3254 在旧地表饱和
比湿小于气压对应空气比湿时以暖露/冻露分支覆盖 beta，并清零蒸腾；
3256–3267 在总 beta 小于源 epsilon 时清零。只有暖域无雪无淹水、
非饱和且正有效 ENERBIL 水交换量的行可按普通 min 关系反演。

框定气象和旧/新地表状态时，非雪能量水交换量
`E = dt * (qsol_sat_new - qair_new) * rho * speed_drag`，单位为
mm/半小时。相应原源 ENERBIL 地表温度变化在主包
`canopy_bridge.recover_aero_energy` 已通过固定 DIM2 `peqA=0`、
`peqB=qair` 的源表达式和原 CONDVEG 空气动力学重建。原
`daily_labels` 已归档湿蒸发、裸蒸发、蒸腾三个 signed flux，故在上述
条件下 `b2=wet/E`、`b3=transpir/E`、`b4=bare/E`。令
`C = 1 - (b2+b3)`。

- 若 `b4<C`，源限制唯一等于 b4。
- 若 `b4=C`，只能确定 `limit>=b4`，因报出的 beta 可能已被截断。
- 若 E 为零或非正、饱和/露水改变系数，或通量与源 min 关系不一致，
  则该行不识别唯一目标。

源总 beta 清零时，正非饱和且 b2,b3,b4 均为0 的行仍可唯一确定
limit=0。因正源格点限制最小1e-3（远大于总 beta 清零 epsilon），
而近零 b2+b3 意味着裸蒸发的 cap 近1，这里原正限制不可能被 tiny
分支隐藏。原 `hydrol_evap_bare_limit_diagnostic` 主包12738–12852
以及 `diffuco_bare_cwrr_beta` 4791–4822 实现同一源过程。

## 目标提取入口

`bare_target.extract(E, qsatt_old, qair, wet, bare, transpir)` 返回
`Target(limit, valid, censored, effective_bare, available_beta, eligible)`。
每个字段跟随原输入形状，48步日序列可直接使用。`valid` 标明唯一
目标，`limit` 在该行是原通量反演结果，其余行的0只作数值占位。
`censored` 表示在数值容差内到达源 cap，可读取 `effective_bare`
作为近似下界信息，不能当成真实等式标签。

为避免独立归约和重建能量的小量误差，本次识别条件使用 E>1e-6 mm、
`qsatt_old-qair>1e-10` kg/kg、`C-b4>1e-6`，正恢复量至少
`1e-3-1e-6`、三个原 flux 非负、一致 finite。这些是识别筛选裕量，
原源门和仿真代码没有修改。被遮字段不填充或裁剪真实限制。

`bare_target.from_labels(z)` 从原标签提取 lai、veget、qsurf、
temp_sol、wet、bare、transpir。`bare_target.recover(site,initial,days,
labels)` 从原 checkpoint 日初 surface 和温度开始逐日推进已存在的
`canopy_bridge.recover_aero_energy`，仅重建原空气动力学表面记忆，
并以原标签温度作下一步温度输入。`initial.plant.height` 为原研究
准入的固定高度，年度重置更新水根和热状态，不修改该表面记忆。
调用 `checkify` 后 JIT，要求连续时钟从该 checkpoint 起点计算。
返回`Recovered(target, energy_exchange, qsatt)`，每字段含日×48步。
整个标签提取不调用原 C3、日碳、CWRR 或热扩散，也无需新训练标签。

图谱项目 `E-ORCHIDEE-MAN-JAX` generation `u5bd023e1b3be67abg2`
滞后于研究分支。该分支相关研究路径缺失、Fortran 文件排除，主包
若干调用未解析；上述路径使用了本地研究代码与 Fortran 直接回读。

## 原训练站实际核验

先在固定训练站021.0-111.0的base臂、1963年365日，从原物理初态
调用 checkified `compact_model.advance(trace=True)`，读取真实
进入每个半小时 `WaterState.limit` 的值（首步为原 checkpoint 的
`fast.soil.limit`，下一步为前一步水模型返回的 limit）；同时记录
实际 beta、能量和湿/裸/蒸腾。该重跑只验证目标提取，目标本身来自
已存在的原标签和表面/aero恢复。重跑每步原六年归档时钟一致；同日
三条通量最大绝对差6.26e-12，温度差2.42e-10、供水差1.44e-11、
GPP 差2.07e-12，均通过原绝对1e-8数值门。

| 021.0-111.0，365日 | 步数/误差 |
|---|---:|
| 原总半小时数 | 17520 |
| 唯一可辨识 | 17217 (98.2705%) |
| 唯一正限制 | 13992 |
| 唯一零限制 | 3225 |
| 触cap删失 | 20 |
| 正能量门排除（含过小能量） | 258 |
| 饱和及其保护裕量排除（可重叠） | 259 |
| 已识别行原真实零标记不符 | 0 |
| 已识别行原真实 min 分支不符 | 0 |
| 删失行真实limit小于恢复下界（超识别裕量） | 0 |
| 真实正限制落在0与1e-3之间 | 0 |
| 已识别真实limit最大绝对差 | 6.7869e-11 |
| 已识别真实limit平均绝对差 | 5.5012e-14 |
| 已识别真实limit 99%绝对差 | 6.8272e-13 |

标签重建与独立物理轨迹能量最大差1.37e-11 mm，旧地表饱和比湿
最大差3.50e-13 kg/kg。全年目标提取在编译后调用为0.01916秒，
编译1.292秒；包括独立物理源核验、加载和编译在内进程CPU51.94秒、
峰730.56 MiB。真实源 limit、原及重建能量、beta 和掩码等诊断保存在
`shared_20261219/bare_target/year/021.0-111.0.npz`，实际SHA256
`e16f2109389ba5b0d5130f7f01a4ed0bf8e43df9f2c85aba96931f10947c65ad`，
与回执一致。该过程在第二站之前触发外部 Windows FreeVirtualMemory
低于8 GiB 的资源门，保留第一站已经写盘的完整结果。

## 复现

研究 checkout 为 `research/efficient-differentiable-hybrid`，运行
起点 HEAD `37d1fd69a9c5a014ea17dcccd98dfc45e29df7e7`，物理 tree
`6219279e75803ed1d36847771e56e18689a55001`。`bare_target.py` SHA256
`53abd2454f77b9f37ff7f44bddeb65e670369cf05004dc744db9e7dc1edba744`，
`bare_audit.py` SHA256
`f59b662288b0da82aa0b8880101b3e49d50e78734296da0672f442726bd85e4a`，
均与原第一站回执一致。单逻辑 CPU22、ORCJAX x64、单线程。使用新输出目录，
现有物理标签不写回。

```powershell
$b='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bare_audit `
  --root E:/ORCHIDEE-MAN-JAX --cache tmp/horizon_20261219/bare-target/cache `
  --panel "$b/compact_20261219/panel" --output "$b/shared_20261219/bare_target/repeat-021" `
  --cpu 22 --days 365 --sites 021.0-111.0
```

资源恢复后使用相同源码和 `--sites 313.0-079.0` 完成第二站同年核验。
17,520 步中可唯一识别 16,624 步（94.89%），其中 14,071 步为正、
2,553 步为零，另有 366 步仅能确定下界。已识别部分的零与非零、
源分支均无错判。绝对误差最大值为 7.86e−9，99 分位为 1.91e−11。
这两个站的验证不足以证明其他气候下同样准确。该年目标重建耗
0.015625 核秒，包含物理核验的全进程为 23.64 核秒、峰值 745.32 MiB。
首站因资源限制中断的整批收据保留。新结果在
`shared_20261219/bare_target/year-313/`，run.json 和站点 NPZ 的 SHA256
分别为 9a082f4c0b787bc7a697b203b0e76903083897980d201c3e426e48c5ceb77f31
和 33fd83d5871bc913a8c9baeb5da714be6817fb01eec7b2eed5f53a65d320a376。

五项合成单测在 ORCJAX x64/CPU22 全部通过（8.39秒，峰372.31 MiB），
包含独立主包 CWRR beta 对照、源 cap 删失、暖露/非正能量/饱和、
原1e-3下界、近cap和非有限性掩码、48步批维。三个 Python 文件的
Ruff check 和 format --check 均通过。
