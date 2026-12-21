# B14a 半小时有效水通量重建

实施 [已登记的 B14a 方案](BRIDGE_FLUX_PROTOCOL.md)，方案 SHA-256 为 `e266cab46f8499d76c3f6d73d5ad8168320afcb76c1042319e61ccf6eb43255c`，物理树为 `6219279e75803ed1d36847771e56e18689a55001`。适用范围限于原六年 58 个训练站、每站五个参数组（base、vc90、vc110、slow_minus、slow_plus），共同 C108 1962 年末重启，暖区单活跃 PFT14/USDA2 矿质土柱 11 节点。完整域为 290 条轨迹，每条 2190 日 × 48 个半小时，共 30,484,800 步。1963–1966 年（1460 日）与 1967–1968 年（730 日）各自汇总，后者用于同站开发检验。

## 水量坐标与时序

源与口径沿用 [根系回放](ROOT_REPLAY.md)、[B13a 节点诊断](BRIDGE_NODES_DIAGNOSTICS.md) 和 [日水量账](BRIDGE_WATER_BALANCE.md)。本次按原 B13a 水文步末 `mc` 和 B8 步末诊断剖面 `shumdiag`，复算供水组分。令进入第 k 步的根权为 r，步末剖面为 p，源胁迫 s₁=0、sⱼ=clip(pⱼ/0.8,0,1)。令 cⱼ=sⱼ·1(rⱼ≠0)，若 Σc>0，则步末根权 r′=c/Σc，否则 r′=r。步末 `usⱼ=r′ⱼsⱼ`、`h=Σusⱼ`、`growth=Σr′ⱼpⱼ`。源依据为 `hydrol.f90::hydrol_soil` 6570–6635、6641–6688、6699–6722，及 `root_replay.py::_step` 15–27。

每个日初由同臂上一日源日末根权开始半小时递推，全年的第一日使用原 `site.initial_roots`。该读档方案以已存日边界为条件并行复算各日，随后逐日验证预测根权与源日末完全一致的支持和绝差。日末 us 从原标签独立核对。跨日和跨年均延续上一半小时 us，只有轨迹第一步从物理重启读取 us。源年界只重置根权，保留上一步已形成的供水和土壤水量（`compact_prepare.py::reset` 208–225、249–254）。`compact_model.py::half_hour` 140–189 的光合/能量过程读取当前进入状态，水文过程才产生步末供水和含水率。

按原 `hydrol.f90::hydrol_soil` 6302–6314、`water_ledger.py::weights` 39–42 计算节点厚度 wⱼ=(dzⱼ+dzⱼ₊₁)/2，端点外侧距离取零，w 以 mm 计。Vⱼ=wⱼmcⱼ。以 T 表示当前半小时原 ENERBIL 有符号蒸腾（mm），定义实际根取水和有效通量坐标（单位均为 mm/步）。

- h_old=Σus_old，严格 h_old>10⁻⁸ 时 Uⱼ=T·us_oldⱼ/h_old，否则 Uⱼ=0。原 `compact_water.py::step` 264–281、`flux_replay.py::uptake` 36–40 使用同一规则。保留 T 的负值。
- Qⱼ=V_new,ⱼ−V_old,ⱼ+Uⱼ，N=ΣQⱼ。
- Fᵢ=N−Σⱼ₌₁ⁱQⱼ，i=1,…,10。采用上界 F₀=N、下界 F₁₁=0，逆变换 Qⱼ=Fⱼ₋₁−Fⱼ，从而 V_new=V_old+Q−U。

Q 同时包含降雨落地、裸地蒸发、土柱内部再分布、径流、排水与源边界处理所造成的净变化。N 和十个 F 属于上述固定坐标约定下的有效量。已有标签对土壤物理过程的分解约束不足，F 无法各自归因于独立的物理扩散通量。N 也无法给出逐半小时的实际入渗和出流分量。

## 函数与数据来源

新增 [bridge_flux_archive.py](bridge_flux_archive.py)，使用双精度 NumPy。核心函数

```python
flux = reconstruct(thickness, initial_mc, initial_us, restart_roots,
                   annual_roots, mc, profile, daily_roots, annual, transpir)
q = faces_to_q(flux.n, flux.f)
```

函数输入的轨迹长度可为任意非空完整日数 d。 `thickness, initial_mc, initial_us, restart_roots, annual_roots` 均为 [11]，`mc, profile` 为 [d,48,11]，`daily_roots` 为源日末 [d,11]，`annual` 为 [d] 布尔年界，`transpir` 为 [d,48] 有符号步耗水量。返回具名字段 `u,q,us` 均为 [d,48,11]，`f` 为 [d,48,10]，`n,h,growth,old_h,gate` 为 [d,48]，`roots` 为 [d,11]。其中 us、h 和 growth 是步末量，old_h 和 gate 为步初量。这个函数适用于条件在原日边界的标签重建。

读取入口为 `Reader(root, pilot=False, ident=None)`。校验 B8、B11a、B12、B13a 封存回执的摘要、站点及参数组、物理源与运行时一致性，并核验访问到的源数组的 SHA-256、大小、形状和精度。每个站臂核对源标签和重启的来源，原始 B8 及 B11a 值与旧标签逐值一致。共享数组以只读映射打开，按站臂读取，无须保存新的半小时数组。重建函数返回的数组拥有自己的内存。运行末复核已核验的共享文件摘要及上游封存回执。示例（完整调用须已有四个上游封存回执）。

```python
from research.monthly_coarse_graining.bridge_flux_archive import Reader
reader = Reader("E:/ORCHIDEE-MAN-JAX", pilot=True)
flux, receipt, events = reader.read("021.0-111.0", "base")
```

`strict=True` 为读取默认，要求所有该臂门限通过，否则拒绝。Pilot 模式仅提取一个登记站的 base 臂，完整模式按站点和五臂顺序逐臂处理。

## 独立核对与汇总

以 B8 与原标签核对重建的根权、整步进入和步末供水、步末生长供水。独立比较日末 us 和每一日第一步进入 us、取水量，并对六个年首单独报告。绝对误差限为 10⁻⁸，根支持、us 支持、生长供水正开关和 10⁻⁸ 取水开关逐值一致。逆变换 Q 和从上一步水量经 Q、U 更新所得 mc 分别核对，第一层无根取水及供水不足时无取水逐值判定。

由 B12 日收支独立计算 N_day=P−Ew−ΔC−Eb−R−D，与 Σ步N 比较。P 是气象原日降雨，Ew 和 Eb 为有符号湿叶、裸地蒸发，C 是冠层库存，R、D 是独立保存的原日径流和排水。B12 的源日残差最大绝差已核对为 5.45×10⁻⁹ mm，且本次逐臂重新核对 B12 账目来源、残差与日收支门限。不以代数逆变换代替独立水量核对。

命令在研究工作树中执行，输出目录须尚未存在。实际在 ORCJAX CPU20 单核双精度运行。先由完全通过的 B13a pilot 证据启动 B14a pilot，再基于完全封存 B13a 的证据归档完整域。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_flux_archive --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --output "$b/flux/check" --cpu 20 --pilot
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_flux_archive --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_traces/cache --output "$b/flux/archive" --cpu 20
```

两种调用分别在原研究输出 `bridge_644ca7bf/flux/check` 和 `bridge_644ca7bf/flux/archive` 生成以下表与回执文件。上例变量 `$b` 指向原研究输出的 `bridge_644ca7bf` 目录。

|文件（统一前缀 BRIDGE_FLUX_）|内容|
|---|---|
|ENTRIES.tsv|每臂来源摘要、参数、连续检查最大误差、开关不一致次数、日残差累积及最差日时钟、耗时|
|EVENTS.tsv|每站臂与时间窗的低残余（全部 mc<0.057）、负蒸腾、第一年界步（所有年首）、无供水（h_old≤10⁻⁸）事件，保留总步数、事件数、涉及日数及相应蒸腾、取水、N 和误差|
|SITE_WINDOWS.tsv|每站、每窗、每原参数组和四组改参减 base 的 U/Q/N/F 及全柱 U 统计，单位 mm/步|
|WINDOWS.tsv|上述按站合并统计，分母为每窗原半小时数 × 站数，每个节点、界面及全柱各自计数|
|run.json、complete.json|源、运行时、登记方案、全部检查及表摘要和成本的封存回执|

统计保留有符号和、绝对和、平方和、最小最大、正值负值及非零次数、绝值超过 10⁻⁸ 的次数和总分母，再计算有符号均值、平均绝值、均方根和超阈比例。匹配差值在同站同日同一半小时逐值相减，每窗不跨界混合。任何核对失败均记录 `failure.json`，完整回执仅在全部核对通过后成立。

## 合成验证

本机 ORCJAX 双精度 CPU23 单核执行 [test_monthly_bridge_flux_archive.py](../../tests/test_monthly_bridge_flux_archive.py)，5 项合成测试通过（pytest 5.79 秒，Ruff 检查通过）。

1. 使用原 JAX `root_replay._step`、`flux_replay.uptake` 作独立参照，检验干湿变化、根支持、年初根权重置、年初前步供水继承、有符号取水与 Q 的逆变换。
2. 精确 10⁻⁸ 及其相邻浮点值分别检验取水门两侧。
3. 用独立合成日水量账核对 N，故意扰动原日径流可触发失败，而代数 Q 反算继续成立。
4. 检验两窗中匹配参数差值、分母、符号与跨站汇总。
5. 检验只读数组及摘要被篡改时的拒绝。

真实单站和全域复核见 [B14a 结果](BRIDGE_FLUX_RESULTS.md)。
