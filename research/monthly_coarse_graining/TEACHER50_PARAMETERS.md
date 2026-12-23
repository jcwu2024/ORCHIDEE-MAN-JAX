# 1961–2010 年 Teacher 参数采样建议

2026-12-23，研究分支 `research/efficient-differentiable-hybrid`。依据[本轮协议](TEACHER50_PROTOCOL.md)、[参数库存](PARAMETER_MAP.md)和源程序。本项静态核对覆盖 84 个训练候选站。两站已完成原五种参数组合的 50 年验收，其余站仍需逐站核验。新增方向均属后续建议。

## 1. 实际参数覆盖

以下 669 站范围引自已有参数库存。58、26、84 三组由 [teacher50_inventory.candidate_sites](teacher50_inventory.py) 的训练侧名册限定。从论文校准总表中筛选对应记录，仅打开这 84 个候选的原 `run.def`，四参逐项核对通过。详细中位数、不同值数量、扰动极值、超域统计见 [TEACHER50_PARAMETER_COVERAGE.tsv](TEACHER50_PARAMETER_COVERAGE.tsv)。

| 原论文参数（PFT14） | 669 站范围 | 历史准入 58 站 | 补充 26 站 | 合计 84 站 |
| --- | --- | --- | --- | --- |
| VCMAX25（µmol CO₂ m⁻² s⁻¹） | 20.0181–70 | 23.0966892–70 | 30.0840323–70 | 23.0966892–70 |
| MAINT_RESP_SLOPE_C（K⁻¹） | 0.0000011–0.3 | 0.0001346–0.2947623 | 0.003125–0.291739 | 0.0001346–0.2947623 |
| ALLOC_MIN（无量纲） | 0.1000685–0.4 | 0.1003087–0.4 | 0.1159043–0.3977109 | 0.1003087–0.4 |
| RESIDENCE_TIME（yr） | 5.00234–100 | 5.0023366–99.8879195 | 5.9118988–99.7895093 | 5.0023366–99.8879195 |
| ARJV（无量纲） | 2.30357–5.87049 | 2.3035714–5.2046249 | 2.3035714–4.1990225 | 2.3035714–5.2046249 |

- 原论文 `ARJV=100/VCMAX25+0.875`，84 站最大公式误差 4.96×10⁻¹²（58 站 4.93×10⁻¹²）。这条曲线上的自然差异不能支持独立 ARJV 回代。
- 补充的 26 站完全落在既有 58 站各参数的边际范围内，增加了参数组合，未补足极值。现有幅度下 84 站最低 VCMAX 为 20.787，接近但尚未覆盖经验最低 20.0181。最低 C 为 0.00011441，仍是经验最低值的约 104 倍。固定 ARJV 后最高仍为 5.20462。ALLOC_MIN 与 RESIDENCE 的基准范围接近覆盖经验两端。
- 按原五臂展开后，历史准入 58 站中 49 站的 69/290 条轨迹至少一轴越出经验范围，补充 26 站中为 15 站的 21/130 条，合计 64 站的 90/420 条。逐轴分别为 VCMAX 42（全部偏高）、C 3（全部偏高）、ALLOC_MIN 32（5 偏低、27 偏高）、RESIDENCE 21（2 偏低、19 偏高）。未扰动的原参数不计越界，避免把舍入的经验最低驻留时间 5.00234 误用于原值 5.0023366。触及经验域外的扰动仍需物理与准入检查。
- ALLOC_MIN 是年龄为零时分配给地上边材及地上根的木质生长份额，随年龄趋近 ALLOC_MAX。它乘以受资源限制的木质总分配、果实和储备调整，再由三类地上木质池分摊，不能直接解释为全株地上分配比例。源见 `stomate_alloc.f90::alloc:620–627,755–817`。呼吸、分配与死亡率同时扰动可能抵消各自对 AGB/BGB 和生产力的响应。

可在 ORCJAX 复算并逐字校验静态表，无需接触其它站的 deck、天气或输出。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.teacher50_parameters --root E:/ORCHIDEE-MAN-JAX
```

原五臂在四维相对增量中的设计秩为 2，非零奇异值 0.29155、0.14142。两个冻结 mixed 加入也仅秩 3，保持原用途。满秩仅表示独立施加了参数方向，后续还需检验观测响应及参数回代。

## 2. 四轴采样及 50 年预算（建议）

每臂以该站真实 1961 起点和自身有效参数重新初始化，独立推进到 2010。原五臂定义和诊断边界保持冻结。

| 臂 | VCMAX | 呼吸 C | ALLOC_MIN | RESIDENCE |
| --- | ---: | ---: | ---: | ---: |
| base | 1 | 1 | 1 | 1 |
| vc90 / vc110 | 0.9 / 1.1 | 1 | 1 | 1 |
| slow_minus / slow_plus | 1 | 0.85 / 1.15 | 0.90 / 1.10 | 0.90 / 1.10 |
| maint_minus / maint_plus（拟新增） | 1 | 0.85 / 1.15 | 1 | 1 |
| alloc_minus / alloc_plus（拟新增） | 1 | 1 | 0.90 / 1.10 | 1 |
| residence_minus / residence_plus（拟新增） | 1 | 1 | 1 | 0.90 / 1.10 |
| mixed_lo / mixed_hi（冻结诊断） | 0.95 / 1.05 | 1.1 / 0.9 | 0.94 / 1.06 | 1.08 / 0.92 |

[B18a](BRIDGE_DIRECTION_TEACHER_RESULTS.md) 已有 46 站的 322 条六年单轴轨迹，耗费 1.772 核时，原参复现和收支检查通过。其中 38 站单轴可训练，8 站单轴保留诊断。原五臂可在这 8 站继续作训练。历史数据起于 1962 年末状态，可复用参数定义和既有检查证据，不能拼入新起点连续轨迹。

| 方案 | 站内设计 | 58 站（相对五臂） | 84 站（相对五臂） | 局部设计秩 |
| --- | --- | ---: | ---: | --- |
| 最简单，延续原设计 | 每站 5 臂 | 290（1.00） | 420（1.00） | 2 |
| **经济** | 每站 5，预选 20 训练站新增呼吸、分配对 | 370（1.28） | 500（1.19） | 20 站秩 4，其余秩 2 |
| 经济扩展 | 除 8 个诊断站外每站 9 | 490（1.69） | 724（1.72） | 新方向站 4，其余 2 |
| **充分四轴** | 除 8 个诊断站外每站 11，加入 residence 对 | 590（2.03） | 876（2.09） | 新方向站 4，其余 2 |

预算假设 58/84 全部通过本轮支持范围且原诊断方向分组不变。原五臂最快获得长期基线覆盖。经济方案在预选站的四参非零奇异值为 0.34231、0.16484、0.14142、0.07519，但 residence 一阶响应仍需由联合慢轴扣除两轴得到。充分方案能直接测各单轴和联合方向偏离一阶叠加的程度。如确需训练二阶交互，可在 12 个合格训练站对六种参数对各施加同向 ± 幅值，其余参数保持原值，增加 144 条（734/1020 条，2.53/2.43 倍）。

推荐未来从原 38 个可训练单轴站中按 VCMAX、C、ALLOC_MIN、residence、原气象与盐潮驱动分层选 20 个，兼顾极端水热状态。当前名册全为纹理 2，不能在这些候选中获得纹理独立变化。20 站尚未分配。原幅值越出经验域均标记实际值，守住 VCMAX>0、C≥0、0≤ALLOC_MIN≤ALLOC_MAX、residence>0 等物理域。近零 C 可另外做绝对小步差分，暂不计入生产。

成本按每条 50 个站年近似。同起点、同参数、同版本的已有完整轨迹经审核可抵扣重复生产。真实核时和费用以本轮小批测量为准。依 [本轮协议](TEACHER50_PROTOCOL.md) 保管完整 1961–2010 年，默认 1961–1995 年供训练，1996–2010 年为时间开发窗。

## 3. 新参数开放顺序

论文 `fortran_run_scripts/paper_250919/c2.4_Model_run_functions_sensitivity.py::make_job:145–157,284–296` 写入 `ARJV=100/VCMAX25+0.875`。在 BRJV=-0.035 时，温度和叶龄修正前的 `Jmax25_ref=(ARJV+25*BRJV)*VCMAX25=100`。现 `daily_labels.py:137–139`、`bridge_origin_teacher.py:110–125` 固定 site.arjv，因此 VCMAX ±10% 同时使潜在 Jmax25_ref 同比例改变。若需要原论文参数流形上的直接响应，须另设 VCMAX ±10%、Jmax25_ref 固定为 100 的独立臂。

| 候选轴及扰动 | 现状和必要验证 | 优先级及增量 |
| --- | --- | --- |
| Jmax25_ref 90/110，固定原 VCMAX | C3 和 dawn 已含 ARJV，需按臂回算并读取 site.arjv，确认物理响应和臂数据一致 | 优先探索，20 站 +40 条。充分方案所有合格新方向站各+2 后共 690/1028 条，五维设计秩 5 |
| HYDROL_HUMCSTE 0.72/0.88 m⁻¹（基值 0.8） | 根剖面、导水修正、根呼吸土温权重、潮淹通气均需同步改变。当前多处固定 0.8 | 水热优先，20 站 +40 条。根权进入网络及物理取水的对照保持同一根几何 |
| CWRR_KS×0.9/1.1（纹理内），throughfall 27/33%，SECHIBA_QSINT 0.09/0.11 | KS、根导水、水热库表需一致。截留已有物理接口，初态准入和网络直接参数通道待扩展 | 先 KS，每轴 20 站 +40 条，截留根据过程误差再开放 |
| 盐度及潮淹折减下限 0.45/0.55（基值均 0.5） | 应保留原盐度和潮位驱动，先核下限起作用的比例 | 后续专题，当前固定 |
| SLA（三个 key 同乘 0.9/1.1）、LEAFAGECRIT、TAU_SAP、ALLOC_MAX、DEMI_ALLOC | 涉及初始建群、叶龄与周转、呼吸和分配，多处仍是缩约常数 | 当前固定，先补过程约束 |

若 Jmax、humcste、KS 均完成上述门控，经济设计再增加 120 条为 490/620 条（1.69/1.48 倍，20 站设计秩 7）。BRJV 暂固定，后续如变更须维持合理 Jmax25_ref、保证 11–35°C 温区内 Jmax/Vcmax 为正。当前非 DGVM 路径无效的 LEAFLIFE_TAB、实际计算中固定的 WEIGHT_VEN_A/B、DEN_MAN 不开放。

[B23a](BRIDGE_ENRICH_TEACHER_RESULTS.md) 的受控 CO₂ 数据中，38 站高浓度可训练，20 站新增浓度仅诊断。历史实际 CO₂ 是外部强迫，进入物理及网络天气向量（`daily_boundary.atmosphere:58–63`），本轮保持两类浓度方向分组。独立浓度臂另行设计。

即使不新增待反演参数，水热网络也应显式获得有效纹理或物理材料常数、土层几何、源根剖面、动态根权及 mask、盐度/年度通气、截留与透雨比例，保持前步水热记忆。纹理必须来自物理支持域。旧暖 USDA2 根系路径不能视作已支持其他纹理（`rooted_boundary.py:1–15`、`bridge_cold_model.py:163–184`）。若开放 VWC/vg，应保持 0≤VWC_RESIDUAL≤WP≤FC≤SAT≤1、RESIDUAL<SAT、n>1、alpha>0、KS>0，并验证初态水量可行性。

## 4. 源过程与接口

Fortran 路径相对于 `fortran_source/ORCHIDEE`，JAX 研究路径相对于本文目录。下表和[参数库存](PARAMETER_MAP.md)记录源过程及硬编码限制。

| 过程 | Fortran 文件、子程序和行号 | 研究代码 |
| --- | --- | --- |
| VCMAX 叶龄加权、Jmax 温度响应 | `src_stomate/stomate_vmax.f90::vmax:317–355`，`src_sechiba/diffuco.f90::diffuco_trans_co2:2462–2467` | `compact_carbon.carbon_step:196–215`，`compact_model.exchange_step:80–81`，`daily_canopy.evaluate:114–132` |
| 维持呼吸、木质分配、常数死亡 | `src_stomate/stomate_resp.f90::maint_respiration:277–304`，`src_stomate/stomate_alloc.f90::alloc:620–627,755–817`，`src_stomate/lpj_gap.f90::gap:227–236,278–284` | `compact_carbon.carbon_step:196–215`，1961 年首日 `bridge_cold_model.establish:30–60` |
| 根剖面及导水修正 | `src_sechiba/hydrol.f90::hydrol_var_init:4097–4143`，`hydrol_main:1219–1223`，`src_stomate/stomate_resp.f90::maint_respiration:213–230`，`src_sechiba/diffuco.f90::diffuco_main:482–486` | `bridge_cold_column.admit:49–50`，`compact_texture.build_config:45–67`，`compact_carbon.geometry_from_diaglev:85–90` |
| 土质水力和热传导 | `src_sechiba/hydrol.f90::hydrol_init:2036–2211`，`src_sechiba/thermosoil.f90::thermosoil_cond:1883–1972` | `compact_texture.build_config:53–67`，`compact_heat.compact_heat_step:128–143,186–225` |
| 截留、盐潮 GPP 调控 | `src_sechiba/hydrol.f90::hydrol_canop:5044–5067`，`src_sechiba/slowproc.f90::slowproc_derivvar:2626–2671`，`src_sechiba/diffuco.f90::diffuco_main:445–465,470–622`，`diffuco_trans_co2:2839–2840` | `compact_water.interception:92–102`，`bridge_cold_column.initialize:293–319,341–345` |

## 5. 后续验收

- 每臂从真实 1961 初态和自己的有效参数进入。当前四参首日乘法在 `bridge_origin_teacher.collect:105–134`，初态见 `bridge_cold_column.initialize:194–225,293–345`。影响建群、根、水热和截留的新参数必须重构相关初态。先做零改变控制、首日和前两年物理参照、参数读回、守恒和 50 年连续推进。
- `bridge_origin_data.examples:109–134` 目前使用公共 case.site，`daily_fit.sample:64–74` 直接读取 site.arjv。新增参数须使物理列、C3、条件训练和自由运行消费同一臂的实际 context。`daily_boundary.dawn:66–84` 目前只有 8 个冠层特征，`rooted_boundary.decode:81–96` 接收动态根权。新增静态特征应进入日记忆与解码。显式慢碳参数沿真实 LAI/vcmax、温湿记忆及年度通气生效。缓存限于与参数无关的气象。
- 训练标签及归一化严格限定 1961–1995 年。1996–2010 年评价由 1961 年起连续推演，不在时间分界用教师重置。历史后半段已有研究使用，作为时间开发，不称独立验证。原 mixed、8 个单参方向诊断站、20 个 CO₂ 诊断站的新增浓度方向及空间和时空联合留出均保持冻结。
- 独立回代作为后续实验。分别比较混合模型 AD 和自身有限差分、与 Teacher 的响应方向幅值和归一化观测 Jacobian 秩，再将混合建议的参数步长放回原物理模型检验拟合及预测。保留同一非零残差和各自残差对照，原参不变及真实扰动均计误调率。主要看逐年 AGB/BGB、GPP/NPP、Ra、LAI、分层水热和蒸散供水。阈值附近多步长核对，低响应或不可辨识轴单列。
