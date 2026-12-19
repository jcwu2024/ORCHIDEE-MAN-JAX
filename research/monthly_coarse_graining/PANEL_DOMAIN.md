# 固定训练面板的日碳域失败定位

## 证据范围与方法

两个冻结训练站 `219.0-109.0`、`221.0-107.0` 的原标签回执为
`JaxRuntimeError: unsupported daily plant transition (`check` failed)`，
均在第一个 base 臂失败，原标签没有任何完成臂。本诊断仅访问上述训练站的
原输入、训练组选择身份和对应失败回执。原面板数据、源码、回执保持原状。

[panel_domain.py](panel_domain.py) 读取原
`panel/receipts/<site>.json`、`panel/label-receipts/<site>.json`、
原标签运行收据，核对冻结选择、训练组、原实际臂、case/气象/初始包哈希、
物理参数、完整源代码 SHA。使用 ORCJAX x64、CPU16 单核，
原物理树 `6219279e75803ed1d36847771e56e18689a55001`，
原物理包哈希 `b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`，
219/221 均从原 1962 年末重启时钟 35040 连续运行原 2190 日 base 臂。

1. 用原 `daily_labels.simulate` 经原 `compact_run.compile_checked`
   编译。同步调用同时获取原 checkify 错误和相同执行产生的诊断值，
   记录实际 `err.throw()` 异常；从 `daily.carbon.valid` 找到第一次
   植物域条件不成立，仅读取到首失败日的诊断，不使用任何后续错误日数组。
2. 原 `compact_model.integrate` 重新从原初始状态连续算至首失败前一日，
   用正常 `execute`（必须通过原 checkify）并通过原碳/水/能量闭合检查。
   将所有合法日前缀日字段与第一步原失败执行在相同时间范围的字段比较。
3. 从这个合法前缀末状态调用原 `advance(trace=True)` 的单日 checkify，
   原检查仍会抛错。相同诊断调用记录 entry/end 植物状态、原
   `CompactCarbonForcing` 的 48 步输入、逐半小时同化与水分、原
   `fold` 和原 `carbon_pilot.day` 预算。逐项分解原
   `compact_carbon.carbon_step` 的 `valid` 布尔表达式，合取与原 valid
   精确匹配，单日结果还需与第一次原失败执行的首失败日一致。
4. 原始坏日诊断及前缀的少量历史日字段保存于独立
   `shared_20261219/domain`。每份报告注明
   `diagnostic_only=true, training_usable=false`，保留原 checkify 错误和
   哈希；这些数据从未写入标签目录。

## 测得失败原因

两站合法日前缀所有日字段逐元素精确相等，首失败日独立
`advance` 与原失败执行也是逐元素精确相等。
两站唯一根因均为 `compact_carbon._valid_stock(new)` 的叶存量
`carbon[0] > FLOOR = 1e-8` 不成立，导致其整体 stock 检查失败。
所有其他原谓词均通过，包括每日 GPP 非负、forcing 数值有限、源水分因子
上下限、旧碳状态、非负新碳数组、心材、叶龄分数和、参数和 LAI 一致性。

| 站 | 首失败总日 | 源年/年内日 | 入/末时钟 | 入叶碳 gC/m² | 出叶碳 gC/m² |
|---|---:|---|---|---:|---:|
| 219.0-109.0 | 1855 | 1968/30 | 124032/124080 | 1.0172092356638e-8 | 9.7864910557543e-9 |
| 221.0-107.0 | 2134 | 1968/309 | 137424/137472 | 1.0372578092245e-8 | 9.9395311087618e-9 |

| 站 | 叶死亡 | 叶 turnover | GPP | 生长水分日均 | 有光供水半小时/有光半小时 | C3 同化半小时 |
|---|---:|---:|---:|---:|---:|---:|
| 219 | 2.80170542e-13 | 3.85321130e-10 | 0 | 0.96444857 | 22/22 | 0 |
| 221 | 2.84239434e-13 | 4.32762744e-10 | 0 | 0.94168396 | 22/22 | 0 |

叶碳下降量等于日死亡与叶 turnover 之和。当天 GPP 及分配全零，
储备承担维持呼吸；原最小存量矫正抵销了储备损失，NPP 约
2.75e-13/2.74e-13。新叶仍严格为正，木质存量仍很大。
没有负 GPP、NaN、水分数值越界、守恒残差超限或叶分数归一化失败。

### 从上游供水到 C3 活性消失

两站初始叶碳分别 60.9442 和 41.9723，原始 LAI 为 0.93245 和
0.64218，均存在同化。合法前缀表明真实紧水分先使 GPP 降低，
持续碳损耗最终关闭 LAI 门，从此有光、湿润仍不能恢复同化。

| 站 | 最后同化日/时钟 | 入 LAI | 当时 GPP | 有光供水/有光半时 | 生长水分 |
|---|---|---:|---:|---:|---:|
| 219 | 710/69120 | 0.01009546 | 1.59938e-6 | 4/21 | 1.49519e-5 |
| 221 | 851/75888 | 0.01118755 | 3.01763e-6 | 5/25 | 3.97064e-5 |

219 第711日时钟69168的入 LAI 已为 0.00992910；
221 第852日时钟75936先进入持续零同化，入 LAI 0.01113183，
有光供水已为零。第894日时钟77952，入 LAI 0.00998659，
跌过 C3 界限。此后各站的叶龄持续增加、叶损耗持续，最终跨过
紧得多的 1e-8 叶碳诊断阈值。219 直到失败的 1855 日累计零 GPP
1586 天，221 截至失败 2134 日累计零 GPP 1781 天。
失败日入 LAI 分别 1.55633e-10 和 1.58700e-10，
且全部有光时段均有水分供应，故原光合作用门因叶/植被太少而关闭。

原源路径证据：

- `fortran_source/ORCHIDEE/src_sechiba/diffuco.f90` 的
  `diffuco_trans_co2` 2338–2384 行要求非 LAIdev 的 LAI > 0.01，
  并要求有效植被、光照、土壤水分和温度。当前 JAX 对应
  `jax_orchidee/sechiba/diffuco.py::diffuco_trans_co2_activity`
  2319–2399，compact 输入由 `compact_safe_c3._activity` 保持原门。
  这解释供水恢复时仍无同化。
- `stomate_resp.f90::maint_respiration` 317–374 行在叶碳和 LAI
  均严格大于 min_stomate 时才产生叶维持呼吸，其余组织继续计算。
  `stomate_npp.f90::npp_calc` 332–387 行规定零或负可分配碳时，从
  储备承担损失；501–524 行原生负存量矫正可产生负维持呼吸。
  这两站首失败日并未出现负日 GPP，仍属于零分配路径。
- `lpj_gap.f90::gap` 231–244 行常数死亡率
  `dt/(residence_time*one_year)` 对占据 PFT 生效。
  `stomate_turnover.f90::turn` 577–655 行按叶龄及分数依次计算
  叶、根及果实周转，叶分数更新的分母条件为叶碳严格大于 0，
  不是大于 min_stomate。
- Fortran `src_parameters/constantes_var.f90` 177 行声明
  min_stomate=1e-8 是检测近零的 epsilon。
  `npp_calc` 570–588 行近零叶时保持原叶龄分数；
  `turn` 649–655 行正叶存量即重算分数，零叶置零；
  `stomate_vmax.f90::vmax` 197–310 行只为有效分数增龄，
  且只在总分数大于 min_stomate 时归一化，否则置零。
  这些真实边界没有要求所有存活 PFT 的叶碳一直大于 epsilon。
- 两站原有效 deck 的 `STOMATE_OK_DGVM=FALSE`、
  `LPJ_GAP_CONST_MORT=TRUE`、`OK_LAIDEV__00014=FALSE`、
  `SENESCENCE_TYPE__00014=none`、`LEAFAGECRIT__00014=730`、SLA 0.0153。
  `stomate_lpj.f90` 1224–1319 行仅在 DGVM 才调用 kill；建立新植株
  的条件是 DGVM 或非常数死亡率。在这组固定占据模式下，
  近零叶碳不能直接解释为 PFT 被杀死。

## 建议修复及后续验证

本次定位为 compact 动态域的缺失而非原始文件坏值。
建议单独实现静态占据且仍然存活、叶碳正但接近或低于 epsilon 的
源驱动动态分支。需要保持原有 C3 门、碳预算和组织周转，
按 npp 梯段的严格 min_stomate 门保留叶龄分数，
按 turnover 的正叶条件和 vmax 的有效总分数条件更新，不引入补叶或更改存量。
当前 `carbon_pilot.day` 的 `frac=masses/live[0]` 与
`migrate` 的无条件归一化需要与这几个源条件共同审核。
完全零叶、零心材、叶分数全零、负日 GPP 及其他不支持的分支应各自核实；
在已有严格正叶域内确保正常前向、源步长和 AD 的零改动结果。
需先在首失败入口用原 JAX 日碳内核和 Fortran 源逐过程验证，
再考虑独立新入口的后续运行。不能凭放松 `valid` 取得训练标签。
两站完整 6 年与原物理教师的逐日等价尚待独立检验。

## 复现与产物

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$env:PJRT_NPROC = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
foreach ($s in @('219.0-109.0', '221.0-107.0')) {
  conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.panel_domain `
    --root E:/ORCHIDEE-MAN-JAX --cache tmp/horizon_20261219/panel-domain/cache `
    --panel "$b/compact_20261219/panel" --site $s `
    --output "$b/shared_20261219/domain/$s-new" --cpu 16
}
```

最终诊断结果分别位于
`shared_20261219/domain/219.0-109.0/with-history/`、
`shared_20261219/domain/221.0-107.0/`，
219 首次较早版本证据保留于其父目录。两个最终脚本 SHA 为
`42a2c09a1573b7806a57b0e3e12a75fe548df7fc4d8f4fb0913725a64b36a298`，
诊断 NPZ SHA 分别为
`23f8241da002e9dd45fabd30c22c863b22de081831ef3d8cdaed81bb6f1e53ce`、
`7fb6babcedeb69539e68552f341a26f4236beeb2a5f169fcdb7b91de67a605a3`。
均重新核验通过，峰值工作集分别 754.73 和 756.37 MiB。
原合法前缀的日闭合完整通过，异常证据不进入训练。
四个轻量测试在 ORCJAX/CPU16 全部通过。

产生上述两次证据时，诊断脚本的本地工作副本使用 Windows CRLF 换行。
按仓库属性将其统一为 LF 后，脚本 SHA-256 为
`98b59d6b71cefeba4e06610a6c74908a0760b2dbd9b05584fc4f00712b5dc856`。
原始运行收据继续使用当时的文件字节摘要。
