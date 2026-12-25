# D6 训练站逐日碳账复核

范围为已指定的 PFT14、恒定死亡、无转运的 D5 格式训练标签。原参数和各个扰动臂都用当臂实际的呼吸斜率与驻留时间。该脚本读取核过摘要的标签和相同输入，独立复算账目，不改变轨迹或入口。

## 物理依据

原始文件相对于 `fortran_source/ORCHIDEE/`。

- `src_sechiba/diffuco.f90::diffuco_trans_co2` 2550、2760–2769、2820–2842、2896–2897 中净同化最低可到 −Rd，弱光半小时可负。`src_stomate/stomate.f90::stomate_main` 3020–3033、3208 及 `stomate_accu` 9365–9387 保留符号。满覆盖时日 GPP 为 48 个半小时质量的和。事件按实际日诊断的严格小于零计数。
- `src_stomate/stomate_npp.f90::npp_calc` 294–386、447–478、499–530 中日 GPP 为 G，原维持需求为 D。G≤0 时仅储备扣 D−G，分配和生长呼吸为零。G>0 时可分配量 C=G−min(D,0.8G)，缺口按组织需求占比分摊。任何负库回补到 1e−8，回补额逐库从维持呼吸扣除。NPP=G−生长呼吸−校正后维持呼吸。即使 G 为负，校正后维持呼吸也可能为负。`jax_orchidee/stomate/carbon_kernels.py` 4000–4057 实现对应分支。
- `src_stomate/stomate_alloc.f90::alloc` 712–750、798–817 先约束叶比例，再以 1−叶−边材重算根比例，先前的 0.15 下限在此步之后不再保证。光限制 0.1、资源 1 时边材比例 0.875，叶比例 0.2，细根比例 −0.075。果实分走 2.5% 后细根毛分配 R=−0.073125C。负分配直接减少细根，只有正分配承担 28% 生长呼吸，因此总生长呼吸为 0.28×(C−min(R,0))。根分配为负与触发细根回补分别计数。
- `src_stomate/stomate_npp.f90::npp_calc` 542–588、644–652，`lpj_gap.f90::gap` 220–284，`stomate_turnover.f90::turn` 577–655、841–921。先把新叶加入最幼组，重算叶龄与比例，再扣常数死亡，按四组依次对剩余细根扣周转。储备只扣死亡。建群日取处方碳库作日账入口，维持需求使用建群前的空库；此处理对应 `bridge_cold_model.establish` 31–56，全模型总账另计建群输入。

## 入口与拒绝

D5 教师从 `compact_model.py` 217–219 走 `compact_carbon.py` 211–228，检查日 GPP≥0。直接放开此门仍会使 `carbon_pilot.day` 68–83 对负日按负税限算出负可分配量。旧 M96 的 `large_model.advance` 105–125 和 `signed_rooted.advance` 35–45 在 signed 模式走 `negative_gpp.carbon_step`，负日先扣储备后用零新增量结算；strict 模式延用非负限制。两路均经 `carbon_pilot.fractions` 30–48 保留有符号细根余量，`compact_carbon._valid_stock` 175–180 检查回补及周转完成后的库存。水文根权非负校验针对取水深度权重。

仅出现 unsupported daily plant transition 时原因未定位。原物理 `days.npy` 可用 `hybrid_run.audit` 按年复算 NPP 和总账，初值取各年签名记录的 initial。十列仅含总生物量，缺少分库。原物理同日负值单独记录为候选证据，需在首个失败日取紧凑模型自己的日 GPP、入口状态、检查项及日末状态确认。若需原物理逐库核对，最小追加证据为对应原物理年入口或既有日初重启、同一气象和参数下首个相关日的前后 12 库、维持需求、分配、回补、死亡和周转。遵守原门，任何无法取得上述证据的失败保留为未核准。

## 已通过的五年块

在 `multisoil_labels.read` 核对摘要后逐块调用。气象使用 `multisoil_input.load` 返回的同臂原驱动。上一块日末必须与本块入口一致。下例为原参数。实际分臂程序见 [expand_ledger.py](expand_ledger.py)。

```python
entry = start["seed"]
for end, meta, fields, state, one in multisoil_labels.read(folder, record, start["params"]):
    a = int(fields["clock"][0]) // 48 - 1
    row = expand_signed.audit(
        fields, entry, start["params"][3],
        air=np.asarray(days.air.temp_air[a:a+len(fields["clock"])]),
        slope=start["params"][1], weights=start["site"].geometry.root_weights,
    )
    entry = state.plant.carbon
```

多日复核中，最幼叶龄仅在长出新叶且新叶组有碳时更新。最初的独立诊断只对叶组质量筛选日期，漏掉了同一项里的新叶质量。319 站的前五年有 1376 个满足更新条件的日期，直接与 1825 日相运算时报维数错误。两者使用相同的日期索引后，319 和 101 两个旧训练站的首五年复核通过。四日正、零、负、正序列覆盖了这一分支。该错误不影响教师或网络前向。

另用六个合成日检验 NPP 子过程。固定维护需求和分配比例，逐项对比完整 JAX `npp_closed_update` 与混合碳算子的十二库死亡前库存、分配量、校正维持呼吸、生长呼吸和 NPP。日 GPP 从 −0.1 到 8，覆盖微负、零、储备不足、正分配和细根扣减。合成日只能验证记账，不能替代实站的完整物理比较。

全量复核从 48 步气温、11 层诊断温度、根权及日初库存重算各器官需求。取标签中的资源限制，复算分配、扣款、根和储备回补、维持和生长呼吸、根与储备日末量，核对日 NPP、总活碳变化、AGB/BGB。只传前三个参数时借用标签可分配量，仅对总账、根分配与生长呼吸、非正日储备净变化作部分复核。closed 仅代表已执行项目逐日绝差均小于 1e−8，另查 full_demand、invalid、原始来源及原门。first_failure_clock 为各项最早超限的半小时末时钟。碳通量单位为 g C m⁻² PFT，生物量为 Mg 干物质 ha⁻¹。合成测试见 `tests/test_expand_signed.py`。
