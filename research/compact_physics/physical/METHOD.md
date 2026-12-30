# 统一 Compact 的独立物理入口与证据边界

本分支的目标是复现论文实际运行的 ORCHIDEE-MAN，当前支持固定占地的 PFT14 活体量和耦合水热研究。年链唯一积分入口为 [core.simulate](core.py)。完整 JAX 用于复用已核验的内核和独立交叉定位，运行中不读其轨迹，也不回退或拼轨。原有登记、冻结教师和训练入口保持原状。

## 独立运行

从原始气象和冷起静态场准备，过程判断无需站号。完整示例见 [direct.run](direct.py)，其中测试夹具按站号取有权限的材料，调用准备器时已只剩下物理输入。批量 [PaperAssets.bind](inputs.py) 在外层核定数据权限与摘要，同样调用 [station](station.py) 中的 core.simulate。两种读法不产生两份模型。以下为计算节点上的 Python 调用，要求 CPU、JIT 和 x64，适配使用论文时钟的新冷起。

```python
from pathlib import Path
from jax_orchidee.driver import orchestration as driver
from research.compact_physics.physical import independent as model


def original_forward(config, used_run_def, templates, forcing, output):
    context = driver.prepare_paper_1961_driver_context(
        config, year=1961, used_run_def_path=used_run_def, reference_run_dir=templates
    )
    args = model.prepare(context, forcing)
    folder = Path(output)
    folder.mkdir()
    results = model.simulate(folder, *args)   # strict
    return results
```

- 以 `configs/orchidee_man_250919.yaml` 和本次实际生效的物化 run.def 为准。读者模板、气象和静态场按 [drivers.cold_inputs](../global_validation/drivers.py) 准备。三项重启输入皆 NONE、TIME_SKIP 为零、1961 年首次进入时建群。模板只满足读者布局。不要把已有模拟值或任意保存的年界状态当冷起。独立调用需另记完整 Git SHA、软件环境、原始输入来源与摘要，默认写入 `code=local`，不签发部署凭据。使用独立空目录，遇拒绝保留原始错误及首步。
- [prepare](independent.py) 接受 1–50 个完整无闰年，令 D 为 365 乘年数。下表给出 `forcing` 字典的严格字段。风速取高度变换前的分量，年度 CO₂ 年内固定。绝对半小时步 k 从 1 起，date0=715765，年末 k=17520×年序号。次年首个水热步为 k+1，其首日碳量更新在 k+48。月内日序依源端点计算 `30*(month-1)+day`，第 48–95 步均为 2。此序列与无闰年的日索引不可互换。

|字段|形状及约束|
|---|---|
|zlev、zlevuv、u、v、qair、temp_air、pb、lwdown、swdown、ccanopy|[D,48] float64，按源驱动约定，气温为 K|
|precip_rain、precip_snow|[D,48] float64，各自为 1800 s 的质量 kg/m²，非负，不用温度猜测降雪|
|salinity、tide_height|[1]、[1,584] float64，绑定原格点静态场|
|istp、new_year|[D,48] 连续整数、[D] 布尔，仅每年第一天为真|

准备器核首步与原输入、材质、原参及 ARJV，并记冷起、时钟、静态与逐年输入摘要。入口再查状态与全期驱动摘要。单独使用时应由调用方确保各年驱动与原始数据源一致。批量验证还逐站核对名册与驱动凭据。完整 50 年需 `status=complete`、已验 18250 日、末步 876000、49 个年界及重启验读。较短的成功窗口只记 `probe`。未经许可的输入、拒绝、短算及程序失败各自留证，不用完整 JAX 状态续上。

## 适用范围

[冷起](../../monthly_coarse_graining/bridge_cold_column.py) 的 admit、[物理开关](../transition.py)、[水量开关](../source_water/contract.py) 和 [独立入口](independent.py) 的 validate_path 共同限制本次实现。[controls](controls.py) 可对已签章的配置逐份离线核对。检查覆盖本项目的论文配置族，尚未验证任意 run.def 变体。

- 单格点，14 个 PFT 仅第 14 个满面积，六个土块仅第 4 个有面积，USDA 1、2、3、4、5、7。矿质土 2 m 自由排水，11 个水文节点、32 层热学。土壤参考有机碳进入热学，水力 refSOC 关闭。初态无雪无冰，初温剖面需高于 274.15 K。此限制只适用于建群前的初态，后续降温用实际相态。
- 动态粗糙度，NLAI=20，四级叶龄。按有效值传 VCMAX25、MAINT_RESP_SLOPE_C、ALLOC_MIN、RESIDENCE_TIME、ARJV。时钟为 1800 s 与 86400 s。采用规定占地、LEAK、动态根权及显式雪。保留地下供水、淹水通气和盐度对光合的作用。
- 当前不支持混合林、额外有面积的土块、活动泥炭、饱和土、指定水位、基岩、外部 LAI、侧向洪泛、灌溉、池塘和动态植被。论文 READ_TIDE/READ_SALINITY 开启，TIDES 水文学和 OK_PC 关闭。584 个潮高用于通气控制，盐度用于生理约束，尚不能模拟潮汐抬升水位、潮沟交换或动态盐运移。单点不运行流域汇流。甲烷、另一活动层算法 newaltcalc 和分析自旋均关闭。
- 从 [水量监视器](water.py) 进入。默认 `strict` 仍拒绝原门限超限。明确要求 `mode="source"` 的科研对照依论文关闭的 CHECK_CWRR、CHECK_CWRR2、CHECK_WATERBAL 等，仅在有效状态和其余检查通过后核对两种有限事件。其一是无旧雪、无融水和升华且确实触发极薄新雪清除，需单独观测复放零变化。其二是无冰矿质底层第 2 或 50 档隐式负通量，源修正后排水为零，需查实际系数、原排水、修正和有符号残差。不能解释、冷起首日未经验证的雪事件、求解失败、非有限值等仍阻断。不调整通量或状态，保留每步告警与原严格判定。依据见 [九站水量复验](../source_water/README.md)。
- 本版只做物理科研评估，输出中的 teacher、release、gradient、assimilation 均为假。运行完成、原论文通过、水账、日量和状态配对、半小时监督是不同结论。

## 运行时序和精简边界

源目录为 `fortran_source/ORCHIDEE`。下列出处为当前论文路径，开关、额外行号和窗口判据见[越冬方法](../winter/METHOD.md)与[95 站方法](../renewal/METHOD.md)。物理内核与接口均按本分支实际检出核查，主树的图索引不覆盖研究检出。

|过程|来源和当前处理|
|---|---|
|水热时序和潮盐|src_sechiba/sechiba.f90 的 sechiba_main 997–1184，单点汇流条件见 749、1227。slowproc.f90 2498–2534，diffuco.f90 的 diffuco_main 446–584、光合 2839–2840。见 [transition.annual](../transition.py)，年首由活气生根库存重算淹水约束。|
|活动层、根区和供水|src_stomate/stomate_soilcarbon.f90 的 altcalc_DOC 2471–2576，src_sechiba/hydrol.f90 的 hydrol_var_init 4097–4143。共享 altcalc_doc、hydrol_nroot_from_humcste。年末保留公开 altmax，年初按源顺序重建根权、活动层内部字段、液水湿度和热容量。原 US、HUMREL 和雪土状态一起传入。供水影响下步气孔与光合，根权无法代替实际取水。|
|相变和显式雪|见 [activity](../activity.py)、[snow](../snow.py) 和 [phase_scan](../phase_scan.py)。雪率、存雪、液水、再冻、消融和年界分列。hydrol_soil 6316–6328 在冻结比例为零时也可有总水与液水末位差。统计须分清差值、同一步存在比例及同层超过零冰算术基线。年末同层判别见 [evidence](../renewal/evidence.py)，不能用气温或降雪率推断冻结。|
|极低叶碳与日更新|diffuco_trans_co2 2346–2347，src_stomate/stomate_lpj.f90 的 StomateLpj 949、1118、1237、1260、1556，stomate_npp.f90 的 npp_calc 383–386、499–531、544–588。保留微正叶、真零及有符号日 GPP。见 [decline](../decline.py) 与 [负 GPP](../../monthly_coarse_graining/negative_gpp.py)。零光合时的补记可能同时改变维持费用。|
|活体库存|12 个碳库、树龄、四级叶龄与占比共 21 项。按 [paired.stocks](../winter/paired.py) 的零起始下标，AGB 为 0、1、3、8、10、9、11，BGB 为 2、4、5，碳量 gC/m² 合计乘 0.02 转为 Mg 干物质/ha。BGB 含地下边材和心材，非单独根量。果实和储备计入活碳账，不混入 AGB/BGB。|
|凋落物、土壤碳和 DOC|src_stomate/stomate.f90 3248、3291–3314、3385–3409 的半小时调用，stomate_litter.f90 的 littercalc_leak 2731–2778，stomate_soilcarbon.f90 的 soilcarbon_leak 1672–1700。完整 JAX 的 stomate/integration.py 3963–4018 与 driver/orchestration.py 9344–9370 读写相关状态。Compact 保留活体死亡和周转、分层水热、根区、参考有机碳与活动层反馈。缺少逐层凋落物、动态土壤碳、DOC 及完整异养呼吸的积分和重启。不能用本次活体量结果推论 NEE 或地下碳平衡。|

[retained](retained.py) 复读两站的独立年末原生库。地下扩展应从逐器官死亡与周转的实际写入点、分层水热、原始半小时 LEAK 输入及年界状态接入，复用完整 JAX 的原过程，再做独立收支和重启。日总量无法逆推这些分量。此次没有建立新的地下过程。

## 窗口交接

[packets](packets.py) 版式 1 只用于物理窗口。[windows](windows.py) 生成切点并用独立恢复复核，[window_review](window_review.py) 检查连续对照和原监督超限。日内 k 为最后已执行的绝对步，`0 < k % 48 < 48`。恢复要求同一气象、日历、参数、静态场、光学参数、原始版本和初态摘要，并按完整状态原型逐项核类型、形状及数值有效性。

1. 原 13 个条件特征位置保留，末尾另加 `log1p(precip_snow)`。原始 `Snowf=precip_snow/1800`，单位 kg m⁻² s⁻¹，另存每步雨、雪质量。旧网络及其归一化未改，不能原样消费新增宽度。
2. 45 个柱状态之外，必须再有 liquid、frozen，[active](../../../jax_orchidee/stomate/soilcarbon_kernels.py) 的 alt、alt_ind、altmax、altmax_ind、altmax_lastyear、altmax_ind_lastyear，以及 [pack](../snow.py) 的 snow、snowdz、snowrho、snowtemp、snowheat、snowgrain、snow_age、snow_nobio、snow_nobio_age、snowliq、subsnownobio、grndflux、snowmelt、soilflxresid、temp_sol_add、ae_ns、gtemp。共 70 个状态数组，不能靠旧 45 项重建。
3. 带当日已发生的碳强迫、水热账本、冻结和统计前缀，湿度掩码严格为 shumdiag > 0。prefix 末个冻结剖面须等于实际切点。不得补零、漏记日内历史或第二次执行年首动作。使用签章文件并校验摘要，状态自洽检查不能替代文件来源校验。

这套接口不读取 Hybrid 的封存目标。配对只用获准的独立物理资料。局部干湿写读诊断不改年链，原参对照不能代替扰动、梯度或未来天气的验证。
