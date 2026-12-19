# 189.0-093.0 首24年 GPP 低估与几何层门分叉

## 范围和原轨迹控制

固定训练站189.0-093.0、base参数臂、1963–1986年，原1962年末物理
重启和同一长窗天气。同一原结构的独立预测 `cohort/joint`（全站6年
联合训练，第730次更新）和 `cohort/span24`（从该权重对3站24年、
五个训练臂持续全反传，第120次更新）均为冻结模型。原物理参考来自
`long_labels/labels/189.0-093.0/base.npz` 的已有24年标签，原预测
回执来自 `long_assess/{joint,span24}/189.0-093.0.json` 以及原保存
的对应训练前6年base预测。仅打开该训练站base数组及对应回执。

从原重启按原 `daily_run.block`（1095日连续段，无跨段生物重置）
分别重跑两模型，首6年保存的全部原日字段和末状态与新运行最大差
joint 4.55e-13，span24 日字段4.56e-13、末状态3.41e-13；全部
离散字段相同。24年每一年六列原观测汇总与冻结独立长窗回执最大差
分别5.12e-13和1.14e-12。原长窗回执只保存逐年指标，未将未保存
的24年逐日原数组当作参考。新增 trace 调用原
`daily_reduced.advance(trace=True)`，两模型全8760日所有共同日字段
及全末状态均与本次原公开入口逐元素完全相等。另在连续归因代码内
使用零替换掩码，全部8760日及全末状态亦逐元素相等。

逐日原物理入口库存、真实GPP、供水及土壤诊断量通过原
`compact_carbon.fold`、`maintenance_parts` 和 `carbon_pilot.day`
条件重建原预算，21维库存及日呼吸/NPP最大差5.69e-14，两个预测的
对应原预算与其日碳轨迹最大差均为0。这一控制允许在原入口条件上
审计各碳池分配、呼吸泵出、死亡及周转。所有原检查和闭合保留。

物理与两个原预测均无零GPP日。24年物理GPP为21059.519 gC/m²，
joint为14636.894（−30.50%），span24为14706.657（−30.17%）。
对比年度轨迹如下（LAI为年内日入口均值）。

| 年 | 物理GPP | joint GPP | span24 GPP | 物理LAI | joint LAI | span24 LAI |
|---|---:|---:|---:|---:|---:|---:|
| 1963 | 897.26 | 898.21 | 898.86 | 1.9233 | 1.9255 | 1.9244 |
| 1964 | 507.76 | 465.24 | 468.77 | 0.8382 | 0.8022 | 0.8061 |
| 1965 | 570.60 | 434.38 | 434.39 | 0.7881 | 0.5987 | 0.5986 |
| 1979 | 1093.83 | 478.00 | 478.46 | 1.7231 | 0.6689 | 0.6709 |
| 1983 | 1487.87 | 971.12 | 1003.31 | 2.3279 | 1.3459 | 1.4024 |
| 1986 | 1547.75 | 1324.45 | 1335.12 | 2.3749 | 2.0995 | 2.1049 |

## 初始分叉为0.7023119262处的源光学层门

主原 `fortran_source/ORCHIDEE/src_sechiba/diffuco.f90::diffuco_trans_co2`
2215 按指数公式生成固定LAI级别，2524 仅在 `laitab(jl) <= lai`
时计算该层，2820–2825 将整层同化及导通按
`laitab(jl+1)-laitab(jl)` 累加。主JAX
`jax_orchidee/sechiba/diffuco.py::diffuco_c3_canopy_layer_integrals`
2903 `layer_active=assimilate & (laitab[:-1] <= lai)`，2942附近
整层求和。源C3活动的LAI>0.01、水供给和光照等门另见原2346–2364。
该站24年内此低LAI域的活动门并未整体关闭。源几何层数却是离散的，
即使两轨迹都有正GPP，也能丢失一个或多个完整层。

冻结站点实际光学级别开头为0、0.10175301、0.21997315、
0.35732535、0.51690585、**0.7023119262139867**、0.91772306等。
物理24年最小日入口LAI 0.7060962539488446，始终超过第六层
开启阈值0.7023119262139867，对应叶碳阈值45.9027402754 gC/m²。
最低物理叶碳距该阈值仅0.24734 gC/m²。两个预测的首次跨入5层
形成于1964年后半季，且当日其他实际入口基本一致。

| 模型 | 首次跌破第六层门 | 物理LAI | 预测LAI | 原GPP（物理/预测） | 只替换物理面积所得GPP |
|---|---|---:|---:|---:|---:|
| joint | 1964第246日，总611日，clock 64368 | 0.715992 | 0.702156924 | 1.374758/1.082603 | 1.369246 |
| span24 | 1964第250日，总615日，clock 64560 | 0.714994 | 0.702292448 | 1.368585/1.081747 | 1.367314 |

同一日前一年中亦有少量其他层的短暂不一致。1964第246日（joint）
是首次跌破这道之后物理始终保留的第六层门。joint首次持续30日
累计GPP低估超过10%为1964第259日，首次超过20%为第274日，
叶碳低于物理10%为第297日。span24分别推迟4、4及3日。故初始
叶碳小偏差早于大的GPP滚动误差，不可把低叶碳仅视为GPP错误的结果。

1965–1975每年物理均6层，两预测每年均5层。此后物理继续增加层数，
1979物理9层、预测5层，至1986物理11层、预测10层。相同光学层
数日的净累计GPP缺口joint仅0.13327、span24为−2.25897 gC/m²；
不同层数日分别缺6422.492和6355.121。相同层数时局部仅替换
物理LAI及相应veget的GPP最大变化为1.33e-15。此结果直接验证了
原离散光学积分的效应，不是由LAI与GPP之间相关性得出的归因。
净累计差可能抵消逐日正负误差，不能当作绝对误差分解。

## 固定入口的局部GPP替换

每半小时用原 `daily_canopy.evaluate`，固定同一天气、每日日初的
相应预测植物状态与预测入步湿度，逐项仅换指定真实物理输入。源
盐度、站点参数和原光学公式完全保留。所有预测输入的条件控制在
全部8760×48=420480个半小时的GPP及gs逐位相同，
活动及GPP零标记完全相同。全物理条件的原半小时GPP最大差1.58e-14，
活动和零标记同样完全相同，原raw gsmean最大差1.64e-7，保留其超过
原1e-8绝对门的证据。下表均为24年累计GPP，固定预测日入口的条件
替换不改变下一日生物库存或网络记忆，故不当作连续轨迹效果。

| 物理条件替换 | joint | span24 |
|---|---:|---:|
| 无替换 | 14636.894 | 14706.657 |
| 全物理入口 | 21059.519 | 21059.519 |
| humrel（水供给活动量） | 14652.147 | 14682.925 |
| qsurf（表面湿度/VPD） | 14726.975 | 14797.946 |
| LAI及veget | 20274.641 | 20327.599 |
| Vcmax | 14528.331 | 14614.228 |
| temp_growth | 14636.894 | 14706.657 |
| 年度淹水乘数 | 15146.159 | 15201.632 |
| humrel及qsurf | 14742.710 | 14774.083 |
| LAI、veget、Vcmax、temp_growth | 20121.353 | 20197.775 |
| 植物条件及年度淹水 | 20909.615 | 20965.025 |

joint仅替面积弥补缺口5637.747 gC/m²（87.78%），仅替淹水
弥补509.265（7.93%），直接替两组入步湿度弥补105.816（1.65%）。
span24结论近同。各项条件替换发生在不同生理输入组合，存在相互
作用，比例不应相加作为唯一分解。Vcmax真实替换反而略降累计GPP。
源增长温度 `temp_growth` 每日预测和物理逐值完全相等，因为其
记忆使用同一强迫空气温度及原`relax`，故此处替换无变化。真实土温
不同，仍可通过维持呼吸和氮代理资源间接影响库存。

源潮淹控制是年度 `diffuco_main` 445–622 的根系通气更新，
PFT14在2834–2840把控制值直接乘入同化。因此同日仅替潮淹的结果
可同时由原GPP乘真实/预测潮淹比例核对。预测高低差在1965年仅
0.6710561/0.6699582（物理/joint），1979增至0.7953447/0.7480355，
1986为0.8409021/0.8286659。独立JAX `mangrove_control_inundation`
根据日初 stilt、pneumatophore 库复现各年度真实和预测控制值最大
差1.11e-16。源525–539计算两类地上根存量和高度，541–572的
生物量饱和与露出高度比例形成通气量，578–584由缺氧形成乘数。
实际源站参数`agb_agr_ven_all_st=200`、`agb_agr_ven_all_pn=40` gC/m²，
`control_inudate_min=0.5`。物理在1983年入年两类库230.58/46.12
均超过通气生物量阈值，两预测则约125/25，至1986年仍未达阈值
（joint 191.92/38.38，span24 195.27/39.05）；两类高度上限全24年
均未触发。这是随前期叶碳和全植株积累而演变的后期正反馈因素，
并无1964年首次分叉处的自身阈值跨越。

## 跨层前的细小叶碳漂移与土壤资源代理

1963年物理GPP累计897.2575、joint累计898.2118，NPP
21.7641/22.6196，AGB年末7.38952/7.38588 Mg/ha，聚合量十分接近。
然而原物理年末叶碳82.21968，joint 81.23517，span24 80.94246
gC/m²。前365日两预测的小叶库偏差已经存在，尽管GPP累计和AGB
指标几乎一致。首层门前的原预算逐日相加并用实际叶库差核对，
得到下列带符号贡献（预测减物理，以gC/m²表示）。

| 首次跨门前 | joint 610合法日 | span24 614合法日 |
|---|---:|---:|
| 叶新分配减少 | −1.178071 | −1.318982 |
| 叶组织维持泵出减少 | +0.443084 | +0.808063 |
| 叶补库 | 0 | 0 |
| 叶死亡减少 | +0.006994 | +0.005641 |
| 叶周转增加 | −0.176239 | −0.324912 |
| 合计实际跨门入口叶差 | −0.904232 | −0.830190 |

源 `stomate_season.f90` 747–772 更新月土温和土湿记忆，590–598
更新周供水；`stomate_alloc.f90::alloc` 676–698 由周供水、加权月
土湿及土温的Q10构造代理资源 R=min(limit_W,limit_N)，并非独立预测
土壤氮质量。714–723、739 将R和光照组合形成根、边材、叶分配，
叶为受限残差。`compact_carbon.py::carbon_step` 和
`carbon_pilot.py::fractions` 保留这些原过程。在前期较大LAI下，
过高R使更多边材分配、叶分配落低。1963前90日内真实资源明显受限，
例如第31–60日物理R=0.7287、joint=0.9692，原叶分配比例
0.2433/0.2032；同段原叶新分配3.22/2.73 gC/m²。

独立从原重启及物理逐半小时标签只重建季节记忆，原
`limit_w`完全相等，`limit_n`及R最大差3.89e-15；从真实预测trace
的月土诊断与周供水记忆重建对应预测R最大差7.99e-15。前各自首次
跌破门前，真实/预测加权月土湿、温度及资源的实际比较如下。

| 窗口内平均量 | 物理（joint窗口） | joint | 物理（span24窗口） | span24 |
|---|---:|---:|---:|---:|
| 加权氮代理月土温 K | 298.6921 | 298.5698 | 298.6820 | 298.9525 |
| 加权氮代理月土湿 | 0.950527 | 0.990728 | 0.950848 | 0.993162 |
| 氮温度因子 | 0.992989 | 0.991898 | 0.992595 | 0.999031 |
| 周水限制 | 0.979280 | 0.987690 | 0.979415 | 0.990595 |
| 氮代理限制 | 0.943518 | 0.982644 | 0.943445 | 0.992196 |
| 最小资源 R | 0.942833 | 0.979162 | 0.942765 | 0.989231 |
| 叶分配份额 | 0.254121 | 0.249563 | 0.254331 | 0.248809 |

只在已计算预测日资源公式中分别替换一个物理限制因子，joint窗口
换月土湿后的R降至0.941632，换月土温后的R仍0.980181，换周供水
为0.968196。span24分别为0.948474、0.983042、0.976221。由此
前期结构化资源偏高主要是模型对氮代理所用月土湿的高估，span24
的同类偏差还大于joint。它与用于C3的直接humrel不同；预测可能
对光合供水量近似正确而通过碳分配代理写入长期叶库偏差。

在每个真实跨门前预测日初碳状态固定，独立替换某项真实输入，原
`carbon_pilot.day`每日本地末叶差逐日求和。无替换局部末叶与预测
轨迹最大差2.85e-14。这些是累积的条件日局部变化，不接续替换后的
叶状态，也不将不同条件的贡献强行相加。

| 固定预测库存上的局部替换 | joint累计末叶变化 gC/m² | span24累计末叶变化 gC/m² |
|---|---:|---:|
| 物理R | +1.135225 | +1.322853 |
| 物理根区热维持系数 | −0.669385 | +0.286518 |
| 物理日GPP | +2.141199 | +0.577989 |
| R和根区热系数 | +0.466130 | +1.610347 |
| 三者 | +2.583955 | +2.166223 |

其中仅换物理R产生的叶新分配变化分别+1.135260和+1.322893，
足以说明该分配路径量级与原1gC左右的前期叶差一致。根区土温和GPP
也有贡献且两预测方向与量级不同。R过高是实测重要上游贡献，不能
由条件逐日求和断言单项独立改变必然恢复长轨迹。

## 连续替换与分支非线性

复用 `train_attribution.block`，从旧重启每半小时采用物理的对应
已归档结束值（h/q按原步移位），其他网络输出和状态按原模型自主
递推。在24年内仅使用单独h、q、growth、soil（原土温/土湿诊断
共同替换）及全部五组快态替换。无替换完整逐日控制如前。全部
替换两模型结果均恢复原物理累计GPP21059.519，全21库存最大差
2.85e-12，全部其他日域门/碳闭合通过，原年度淹水从替换后的
真实生成植物递推。raw `gs_sum` 最大差2.24e-7超原1e-8绝对门，
作为唯一日字段失败保留，不能宣称全字段逐位等价。

| 连续置换 | joint累计GPP | 首次低于0.702门（总日） | span24累计GPP | 首次低于0.702门（总日） |
|---|---:|---:|---:|---:|
| 无替换 | 14636.89 | 611 | 14706.66 | 615 |
| humrel | 14671.50 | 631 | 14680.59 | 618 |
| qsurf | 14767.07 | 616 | 14850.79 | 621 |
| growth | 14266.39 | 624 | 14669.69 | 629 |
| soil温度与湿度 | 13431.96 | 653 | 18283.95 | 无 |
| 全部快态 | 21059.52 | 无 | 21059.52 | 无 |

单独替换soil对joint只将初次跨门推迟42日，后来预测仍进入5层
且更长时间维持低LAI，累计GPP反而降低；span24相同替换保持
最小LAI0.7041597，避免首次5层分叉，1965年GPP567.34趋近物理
570.60，但1979年物理9层、该替换平均6.34层，GPP仍明显不足。
两模型全部快态替换都恢复真实正叶轨迹，确认原碳方程和年度更新
在相同真实快态入口下足以再现物理结果。单一因子替换不同结果显示
接近离散层门的扰动可能改变长期路径，不能依据joint单独soil反事实
的负效应否定已实测的资源分配误差，也不能把全误差指定给soil。

## 24年完整梯度仍难消除跨门误差

在两个真实首次跨层日的原预测气象和入步h/q、Vcmax、temp_growth、
潮淹条件固定，仅改变LAI（veget按原`1-exp(-LAI)`同步）至
0.7023119262139867±1e-6。真实原C3单日函数的数值和JVP/VJP为：

| 模型 | 门下GPP | 恰在门/门上GPP | 跨层有限变化 | 原LAI与两侧局部 JVP/VJP |
|---|---:|---:|---:|---:|
| joint | 1.0826028980 | 1.3692460947 | +0.2866431966 | 全为0 |
| span24 | 1.0817470665 | 1.3673141243 | +0.2855670578 | 全为0 |

恰在阈值按原 `laitab <= lai` 选入上层。两侧局部导数为0与同日
实际面积替换只在层门不同才改变GPP一致，跨门有限变化不由门内
局部LAI导数表达。恰在门的程序分支AD输出同为0，那里没有通常的
数学可微导数。原全反传仍保留叶库存对死亡、周转、维持、Vcmax、
快态特征及年度通气的其他间接连续路径，也保留训练库存误差梯度。
因此此机制说明完整长梯度难以直接表达未来一个新层的收益，不证明
优化的唯一障碍或整条叶碳敏感性全为零。

原 `daily_joint.carbon_terms` 的库存监督为AGB、BGB逐日和年端；
日/月/年流量也是聚合量，未直接监督光学层编号、叶库或年度潮淹。
`daily_fit.loss_terms` 的快态监督包含供水、表面湿度、增长水、
土温及土湿诊断等，未直接监督氮代理R。`span24`使用3站×5臂，
8遍训练共120次更新，Adam学习率1e-4、batch1、emphasis1；189
base仅在本轮被选8次。该臂前一次与最后一次记录训练loss
1.72041/1.69139，重新评估冻结轨迹首24年五项碳损失均值
joint 1.64523、span24 1.61550（降低1.81%）。叶分配前期偏差
与resource偏高仍存在，首次光学门只推迟4日，累计GPP提高69.763
gC/m²（真实24年累计的0.331%）。这些冻结训练证据只支持局部
改进幅度小且未跨离散分支，不能据此把未改善归因于某一具体更新
策略或声称更长训练一定失败。

## 复现与交付证据

执行环境为既有ORCJAX（Python 3.11.15，JAX/JAXLIB 0.10.1，
NumPy 2.4.6，Windows AMD64 CPU，x64、JIT、单线程），解释器
`C:/Users/admin/.conda/envs/ORCJAX/python.exe`，包入口位于
`C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX/jax_orchidee/__init__.py`。
四阶段执行时Git HEAD均为 `95a165c1f42fb8559ff31d06e4b5cd28ee32abfd`，
物理源树 `6219279e75803ed1d36847771e56e18689a55001`，运行物理源
SHA-256 `b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`。
诊断均在现有研究checkout中执行，未改动原物理过程、模型权重、
标签或原评估文件。原图索引为main旧版本，缺少对应研究文件且
Fortran源有排除项，以下机制依据为实际研究checkout及Fortran
源的直接核对。

固定站点病例SHA-256
`8b5603b4fda5bba05b9e3fb59ae3fe81613780bbf14e29083ba33ba52aac48e1`，
物理base标签SHA-256
`49ee0217d7d16ab367172cf82faac46fb90796f0c021b29c8b3aa9388d9dac8f`，
joint权重（第730次更新）
`dfae9df2664c4912e5f566a77704ea83d73c9474bd312b5b6e91dcd7771ba300`，
span24权重（第120次更新）
`9ce6cccacd6a50c0a365c0499d73516c61f8d89359734494f681fe0163c524ab`。
各阶段 `run.json` 另记录输入、重启、程序参数、模块哈希、控制、
运行环境、实际命令及产物SHA-256。结果位于
`E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/long_transition/`，
四个阶段的回执均complete=true，9个数值NPZ产物均重新读取并核验哈希。

| 阶段 | CPU秒 | 峰值MiB | run.json SHA-256 |
|---|---:|---:|---|
| baseline | 42.66 | 904.31 | a2066fa06fd83a147e7256e2099c26092ae70212435c7a86f7348f4e44dde64d |
| continuous | 27.19 | 682.04 | 2fac29a8ec684d75637486b7fd1154ef6bbf4dda63dfef2c197a59fb48454ad2 |
| layers | 7.30 | 568.34 | 3a39a267fa4d46ff91a897f907a2ed5cf2a6a7944aa412ba5a4100a0126da352 |
| upstream | 3.95 | 499.44 | 026f7a7cbc713b04053bc132ccba8e848090b564bf1cba44f35f31977d05e9bf |

诊断脚本为逐阶段累加实现。baseline、continuous执行版
SHA-256为
`01a9992524e9959b88cb8a1b1b9abe790b77ff769737eb95941673d60747d331`，
layers执行版为
`8b049e36da5a25a3f2b07e954cb5c0dae18ab9ebc9ed89e780eabb089c7a4b62`，
这两版保存在结果目录 `source/long_transition-<sha256>.py`。
当前脚本也是upstream执行版，SHA-256为
`85b6a9f6379081bc5c9af28841546d5b4ee6fb5be3d85c7220a6c76ca8ec2f2c`。
脚本当前保留此前四阶段的全部入口。

从上述研究checkout，以下命令使用新的结果目录复算，缓存位于
现有忽略目录 `tmp/`。每个运行均需9GiB以上可用虚拟内存，
固定CPU14且峰值限制1.6GiB。

```powershell
$x='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219'
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:JAX_PLATFORMS='cpu'
$env:JAX_ENABLE_X64='1'
$c='tmp/horizon_20261219/long-transition/cache'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_transition --root E:/ORCHIDEE-MAN-JAX --root-results $x --cache $c --output "$x/long_transition/repeat-baseline" --cpu 14 --stage baseline
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_transition --root E:/ORCHIDEE-MAN-JAX --root-results $x --cache $c --output "$x/long_transition/repeat-continuous" --baseline "$x/long_transition/repeat-baseline" --cpu 14 --stage continuous
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_transition --root E:/ORCHIDEE-MAN-JAX --root-results $x --cache $c --output "$x/long_transition/repeat-layers" --baseline "$x/long_transition/repeat-baseline" --continuous "$x/long_transition/repeat-continuous" --cpu 14 --stage layers
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.long_transition --root E:/ORCHIDEE-MAN-JAX --root-results $x --cache $c --output "$x/long_transition/repeat-upstream" --baseline "$x/long_transition/repeat-baseline" --cpu 14 --stage upstream
```

在同一环境和CPU、线程设置下执行
`tests/test_monthly_long_transition.py`，7项测试通过（6.49秒、
峰值566.93MiB），Ruff check和format --check通过。测试文件
SHA-256为
`403b963924af66f1be82eed37a9f7c1eb484ade764563f199593a8fb4d47a53e`。
测试命令如下。

```powershell
conda run -n ORCJAX --no-capture-output python -B -c "import psutil,sys; p=psutil.Process(); p.cpu_affinity([14]); import jax_orchidee,pytest; print(sys.executable,jax_orchidee.__file__,flush=True); status=pytest.main(['-q','--basetemp','tmp/horizon_20261219/long-transition/pytest','tests/test_monthly_long_transition.py']); print('peak_mib',p.memory_info().peak_wset/2**20,flush=True); raise SystemExit(status or int(p.memory_info().peak_wset/2**20>=1.6*1024))"
```
