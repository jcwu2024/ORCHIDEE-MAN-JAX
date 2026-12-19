# 日内极干约束的独立对照

[日末水账](LEDGER_MODEL.md)在两个站点提高光合参数后仍然出现了耗水透支。本实验检验日内更新土壤水量、并据此约束后续光合和耗水，能否减少这种失败。只涉及训练前缀，不参加八个模型的正式空间选型。

## 模型如何运行

1. [dry_model.py](dry_model.py) 从日末总水量版本取得唯一初态、逐日网络记忆和热湿预测。网络仍每天更新一次，日内 48 个半小时保留原时钟和完整 20 层 C3 候选值。气动阻力和热交换用同一条轨迹的入步比湿、上步温度及预报温度恢复。输入中没有当天实际水流量、逐日教师值或站号。
2. 每天从记忆、前一天的有符号落地水、裸蒸发、蒸腾、湿蒸发计算一次[总出流曲线](ledger_decoder.py)。日内权重由每行天气编码线性得分经 softmax 产生，初始为均匀。某一步扣完实际蒸发、根吸后可用水为 V，当步权重为 t，日曲线为 Q。总出流为 t Q(V) + (1−t) max(V−容量,0)。第一部分按学习的比例分为径流与排水，额外溢出计入径流。这是一个可学习的时间分配假设。保持正的可用水时不可能排出比可用量还多的水。可用水为负时不作修补。日内储水随时在变，因此新旧出流可以不同。
3. [dry_exchange.py](dry_exchange.py) 在 48 步内只传递实际截留、结构阻力、蒸发、总水量和欠残余水标志。详情见[源过程](DRY_EXCHANGE.md)。对照和实验都计算水量，实验按[已核的标量近似](SCALAR_UNDER.md)关闭下一步供水和裸蒸发限制，保留暖露等有符号过程。跨日将最后一步实际量传至次日第一步。对同一步被关闭的光合，按原非活跃分支取零 GPP 和气孔导度、原结构阻力常数，不重新调用一次光合。水量够时仍由网络判断能否供水。
4. 采用 hydrol.f90 中 hydrol_soil 6699–6722、7159–7163 的欠水限制。该段注释中的生长胁迫没有直接清零赋值。另按 6674–6685，当前单活跃 USDA2 的 MCW 和 MCR 均为 0.057，欠水再分配后各节点均不高于萎蔫点，分层裁剪的生长因子应为零。此处置零的前提是该标量估计成立。土壤湿度诊断按 soil_wet_ns 的单土块汇总置零。其余温度和比湿仍由网络预测，分层含水量没有独立闭合。网络化出流、热边界和浮点门附近均有误差，不能视为原水热求解器的等价变换。
5. [独立评估](dry_assess.py)检查全部日内土壤最大最小值、日和半小时闭合、活体碳、时钟与终态，拒绝任何瞬时负储水。[训练](dry_fit.py)只在求损失时保留负值，以当天最小储水量代替原日末负水罚项。所有目标按完整 2190 日从初态自由运行。

## 不增加训练的对照

以相同的 ledger_w1 第 280 步权重分别运行 InitialOpen、InitialRestricted。八个预定站中一个原物理失败，余下七站各五条六年轨迹。

| 初始设置 | 成功轨迹 | 五臂全过 | 五个共同成功站 A | 同站 D | 成功轨迹平均核秒 |
|---|---:|---:|---:|---:|---:|
| 只改出流和日内记账 | 33/35 | 5/7 | 0.09600 | 0.06694 | 1.356 |
| 再启用极干门 | 35/35 | 7/7 | 0.08878 | 0.06764 | 1.322 |

关闭极干门，109 与 313 的 vc110 仍失败。启用后两者通过，35 条中最低的半小时水量为 113.743 mm，低于残余含水基准约 0.257 mm。日活体碳、日总水量、半小时土壤收支最大绝对残差为 1.924e−12 g C m⁻²、1.542e−12 mm 和 2.504e−13 mm，最长六年累积水差至多 2.365e−11 mm。在全部七站，A 为 0.122605、D 为 0.094550，基准累计 GPP 的站均绝对相对偏差 4.38%。170 个真实零光合日命中 125、漏 45、误报 127，其中 313 单站误报 99。水量可行改善了，但未证实调参响应更好。

另用 ledger_w0 做零反馈控制。在不让总水量影响网络且关闭极干干预时，原日账和新日内账共同成功的 32 条轨迹，逐日六项碳输出完全相同，另外三条均在 083 失败。两个出流算法的土壤储水量最多差 44.72 mm。该控制只验证了水量反馈断开时的碳输出隔离。

## 复算记录

使用 [SHARED_TRAINING](SHARED_TRAINING.md) 的环境和路径。初始评估均在 CPU2 串行运行。令 i 和 w 分别为是否激活极干门与是否启用水量反馈。pilot/initial_dry0_w0、initial_dry0_w1、initial_dry1_w1 的 run.json 摘要依次为 d68f66c559bb5eeb466605e20e03458a0b7b890cae67ccfa20ff2ad875ba2547、66d5085157c8471c113975cffa57a1b6ee5050689acaad00bc5bdae0b65c4b51、b4a1319ccd0b8d366faa9e362de3a421e61358c842b1880507cb79478388ac65。

~~~powershell
$a=@('--root',$root,'--panel',$panel,'--cache','tmp/horizon_20261219/cache','--prefix','8')
conda run -n ORCJAX python -B -c "from research.monthly_coarse_graining import dry_assess as a; a.run(a.InitialRestricted)" @a --cpu 2 --group train --fit "$x/pilot/ledger_w1" --output "$x/repeat/initial_dry1_w1"
conda run -n ORCJAX python -B -c "from research.monthly_coarse_graining import dry_assess as a; a.run(a.InitialOpen)" @a --cpu 2 --group train --fit "$x/pilot/ledger_w1" --output "$x/repeat/initial_dry0_w1"
foreach ($i in 0,1) {
    conda run -n ORCJAX python -B -m "$m.dry_fit" @a --cpu (4-2*$i) --years 6 --fit "$x/pilot/ledger_w1" --restrict $i --epochs 6 --rate 0.0002 --save-every 35 --output "$x/repeat/dry$i"
    conda run -n ORCJAX python -B -m "$m.dry_assess" @a --cpu (4-2*$i) --group train --fit "$x/repeat/dry$i" --output "$x/repeat/eval_dry$i"
}
~~~
