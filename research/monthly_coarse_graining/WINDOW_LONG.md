# 固定长站原参数预报的读回与比较

对应 [WINDOW_PROTOCOL.md](WINDOW_PROTOCOL.md) 的时间外推问题。只接受标准六年 short 或延长训练 extended 的第 730 步封存权重。
核对原 29 个完整训练站及实际训练窗，使用同一个已核验模型的原严格 Rooted 和有符号日碳 Signed 两种自主预测入口。

原十个固定名额依旧包括旧 021、189、083、313 和新增六站。主分析为 021、189、313、273、115、331、009、193。
249.0-111.0 保留为额外六年训练站，已有 48 年原配置物理参考仍用于诊断。083.0-113.0 保留原长期物理失败及其既有失败原因。
所有实际预测都由 C108 1962 年末完整初态和原参数开始，连续运行至 2010 年末。后 24 年的物理参考只供评分。
输入准备使用原 [LONG_PANEL](LONG_PANEL.md) 与 [SCALE2_LONG_RESULTS](SCALE2_LONG_RESULTS.md) 封存物理收据，
先重新核对初态、气象、物理原配置与旧六年前缀、完整源时钟和有效性。新部分标签站 249 的原配置接纳证据独立核对。
两个预测入口均只得到相同的原物理初态、参数、气象及已封存权重。

## 运行与产物

正式执行时从研究工作树启动，下列命令的 CPU 编号和结果位置取对应组的已登记值。

```powershell
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.window_long --root E:/ORCHIDEE-MAN-JAX --cache tmp/window29/long --cpu <cpu> --fit <fit> --output <output>
```

每次只评估一个 short 或 extended 权重。记录每站原物理来源、原参数、两个后端成败和失败原因，
分别保存两个后端的完整逐日诊断和终态数值包，每个站还留有一份物理六量、有效性及逐日源时钟的数值包用于计算复核。
各后端的 attempt.json 在预测结束后签入该组 run.json，整个评估由 complete.json 的 SHA-256 封存。
共同成功的两个入口沿用原 signed_audit.compare_success，检查逐日与终态离散值、浮点 1e-8 容差和零光合门控，
保留任何不一致或单入口失败。

## 评分字段

同站同目标窗口采用 shared_score.periods 及 FLOOR。四个通量用月均日量，两个库存用年末库存。
每个指标的尺度为该窗物理原配置相应序列的均方根与原下限中的较大值。
六项归一化均方根误差等权平均，定义为 T。日量、各窗累计通量、库存终点、有符号差与零日诊断同时保留。
评分只在预测完成后切片。

- sites[站号].backends[后端].periods 中包括 first6（1963–1968）、middle18（1969–1986）、future24（1987–2010）及 full（1963–2010），另有 annual 的逐年同式结果。
- 每窗输出 T、components、scale、raw_rmse 和 stock_end_error，并保留 raw physical/predicted/error、daily_mae、daily_rmse 与零日统计。
- summary.main[后端].periods 是成功主站等权均值，明示成功和失败站名单。summary.common_means 汇总两个入口共同成功站，
  summary.common_parity_passed 另列通过共同数值检查的站。
- summary.additional 单列 249，summary.original_physical_failure 保留 083，summary.comparison 保留共同成功核对及各类失败比较计数。

后窗的 T 为主指标，其他时间窗为漂移诊断。主站汇总保持固定八站的名额分母，失败站不具有数值误差评分。
本入口只做两组中单组的原参数自主预测与评分，跨组的站点配对解读由共同的实验汇总程序完成。
