# 单份 M48 权重的十六站迁移预报

使用 [B15](BRIDGE_EXPAND_PROTOCOL.md) 已封存的十二个新增名额和原 B1 四个迁移站。同一份已登记的普通 M48 权重由 `bridge_trials.accepted` 核定。原八个长训练站或原八加新增训练站的实际窗口随收据保存。全部十六名额各自从原物理初态自主预报 1963–2010 年，保留严格、有符号两个入口和原失败原因。旧 B1 和 B15b 预测保持原样。

## 执行

在登记的研究树使用 ORCJAX 单逻辑核双精度。假设模型名为 `NAME`，种子为 43，输出路径固定。

```powershell
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_trial_transfer `
  --root E:/ORCHIDEE-MAN-JAX --cache <cache> --cpu <cpu> `
  --name NAME --seed 43 --reference-sha <B15a release SHA-256> `
  --output <bridge>/trials/NAME/transfer/43 --kind forecast
```

预报完成后使用同样的参数，将 `--kind` 改为 `readback`。它独立调用原 B15b 物理参考读取和原完整轨迹读回，核对原日值、时钟、状态、碳收支、同站物理参照及入口一致性。原 T 和六个分量与原窗口评分一致，每年库存和通量及四个窗口的年度误差从独立读回的轨迹生成。原失败与独立读回拒绝均保留。

## 文件和接口

原预测目录保存 run.json、complete.json 以及逐站原日至终态。读回结果另存于其 readback 子目录，包括以下 TSV。

- ATTEMPTS 包含全部 32 个站点入口名额、训练窗口、rank、原分组、物理与预测摘要及失败状态。成功者提供后 24 年 T、六分项、末年 AGB/BGB 对应真实值、预测值、绝差和有符号偏差，以及原碳闭合和负日量记录。
- TRAJECTORIES 包含每个名额逐年末 AGB、BGB 和年累计 GPP、NPP、维持及生长呼吸的物理值、预测值、预测减物理偏差。
- SITE_PERIODS 包含 first6、middle18、future24、full 各窗口的站级逐年 MAE、RMSE、bias、窗口末年有符号偏差和绝差。主窗口为 1987–2010 年。

后续汇总可调用 `load_summary(root, name, seed, ident, reference_sha)`，返回 `(tables, proof)`。它验证同一模型接受证明、封存预测与读回收据及三张表的摘要、分母、分组和状态，读取封存评分表而无需再次打开预测数组。调用者先完成自己的 ORCJAX CPU 双精度环境初始化。单纯在模型注册表加入其他候选不会改变已封存模型的评估源码摘要。

库存以 Mg 干物质 ha⁻¹ 计，年累计通量以 g C m⁻² yr⁻¹ 计。逐站和逐种子的配对及候选判断由后续汇总负责。
