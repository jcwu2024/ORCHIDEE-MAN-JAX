# B7c 原开发站和 48 年复验

依据 [B7c 冻结协议](BRIDGE_EXCESS_TRANSFER_PROTOCOL.md)，先核对 B7a 两个末步与 B7b 独立读回，确认 B7b 58 站均通过且 A、D 达到判据后，才打开本轮原开发和长期参考。B7b 独立读回报告 SHA-256 为 `aea9d23226be02418bbe2db56c3dd052fe5decc0f7e17eefddbbc6aec8a37155`。沿用 B5 原有开发七站、三种参数配置、48 年原八站及其三选一代价。主干由原 M48 延长模型的 34,512 个权重构成，附加各自种子的 1,178 个 `coupled` 末步权重。预测只接受原初态、气象、四个参数和冻结权重，自主生成的步末地表比湿传给下一半小时。沿用原日界、年界和植被判据，严格为主，有符号入口单列。

主干原联合训练每种子 1,450 步、2,900 条完整轨迹、24,600 站年。B7a 输出层使用 58 站各五组的前四年、每日两个采样时刻，每轮 846,800 个时刻，20 轮、14,600 步。主干在此前已训好，输出层在已知的条件轨迹上单独训练。两者的训练材料、权重与成本见 [B7a 结果](BRIDGE_EXCESS_RESULTS.md) 和 [本次计时](BRIDGE_EXCESS_C_TIMING.tsv)。

## 结果

严格和有符号两入口的 7 个开发站均完成三个配置。48 年八个主站亦均完成。229、083 原物理失败名额保留。下表给出严格入口同种子、同站配对的原方案和 B7 更新值。A、B、D 与 T 采用原标准化评分，末年两库为平均绝对误差，单位 Mg dry matter ha⁻¹。

| 种子 | A | B | D | D 下降站 | T | T 下降站 | AGB MAE | BGB MAE |
|---|---|---|---|---:|---|---:|---|---|
| 43 | .100571 → .101765 | .101952 → .101250 | .081254 → .082097 | 3/7 | .207396 → .215532 | 5/8 | 11.391 → 11.224 | 3.656 → 3.610 |
| 71 | .111124 → .108089 | .114635 → .112383 | .080869 → .081558 | 4/7 | .223178 → .220416 | 7/8 | 14.600 → 14.167 | 4.914 → 4.794 |
| 站内先平均两种子 | .105847 → .104927 | .108293 → .106816 | .081061 → .081827 | 4/7 | .215287 → .217974 | 6/8 | 12.995 → 12.696 | 4.285 → 4.202 |

两种子的原参数误差 B 均减小，参数响应误差 D 均增大。两种子 D 的主要恶化均来自 321（分别 +.006343、+.022681）。43 的长期 T 恶化主要在 193（+.070127）和 273（+.022888），71 的 T 在七站下降。两种子末年 AGB、BGB MAE 均进一步减小。71 满足长期 T、站点数和库存条件，43 未满足 T 均值下降。两种子均未满足开发判据。有符号入口判定一致。因此未达到预定的替换基线资格。[完整逐站及去一站](BRIDGE_EXCESS_C_SITES.tsv) · [配对统计](BRIDGE_EXCESS_C_PAIRS.tsv) · [逐种子门限](BRIDGE_EXCESS_C_GATES.tsv)

汇总以同站两种子都存在的预测计算站内均值，继而对站等权。两种子 D 配对均值的去一站变化范围为 −.001525 至 +.001614，T 为 −.002301 至 +.005321。八个长期主站属于原训练地点的时间外推范围，开发站属于反复使用的开发材料。

## 原参误调与实际物理后果

两种子在真实原参数时均仍有两个误调站。163 仍误选 `mixed_lo`，321 仍误选 `mixed_hi`，其余五站保持原参数。两段原物理代价的改变也未改善。对真实改参目标，严格入口两个种子的原代价均保持 13/14 选对，物理后窗 13/14 改善、1/14 变差。共同物理残差下，真参数均正确保持，改参选对数在 43 由 13/14 降至 12/14，在 71 为 12/14。

| 站 | 原代价选中的错误参数 | 原物理前三年代价增加 | 原物理后三年代价增加 |
|---|---|---:|---:|
| 163 | mixed_lo | 51.7686 | 855.5535 |
| 321 | mixed_hi | 202.2802 | 397.9564 |

两种子的上述错误选择及物理后果在更新前后相同。共同残差使两站的真参数选择均恢复为原参。逐目标实际选择、代价项和物理回代均封存，包含失败、保持原参及配对分母。[逐目标选择](BRIDGE_EXCESS_C_CHOICES.tsv) · [按站组选择汇总](BRIDGE_EXCESS_C_DECISIONS.tsv) · [三种候选代价与分解](BRIDGE_EXCESS_C_TERMS.tsv)

## 同输入和完整性

021 的六年原参数控制，两种子各运行原严格、原有符号、附加层关闭的两个入口、附加层开启的两个入口。关闭新通道后原逐日字段与终态逐字段最大绝差为 0，冠层导度辅助诊断的最大绝差也为 0。开启新通道的有符号入口与 B7b 已封存档案共同可读的逐日六量、时钟、全部终态逐值相同，其碳收支和日符号核对通过。开启后的两个入口控制最大绝差分别 1.82×10⁻¹²、2.73×10⁻¹²，导度诊断绝差分别 8.97×10⁻¹⁴、1.31×10⁻¹³，均小于连续量门限 10⁻⁸。[控制小表](BRIDGE_EXCESS_C_CONTROL.tsv)

两种子共 136 个新预测名额，119 条完成。开发域新成功 84 条，包含两个入口各 7×3×2 条，长期新成功 35 条。原物理失败名额 16 条，科学失败 1 条。新增失败是 43 的附加长期站 249，严格入口在源钟 159648 停止，当日日光合 −5.00841676×10⁻⁵。有符号入口在同一时钟给出同一负值（绝差 5.74×10⁻¹⁶），能完成全部 48 年。71 的 249 两入口均成功。249 按协议单列，长期主组仍保持原八站。所有 59 次严格和有符号共同成功的原始日值及终态对比通过，最大绝差 9.09×10⁻¹²，最大冠层导度诊断绝差 1.94×10⁻¹³。按原读回门限逐条核对时钟、日值、终态、碳收支、原物理参考和后验评分。[全部尝试](BRIDGE_EXCESS_C_ATTEMPTS.tsv) · [开发结果](BRIDGE_EXCESS_C_DEVELOPMENT.tsv) · [末年库存及长期附加站](BRIDGE_EXCESS_C_ENDPOINTS.tsv)

## 资源与复算

原预测与新预测均使用冻结物理树 `6219279e75803ed1d36847771e56e18689a55001`。本地 ORCJAX CPU 双精度，43 固定 CPU10、71 固定 CPU14。实际控制与预测不含重新训练，单进程峰值工作集 <3 GiB。两份原主干联合训练累计 5.57746 核时，两个 B7a `coupled` 输出层此前合计 15.1094 CPU 秒。后者是 B7a 单独已记录的训练进程时间片，全部五种输出层的训练及缓存构建见 [B7a 结果](BRIDGE_EXCESS_RESULTS.md)。

| B7c 阶段 | 两种子 CPU 秒 | 较长单任务经过秒 | 单进程最大工作集 MiB |
|---|---:|---:|---:|
| 同输入控制 | 90.516 | 47.475 | 688.88 |
| 六年开发预测 | 124.828 | 64.941 | 665.56 |
| 48 年预测 | 265.906 | 138.013 | 1862.47 |
| 独立读回与汇总 | 228.344 | 233.403 | 840.60 |
| 合计 | 709.594（.1971 核时） | — | 1862.47 |

以上仅为已封存成功执行的 B7c 控制、预测及评分复核耗时。首次尝试在读取 021 初态前发现 B7a 接入收据需要补充原 B3 的相对路径和预训练字段，修正适配器后按同输入重新启动。本次核算未纳入这两次未进入预测的技术启动。另行登记的[同输入梯度与预热测速](BRIDGE_EXCESS_CPU.md)不在此表。

结果根 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/excess/transfer/`。输出中的 `summary/complete.json` 封存汇总 SHA-256 `f967916485b4f3631c48cd92b11cbb0adc61cddf3e6aa86efd687c349fbd5987` 和 19 份明细表。随 Git 的 13 份 [结果小表](BRIDGE_EXCESS_C_OVERVIEW.tsv) 与输出对应封存文件 SHA-256 逐份一致。

| 种子 | 控制报告 SHA-256 | 开发报告 SHA-256 | 长期报告 SHA-256 |
|---|---|---|---|
| 43 | `b346c363db4c2e4111477bb62e35fd16541ee9b090ba13ac5b66e9931ee2db7c` | `cbfedc9e2e27d2374894dd4f3ade0b1c28d0638a47e51178f970456311f044df` | `bc99aa4bb20cc3815dfcd7b077ff48a557a759d3cfb2550736d2bf71f99db594` |
| 71 | `7c8efbb4b5446a2e22568911e1d2c2b851e6841e610690e117fffaf2369cc561` | `a6e500380aa8bc136c4f81f4befe8fddf70eee197c6c049f92a5849f947cc92b` | `bfacfa66d9e275d9884c2c6577f1f5c2c89b93dbaf91e6fceaec92c5b4394200` |

两份控制的研究 HEAD 为 `18de454448e59c09340607baa63506f90ff5e6e9`，实际开发及长期为 `8c08882483c486fb1e75557232e2a822e0505f14`，汇总为 `cfbe87c60e00091d21f64f6638cb20e5d6e58597`。其间其他研究成果提交，已封存的评估源码与物理树摘要核对一致。新增预测器、评估器、汇总器源码 SHA-256 依次为 `e99dc605a166873ed0ca8ec9028a10a63a6af2e31c3f77a082cad0ee49afb16d`、`afe99eea7a4f1ad1f4678780320f1837bc7458d0151b8fbd114eba1886fc2b6e`、`0bf777884164a6ae619e5237fd7f21ea27a8696bbbf15985bfd427da01f3f181`。6 项新增轻量测试及 Ruff 检查通过。pytest 在停用缓存插件时提示未知 `cache_dir` 选项。

以下为原始运行命令，目标目录须尚未存在。当前封存的控制及预测可通过最后一条汇总命令复核，令其输出位于本轮新的汇总目录。若重新进行预测，需为新一轮另设固定预测和控制目录。先核对 B7b 收据及事先登记的达标条件，两个种子的 021 控制封存通过后，再执行开发和长期预测。

```powershell
$root="E:/ORCHIDEE-MAN-JAX"
$b="$root/outputs/research/monthly_coarse_graining/bridge_644ca7bf/excess/transfer"
$gate="aea9d23226be02418bbe2db56c3dd052fe5decc0f7e17eefddbbc6aec8a37155"
foreach($seed in @(43,71)) {
    $cpu=if($seed -eq 43){10}else{14}
    conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_excess_transfer --root $root --cache tmp/bridge_traces/cache --output "$b/control/$seed" --kind control --seed $seed --cpu $cpu --gate-sha $gate
    if($LASTEXITCODE -ne 0){throw "control failed"}
}
# 两种子控制通过后，可各自单核并行。
foreach($seed in @(43,71)) {
    $cpu=if($seed -eq 43){10}else{14}
    foreach($kind in @("validation","long")) {
        conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_excess_transfer --root $root --cache tmp/bridge_traces/cache --output "$b/$kind/$seed" --kind $kind --seed $seed --cpu $cpu --gate-sha $gate
        if($LASTEXITCODE -ne 0){throw "$kind failed"}
    }
}
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_excess_transfer_summary --root $root --cache tmp/bridge_traces/cache --output "$b/summary" --cpu 10 --gate-sha $gate
```
