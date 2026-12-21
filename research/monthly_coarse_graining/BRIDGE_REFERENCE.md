# 四个训练站的新增长期物理参考（B1）

[本轮登记](BRIDGE_PROTOCOL.md) · [气候数值及来源](BRIDGE_REFERENCE_CANDIDATES.tsv) · [旧长期教师条件](SCALE2_LONG.md) · [58 站训练索引](SCALE2_CATALOG.md)

## 选站

从 58 个已接纳六年训练站中排除已做过长期尝试而五组未齐的 083 和 249。
以另外 56 站六年气象（1963–1968）计算五维气候量、总体均值和总体标准差。
锚点为八个已有完整 24 年训练记录的站。对其余 48 站，逐次选择到锚点和前次所选站集合的最近标准欧氏距离最大的站。
距离严格相等按完整站号升序。全程只访问冻结的训练站索引、输入收据和历史六年数值气象。

| 变量 | 56 站均值 | 总体标准差 |
| --- | ---: | ---: |
| 半小时气温均值（K） | 298.766163 | 1.654825 |
| 月气温气候态标准差（K） | 1.192446 | 0.933647 |
| 年均降雨量（mm） | 2117.670360 | 847.860074 |
| 各月日均降雨变异系数 | 0.576570 | 0.307478 |
| 半小时入射短波均值（W/m²） | 225.951103 | 15.128310 |

| 名额 | 全站号 | 最近距离 |
| ---: | --- | ---: |
| 1 | 285.0-083.0 | 2.715942276 |
| 2 | 287.0-109.0 | 2.577311123 |
| 3 | 305.0-083.0 | 2.244743066 |
| 4 | 253.0-105.0 | 2.081475304 |

四站均为 `expanded` 中追加的六年训练站，原 24 年处理未涉及这些站的长期轨迹。
按实际数值气象确定名额后，以 `fdbc7c40152ac3863eff09e11c92277ee8e104e1` 登记候选。
冻结 `selection.json` 的 SHA-256 为 `1f901f5d84f14751212863402247ef76282bf6017b9bcad5a3334236bae3e7af`。
五维气候距离等权。四站是有意覆盖不同气候的训练域时间外推样本。

## 公共物理路径和核对条件

- 复用 1962 年末 C108 真实重启、原生 `used_run.def`、固定参数值和 ARJV、物理树 `6219279e75803ed1d36847771e56e18689a55001`。
- `compact_driver` 按 48 个原 DIM2 年文件生成无闰年逐半小时气象，核对每年原文件的 SHA-256、CO₂、首尾时钟、年首、暖区和无雪条件。与同站已有六年气象逐字段完全一致。
- `compact_package` 输出原始静态和初态数值包，核对源摘要、参数及旧六年初态逐字段相等。
- `compact_run` 以四个倍率均为 1 的原配置，从源时钟 35040 独立连算 17520 天至 876000，使用原物理 checkify 和原水热碳收支门限。读回后核对日时钟、活体碳有效性、NPP 恒等式、日水热收支和 48 份年末记录。前 2190 天原配置以旧 BASE 标签逐字段对比（连续值绝对差≤1e−8，离散量、零光合判据完全相等）。
- 每个站仅新增一条 48 年 BASE；同一站技术失败最多重试一次，保留原尝试的文件和原因。物理失败保留选站名额。

处理器固定在 CPU6 或 CPU8，每个阶段经独立单核子进程执行，float64。沿用物理子进程启动前 11 GiB 可用虚拟内存和 4 GiB 工作集上限。
先完成 285.0-083.0 先导，再并行其余名额。结果保存在新输出根下，按每站和阶段封存命令、原来源摘要、运行版本、计时、日志及验证结果。
这一步的长参考只为后续已冻结权重的时间外推评分使用。

## 结果与实测成本

四个名额均一次通过，无缺项、物理失败或技术重试。每站 17520 天的完整日时钟和 48 份年末记录检查通过，
零光合日的六年前缀判据完全一致。前 2190 天气象 1,369,335 个数值、初态 3,753 个数值、BASE 日值 194,910 个数值，四站每项的最大绝对差均为零。

| 全站号 | 48 年零 GPP 日数 | 最低土温（K） | 2010 年末 AGB（t/ha） | BGB（t/ha） | CPU 秒 | 峰工作集（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 285.0-083.0 | 6 | 291.57 | 57.34 | 20.51 | 522.61 | 3387.50 |
| 287.0-109.0 | 0 | 277.85 | 128.92 | 42.20 | 421.77 | 3386.02 |
| 305.0-083.0 | 516 | 291.04 | 157.12 | 51.13 | 463.80 | 3386.88 |
| 253.0-105.0 | 3869 | 280.54 | 75.34 | 29.94 | 383.70 | 3387.61 |

四站所有日值核对所得最大活体碳残差为 5.3431 × 10⁻¹²，最大 NPP 恒等式绝差为 1.3323 × 10⁻¹⁵，
水文收支中土壤最大残差为 2.2227 × 10⁻⁹、冠层 7.1054 × 10⁻¹⁵、蒸发 2.4362 × 10⁻¹⁶，能量最大残差为 8.1839 × 10⁻¹²。
各项都在原门限内。各站逐项数值与物理文件指纹见[结果表](BRIDGE_REFERENCE_RESULTS.tsv)。

| 阶段 | 合计 CPU 秒 |
| --- | ---: |
| 48 年气象 | 1213.22 |
| 数值包 | 73.39 |
| 48 年原物理 BASE | 494.86 |
| 输入、气象、初态与 BASE 核验 | 10.41 |
| **合计** | **1791.88** |

本批约 0.498 CPU 核时。逐阶段经过时间合计 2161.44 秒，含阶段等待及 I/O。首个站开始到末站封存实际约 28 分 15 秒。
以上阶段成本未包括选站程序、启动 Python、最终汇总和再次读回。CPU6 的后两站复用先导的本地 JAX 编译缓存，CPU8 使用自己的缓存。
站内文件清单合计 241,148,141 字节、100 个文件。计入封存收据和汇总后整个 B1 目录共 242,301,975 逻辑字节、126 个文件和 37 个子目录。
详见[分阶段实测](BRIDGE_REFERENCE_WORK.tsv)。运行脚本已登记在 `2cf1046680437ab10e4102b96a565ca530216a03`，
每次运行的起点 Git SHA、精确源码文件哈希、Python 路径、环境版本及命令均保存在逐站收据和阶段记录中。

终态汇总 `reference.json` 的 SHA-256 为 `282b2751ae2a9dbd91e914969093c621a84175a6676ce972891389ceef096e32`。
四站汇总已全量重新核对文件摘要。结果表和分阶段成本表再次从封存文件生成，逐字节一致。

## 复算

在固定研究工作树和 ORCJAX 中执行。运行目标目录已有完整收据时，读取入口会核对原状态。

```powershell
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference_roster --root E:/ORCHIDEE-MAN-JAX
$registration = "fdbc7c40152ac3863eff09e11c92277ee8e104e1"
$selection = "1f901f5d84f14751212863402247ef76282bf6017b9bcad5a3334236bae3e7af"
$common = @("--root", "E:/ORCHIDEE-MAN-JAX", "--registration", $registration, "--selection", $selection)
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference @common --phase pilot --cpu 6
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference @common --phase continue --cpu 6 --site 287.0-109.0
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference @common --phase continue --cpu 8 --site 305.0-083.0
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference @common --phase continue --cpu 6 --site 253.0-105.0
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference @common --phase finalize --cpu 6
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference @common --phase audit --cpu 6
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_reference_report --root E:/ORCHIDEE-MAN-JAX
conda run -n ORCJAX python -B -m pytest -q -p no:cacheprovider tests/test_monthly_bridge_reference.py
```

物理结果目录 [bridge_644ca7bf/reference](E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/reference)。
独立读取入口 `bridge_reference.plan_contract(output)` 返回封存登记、摘要和四行依次所选站。
`bridge_reference.validate_site(output, row, selection_sha)` 默认重新核对该站全部尝试的原文件摘要和终态收据。
通过时返回的 `report["input"]` 是相对输出根的物理目录，`cases/<site>` 为全 48 年驱动与起点包，`control/<site>` 为原配置的日值、终态和来源收据。
