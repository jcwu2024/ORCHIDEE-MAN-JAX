# 四站数值复查工具快照

本快照保存了 085、185、225、305 在生产版 `6a006d79`（C108）上使用的 44 份 Python 源码、2 份 Fortran 源码和 3 份 JSON 配置。各成员保留原仓库相对路径和字节。处理新批次时先用通用年度筛查入口，再按现象选用下列工具。[多点超限复查](../pft14_exceedance_review.md) · [工具包](case-tools.zip) · [49 项成员散列](members.sha256)

| 目的 | 包内可查的工具 | 使用条件 |
| --- | --- | --- |
| 定位第一个超限年、核对参考文件与前驱 | `cross-site-first-divergence/annual-index/index_first_exceedances.py`、`index-config.json`、`verify_forcing_window.py` | 索引使用原两批配置。气象核对须绑定本站、年份和运行方式。085 的 2006 年末以机器记录 `k805920` 为准。 |
| 核对微正根权的跨年影响 | 185 的 `restore_root.py`、`continue_1969.py`、`independent-check.py`。305 的 `305-2000-root-source/replay.py`、`305-2000-root-attribution/run.py`、`continuation/compare.py` | 先核实际读取的根层、时间和供体。站点、层号与恢复的微正值均为各实例专用。 |
| 分析换水后的年初和后继状态 | 085 的 `restart-column-control/experiment.py`、`reverse.py`、`verify_085_initial_column.py`、`085-225-annual-followup/verify_085_independent.py` | 正反两臂使用同一入口各自续跑，核对下一步实际输入和剩余年差。 |
| 核对一次换读推迟光合的反馈 | 225 的 `compare_lpj_days.py`、`humrel_continuation.py`、`humrel-adjacent-window/capture.py`、`native-late-comparison/replay_layer2.py` 和 `pair_recovered.py` | 区分离线日账、自由运行、HYDROL 当前写出与 DIFFUCO 下步读取。原生记录的作业与列定义随同各自解析器使用。 |

## 从 Git 中的快照恢复

在仓库根目录运行下列 PowerShell 命令。每次解包到新目录，历史科学结果仍从各自原位置读取。

```powershell
$repo = (Resolve-Path .).Path
$kit = Join-Path $repo 'docs/source_audits/pft14_case_tools'
$zip = Join-Path $kit 'case-tools.zip'
$expected = '894c2691bf944bde0219eb398ffaad1ec4bdc6e78e5a33d7323bddb609ab0dcb'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw '工具包内容与记录不符' }
$dest = Join-Path $repo ('outputs/kit-' + [guid]::NewGuid().ToString('N').Substring(0,8))
Expand-Archive -LiteralPath $zip -DestinationPath $dest
foreach ($row in (Get-Content -LiteralPath (Join-Path $kit 'members.sha256'))) {
    $hash, $path = $row -split '  ', 2
    if ((Get-FileHash -LiteralPath (Join-Path $dest $path) -Algorithm SHA256).Hash -ne $hash) { throw $path }
}
```

已有历史数据时，以四站年度索引作零积分复验。ORCJAX 环境、原论文年史、冻结版 `outputs/e8-source-6a006d79`、各批次年表和检查点的位置由快照内 `index-config.json` 逐项指定。`--output` 指向新解包目录。

```powershell
$index = Join-Path $dest 'outputs/reviews/main-physics-20261201/cross-site-first-divergence/annual-index'
conda run -n ORCJAX python -B "$index/index_first_exceedances.py" --repo-root $repo --config "$index/index-config.json" --output "$dest/replay-index.json"
```

从新目录实测得到的 085、185、225、305 首个论文超限年分别为 2007、1969、1999、2000。除脚本与配置的解包路径外，复算 JSON 全部字段与原索引相同。另用快照中的 305 原生读回器及解析器，读取已有 129813635 记录与同钟参考，重建的结果文件与原件逐字节一致。四类半小时记录各 292 行，日末两类各 365 行。[原索引](../../../outputs/reviews/main-physics-20261201/cross-site-first-divergence/annual-index/first-exceedance-index.json) · [305 原生读回](../../../outputs/reviews/main-physics-20261202/305-2000-first-and-late-windows/native-job-readback.json)

独立解包测试核对了全部 49 个文件与本机原件的 SHA-256，并检查了全部 Python 成员的语法。单站的干预脚本含当时使用的固定站点、路径、运行环境和输出位置，移用前应在独立结果目录绑定新站输入。大体积的年史、气象、重启和原生记录仍在原科学档案中。只持有 Git 仓库时可以恢复、检查并改编工具源码。复算历史数值时还需按配置找回数据。
