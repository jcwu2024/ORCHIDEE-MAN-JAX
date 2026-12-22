# C1　核对方法与证据路径

[结果](BRIDGE_SCALE_RESULTS.md) · [规模登记](BRIDGE_SCALE_PROTOCOL.md) · [开发参照](BRIDGE_SCALE_DEV_PROTOCOL.md) · [教师核验](BRIDGE_SCALE_TEACHER.md) · [计时登记](BRIDGE_SCALE_COST_PROTOCOL.md)

## 用 Git 中的数表复算

在研究分支的仓库根目录用 PowerShell 执行以下只读命令。只需 Python 标准库。每个模型的 x36 是预登记上限，报告采用实际的 35 个长记录站。表中 `strict` 表示启用全部原验收条件，`signed` 仅供核查允许微负日 GPP 后的变化。两者分别取四模型都成功的站，不能用后一入口补前者。

```powershell
@'
from pathlib import Path
import csv, statistics
p = Path("research/monthly_coarse_graining")
def rows(label):
    with (p / f"BRIDGE_SCALE_{label}.tsv").open(encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

scores = {(r["model"], r["group"], r["variable"]): r for r in rows("SCORES")
          if r["backend"] == "strict" and r["scope"] == "common"}
for fit in rows("TRAINING"):
    m = fit["model"]
    print(m, fit["parameters"], fit["long_sites"], round(float(fit["cpu_s"]) / 3600, 3))
    for g in ("old8", "b15_12", "expanded", "short4", "dev7"):
        for v in ("AGB", "BGB"):
            r = scores[m, g, v]
            print(g, v, r["n"], "/", r["planned"],
                  *(round(float(r[k]), 4) for k in ("mae", "abs_bias", "end_abs")))
    for phase in ("past24", "future24", "all48"):
        dev = [x for x in rows("DEV48") if x["model"] == m and x["window"] == phase]
        print(phase, *(round(statistics.mean(float(x["mae"]) for x in dev if x["variable"] == v), 4)
                       for v in ("AGB", "BGB")))
for r in rows("DECISIONS"):
    if (r["method"], r["backend"], r["scope"]) == ("own", "strict", "common"):
        print(r["model"], r["target"], r["scored"], r["correct"], r["wrong_move"],
              r["future_better"], r["future_same"], r["future_worse"])
for r in rows("RUNTIME"):
    print(r["model"], r["kind"], round(float(r["hot_wall_s"]), 3), round(float(r["speedup_wall"]), 2))
'@ | conda run --no-capture-output -n ORCJAX python -B -
```

- [覆盖](BRIDGE_SCALE_COVERAGE.tsv)中的 `planned` 是名额，`physical` 是有可用物理参照的站数，`ok` 是该模型完成数，`common` 是四模型交集。[未通过清单](BRIDGE_SCALE_FAILURES.tsv)按站、入口、模型各留一行。`first20` 合并原八站与上一轮十二站，`all_long_candidates` 再加本轮十五站。两者都与子组重叠。249 单列。
- [误差表](BRIDGE_SCALE_SCORES.tsv)保留所有共同站结果及两项生物量的各组可用站结果。对每站取 1987–2010 年各年模拟值减物理值。`mae` 为绝差均值，`abs_bias` 为该站平均差的绝对值，`end_abs` 为 2010 年绝差，然后各项按站等权。生物量是年末干物质 t/ha，通量为年累计 g C/m²。`normalized_mae` 的分母为各站物理均值绝对值的平均，不是逐站百分比误差。
- [跨站分时段数据](BRIDGE_SCALE_DEV48.tsv)记录严格入口六个开发站、六个变量、四个模型的前 24 年、后 24 年及全 48 年指标。图中每年的跨站平均绝差见[绘图数据](figures/bridge_scale.csv)。[绘图代码](bridge_scale_figure.py)写出 `source.csv`，核对六站 48 年均完整及后段均值。Git 中的 [SVG](figures/bridge_scale.svg) 去掉了路径数据行尾空格，已核对所有坐标、文字与样式。
- [生物量配对](BRIDGE_SCALE_PAIRS.tsv)以候选减对照，`relative_change` 为相对改变量，下降为负。`wins` 数改善的站，`omit_min` 与 `omit_max` 给出逐一去站的平均改变量范围，只检验对单站的敏感性。
- [开发汇总](BRIDGE_SCALE_DEVELOPMENT.tsv)和[分变量响应](BRIDGE_SCALE_SIGNALS.tsv)限于六年开发试验。[逐次选择](BRIDGE_SCALE_CASES.tsv)和[计数](BRIDGE_SCALE_DECISIONS.tsv)分别报告模型独立计算的 `own` 和用物理基线替换残差起点的诊断 `shared`。以 1963–1965 的同一合成目标和权重，对原值、两组未入训的联动扰动三选一。在原物理模型已有轨迹上，用所选参数相对原值的代价变化评价前三年和 1966–1968。并列不记已回代。[响应评分](shared_score.py)中 A 是三配置的归一化轨迹误差，B 是原配置的归一化轨迹误差，D 是两个扰动相对原值的变化量误差。分母为相应站点和变量的原物理基线均方根与预定下限的较大者。四个通量按月均，两项库存按年末。符号判断使用六年通量总变化或末年库存变化，只计物理变化达到预设门槛的项。目标是原值时 `wrong_move` 即误调，目标改变时还要单列保持原值的 `stay`。见[评分](response_choices.py)和[四参数次序与倍率](DAILY_INVERSE.md)。

## 从本机封存输出核验

研究工作树为 `C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX`，分支为 `research/efficient-differentiable-hybrid`。数据根为 `E:/ORCHIDEE-MAN-JAX`。下列相对目录从数据根的 `outputs/research/monthly_coarse_graining/bridge_644ca7bf/scale` 起算。物理树 `6219279e75803ed1d36847771e56e18689a55001`。Windows ORCJAX 使用 Python 3.11.15、JAX 和 jaxlib 0.10.1、NumPy 2.4.6、Optax 0.2.8。每进程一个逻辑核、双精度 CPU。本地训练与评估的命令、CPU、版本、脚本摘要和输入绑定在各阶段 `run.json`。运行入口拒绝覆盖旧结果。

1. 训练用同一 58 站五配置。M48×20 复用 `../expand/fit/43`。其余三份在 `fit/<模型>/43`，按[训练入口](bridge_scale_fit.py)和 `batch_fit.check_record` 验收。每组从对应网络六年条件预训练第 2,900 步的权重和归一化起步，重置 Adam，十轮共 1,450 次更新，整条跨年求导。只看最后一步。重启前的三份进程报告在 `restart/20261222-1945-interrupted/<模型>/43`，恢复位置依次为 M96×20 第 1,332 步、M48×35 第 612 步和 M96×35 第 540 步。[训练表](BRIDGE_SCALE_TRAINING.tsv)保留分段计时总和与逐步更新计时，后者在[逐轮表](BRIDGE_SCALE_CURVES.tsv)只计一次。内存取峰值。恢复前校验历史、权重和 Adam。计时不含停机间隔和中断时未落盘的工作，也不含已有预训练。
2. [预报](bridge_scale_eval.py)的 `validation` 是开发站的六年三配置，`original` 是原 26 个长期名额，`extra` 是本轮 16 个候选。基线沿用已有的前两项。`dev48` 由[开发站长期入口](bridge_scale_dev_eval.py)另跑，核对各自六年前缀。[逐项独立读回](bridge_scale_summary.py)在 `review/<模型>/43/<类型>`，包括原分母、失败记录、年度值和分时段指标。[16 份核验收据](BRIDGE_SCALE_RECEIPTS.tsv)列出报告摘要。
3. [四组比较](bridge_scale_compare.py)输出 `comparison/43`。逐行检查站点、年份、年末生物量和年通量，再从年度表独立复算后 24 年指标，核对所有共同站的物理参照一致。下列命令还可在原机读回各核验摘要与完整数表并校验 SHA-256，不运行模型。

```powershell
@'
import csv, hashlib, json
from pathlib import Path
p = Path("research/monthly_coarse_graining")
s = Path("E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/bridge_644ca7bf/scale")
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def verify(folder, expected):
    c = json.loads((folder/"complete.json").read_bytes())
    assert digest(folder/"run.json") == c["run"] == expected
    r = json.loads((folder/"run.json").read_bytes())
    assert not r.get("technical") and len(r["files"]) == c["tables"]
    for name, info in r["files"].items():
        t = folder/(name+".tsv")
        assert digest(t) == info["sha"]
        with t.open(encoding="utf8", newline="") as f:
            assert sum(1 for _ in csv.DictReader(f, delimiter="\t")) == info["count"]
    return r
comparison = verify(s/"comparison/43", "15235b63e1ea9862c1e942bfc2d2dabaad5459c20ba454ddc27cb3bb0a80ae3a")
with (p/"BRIDGE_SCALE_RECEIPTS.tsv").open(encoding="utf8") as f:
    receipts = list(csv.DictReader(f, delimiter="\t"))
assert len(receipts) == 16
for item in receipts:
    evidence = comparison["proof"][item["model"]]
    assert evidence["reviews"][item["kind"]] == item["sha256"]
    assert verify(s/item["review_path"], item["sha256"])["proof"]["fit"] == evidence["fit"]
print("Verified", len(receipts), "reviews and", len(comparison["files"]), "comparison tables")
'@ | conda run --no-capture-output -n ORCJAX python -B -
```

## 运行代价

1. [计时](bridge_scale_runtime.py)位于 `runtime/<模型>/<forward 或 vjp>`。用 [6 份计时记录](BRIDGE_SCALE_RUNTIME.tsv)所列摘要校验 `run.json`，再按 `files` 校验归档数组。对齐初态、天气、参数、站点、时钟、物理源、1,248 个观测的缩放及投影。正推对照该模型已保存的逐日与末态，求导核对标量与已保存预报的投影、四个导数的有限性和重复性。物理热执行两次，混合各三次，首轮、准备与编译分别记录。这些检查仅验证计时对象。
2. 探索1000运行的是 `a9421809d163963875181d9705ad7864b2052c10` 的 M48×20 种子 43，输入清单为 `compute/inputs/run.json`。[离线核验](bridge_scale_cpu.py)对照 Windows B15 原始记录，逐次比较训练指标和已保存的权重、归一化及 Adam。训练包只带训练窗资料和重放所需的记录。开发站与独立检验资料未随包传输。
