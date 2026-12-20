"""One-page comparison of development-only means, discrete choices and CPU cost."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .window_figure import finish, require, save_source

NAMES = {
    "10A_short": "10 站 A",
    "10B_short": "10 站 B",
    "core29_short": "29 站",
    "matched_short": "58 站等量",
    "expanded_short": "58 站",
    "core29_extended": "29 站延长",
    "expanded_extended": "58 站延长",
}
MODELS = {"m48": "原网络", "m96": "加宽", "attention": "日内注意力", "timescale": "快慢记忆"}
TITLES = {
    "D": "调参响应误差，7 个开发站",
    "B": "原参数预测误差，7 个开发站",
    "T": "后 24 年预测误差，8 个训练站",
    "cost": "一组完整训练的 CPU 核时",
    "move": "真值为原参数时，误调的次数（共 7 次）",
    "miss": "真值改变时，未选对的次数（共 14 次）",
}


def read(folder):
    seal = json.loads((folder / "complete.json").read_bytes())
    for k in ("run", "overview", "decisions", "learning"):
        file = folder / (k + (".json" if k == "run" else ".tsv"))
        require(sha256(file.read_bytes()).hexdigest() == seal[k], "mutated comparison report")
    with (folder / "overview.tsv").open(encoding="utf-8", newline="") as stream:
        return extract(list(csv.DictReader(stream, delimiter="\t"))), seal["run"]


def extract(rows):
    given = [r for r in rows if r["backend"] == "strict" and r["trial"] in NAMES]
    values = {(r["family"], r["trial"]): r for r in given}
    require(
        len(given) == len(values) == 28 and set(values) == {(k, n) for k in MODELS for n in NAMES},
        "missing or duplicate ablation",
    )
    result = []
    for n in NAMES:
        for model in MODELS:
            r = values[model, n]
            fields = {"cost": (float(r["pre_cpu_s"]) + float(r["joint_cpu_s"])) / 3600}
            ok = int(r["development_n"])
            long = not n.startswith("10")
            require(0 <= ok <= 7 and int(r["changed_n"]) == 2 * ok, "development denominator")
            require(not long or 0 <= int(r["long_n"]) <= 8, "long denominator")
            require(long or (not r["long_n"] and not r["T"]), "unregistered extrapolation")
            for k in ("D", "B"):
                fields[k] = float(r[k]) if ok == 7 else None
            fields["T"] = float(r["T"]) if long and int(r["long_n"]) == 8 else None
            # Do not count a tied baseline decision as a false move.
            fields["move"] = int(r["moved_at_base"]) if ok == 7 and not int(r["base_ties"]) else None
            fields["miss"] = 14 - int(r["chosen_true"]) if ok == 7 else None
            for key in TITLES:
                v = fields[key]
                require(v is None or (np.isfinite(v) and 0 <= v), "invalid cell")
                if key in ("move", "miss"):
                    require(v is None or v <= (7 if key == "move" else 14), "invalid choice count")
                label = "unplanned" if key == "T" and not long else "incomplete" if v is None else "ok"
                result.append((key, n, model, v, label))
    return result


def draw(rows, output, audit):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    from .scaling_figures import INK, MUTED, canvas, panel

    fig = canvas(219)
    fig.text(0.037, 0.952, "训练数据增加后，四种混合网络如何预测和选择参数？", weight="bold", fontsize=11.2)
    fig.text(
        0.037,
        0.916,
        "同一小图内，颜色越深表示数值越大。各指标均越小越好。前三项是归一化误差，没有百分比单位。",
        fontsize=8.0,
    )
    grid = fig.add_gridspec(3, 2, left=0.136, right=0.962, bottom=0.163, top=0.835, wspace=0.445, hspace=0.635)
    cmap = LinearSegmentedColormap.from_list("cost", ["#F1F6F8", "#AAD8DA", "#438D9B", "#164768"])
    for j, (cell, (key, title)) in enumerate(zip(grid, TITLES.items(), strict=True)):
        ax = fig.add_subplot(cell)
        panel(ax, chr(97 + j), title)
        ax.grid(False)
        ax.set(
            xticks=np.arange(4),
            xticklabels=list(MODELS.values()),
            xlim=(-0.5, 3.5),
            yticks=np.arange(7),
            yticklabels=list(NAMES.values()),
            ylim=(6.5, -0.5),
        )
        ax.tick_params(axis="both", pad=4, length=0, labelsize=7.2)
        for edge in ax.spines.values():
            edge.set_visible(False)
        sub = {(n, model): (v, status) for k, n, model, v, status in rows if k == key}
        scale = max((v for v, _ in sub.values() if v is not None), default=0.0) or 1.0
        for y, n in enumerate(NAMES):
            for x, model in enumerate(MODELS):
                value, status = sub[n, model]
                color = INK
                if value is None:
                    shade = "#F3F4F5"
                    text = "—" if status == "unplanned" else "缺"
                    color = MUTED
                else:
                    level = value / scale
                    shade = cmap(level)
                    text = (
                        f"{value:.3f}"
                        if key in ("B", "D", "T")
                        else f"{value:.2f}"
                        if key == "cost"
                        else f"{value:.0f}"
                    )
                    color = "white" if level >= 0.68 else "#102533"
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=shade, edgecolor="white", linewidth=1))
                ax.text(x, y, text, color=color, ha="center", va="center", fontsize=7.4)
    notes = (
        "原网络与快慢记忆各 34,512 个参数，加宽为 75,504，日内注意力为 34,680。原网络指混合模型的基准网络。",
        "通常用 6 年训练。等量组与 29 站组的更新次数相同。延长组将 8 站增至 24 年。核时含各自预训练，两组复用的部分不能累加。",
        "短横线表示未安排长期预报，缺表示未达到完整分母或原参数判平。末两图只在原配置和两种组合改动中选择，使用前三年。",
        "7 个开发站各有两个改动，同站两次有关联。每组只用一个种子。离散选择用于解释误差，尚未验证连续参数反演。",
    )
    for i, line in enumerate(notes):
        fig.text(0.037, 0.104 - 0.024 * i, line, color=MUTED, fontsize=6.85)
    finish(fig, output, "network_comparison", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("summary", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    data, digest = read(args.summary)
    save_source(args.output, [("panel", "trial", "network", "value", "status"), *data], digest)
    draw(data, args.output, args.audit)
