"""Compare three-option recovery with finite changes and local derivatives, using sealed counts only."""

import argparse
import csv
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

from .seed_figure import MODELS
from .window_figure import finish, require, save_source

GROUPS = {
    "mixed": ("四参数一起改", "开发站"),
    "vc_fixed": ("光合能力", "训练站"),
    "resp": ("维持呼吸斜率", "训练站"),
    "alloc": ("分配下限", "训练站"),
    "residence": ("驻留时间", "训练站"),
}
METHODS = {"finite": "直接模拟", "linear": "梯度估算"}
PANELS = {
    ("base", "own"): "保持原参数，7 次",
    ("changed", "own"): "找回新参数，14 次",
    ("changed", "shared"): "扣除起点偏差，14 次",
}


def extract(rows):
    data = {}
    for row in rows:
        f, g, p, r, truth = (row[k] for k in ("family", "group", "prediction", "residual", "truth"))
        key = (f, g, p, r, truth)
        require(
            key not in data and row["cohort"] == ("validation" if g == "mixed" else "weak"), "duplicate or wrong cohort"
        )
        total, complete, n, ties, correct, stay, wrong = (
            int(row[k]) for k in ("reference_sites", "complete_sites", "n", "ties", "correct", "stayed", "wrong_move")
        )
        require(
            total == 7
            and 0 < complete <= total
            and n == complete * (1 if truth == "base" else 2)
            and min(ties, correct, stay, wrong) >= 0
            and correct + wrong + ties + (0 if truth == "base" else stay) == n
            and (truth != "base" or stay == correct),
            "invalid three-way count",
        )
        data[key] = (correct, n, ties, complete)
    expected = set(product(MODELS, GROUPS, METHODS, ("own", "shared"), ("base", "changed")))
    require(set(data) == expected, "missing or unknown group")
    result = []
    for g, f in product(GROUPS, MODELS):
        require(len({v[3] for k, v in data.items() if k[:2] == (f, g)}) == 1, "inconsistent site count")
        for truth, residual in PANELS:
            for prediction in METHODS:
                correct, n, ties, complete = data[f, g, prediction, residual, truth]
                result.append((g, f, truth, residual, prediction, correct, n, ties, complete))
    return result


def read(folder):
    marker = json.loads((folder / "complete.json").read_bytes())
    for k in ("run", "counts", "choices", "sites"):
        path = folder / (k + (".json" if k == "run" else ".tsv"))
        require(sha256(path.read_bytes()).hexdigest() == marker[k], "changed forecast evidence")
    with (folder / "counts.tsv").open(encoding="utf-8", newline="") as stream:
        return extract(list(csv.DictReader(stream, delimiter="\t"))), marker["run"]


def draw(rows, output, audit):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    from .scaling_figures import INK, MUTED, canvas, panel

    fig = canvas(204)
    fig.text(0.037, 0.949, "三种参数配置中，混合模型能选对几次？", fontsize=11.2, weight="bold")
    fig.text(
        0.037,
        0.912,
        "数字为选对次数，颜色越深表示选对比例越高。每站先让原参数为真，再让两种改法分别为真。",
        fontsize=8.0,
    )
    grid = fig.add_gridspec(1, 3, left=0.286, right=0.967, top=0.79, bottom=0.176, wspace=0.144)
    cmap = LinearSegmentedColormap.from_list("correct", ["#F1F6F8", "#B5DFDA", "#3C8995", "#164768"])
    labels = list(product(GROUPS, MODELS))
    y = [i + 0.45 * (i // 4) for i in range(len(labels))]
    for idx, (cell, ((truth, residual), title)) in enumerate(zip(grid, PANELS.items(), strict=True)):
        ax = fig.add_subplot(cell)
        panel(ax, "abc"[idx], title)
        ax.grid(False)
        ax.set(
            xticks=(0, 1),
            xticklabels=list(METHODS.values()),
            xlim=(-0.5, 1.5),
            yticks=y,
            yticklabels=[MODELS[f] for _, f in labels] if idx == 0 else [],
            ylim=(y[-1] + 0.5, -0.5),
        )
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, pad=5, labelsize=7.1)
        for edge in ax.spines.values():
            edge.set_visible(False)
        if idx == 0:
            for i, (param, cohort) in enumerate(GROUPS.values()):
                mid = y[4 * i] + 1.5
                ax.text(-1.48, mid - 0.45, param, ha="right", va="center", fontsize=7.6, weight="bold")
                ax.text(-1.48, mid + 0.48, cohort, ha="right", va="center", fontsize=7.1, color=MUTED)
        values = {(g, f, p): (c, n, m) for g, f, t, r, p, c, n, _, m in rows if t == truth and r == residual}
        for pos, (g, f) in zip(y, labels, strict=True):
            for j, p in enumerate(METHODS):
                c, n, m = values[g, f, p]
                level = c / n
                color = cmap(level) if m == 7 else "#F3F4F5"
                ax.add_patch(Rectangle((j - 0.5, pos - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=1))
                ax.text(
                    j,
                    pos,
                    str(c) if m == 7 else "缺",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if m == 7 and level >= 0.7 else INK,
                )
    notes = (
        "a、b 用混合模型自己的预测。c 仅把原参数下的预测换成物理模型结果，沿用混合模型估计的改变量，用来定位误差。",
        "直接模拟会重新运行每种配置。梯度估算只用原参数附近的斜率预测改变量。两者都只根据前三年的合成观测选择。",
        "首组在 7 个开发站同时改四个参数。其余四组在另 7 个训练站分别改一个参数。同站的两次改动有关联。",
        "58 站六年训练，种子 17，有符号日碳。平局不计为选对，缺站标为“缺”。三种配置里包含真值，尚未检验连续估参。",
    )
    for i, note in enumerate(notes):
        fig.text(0.037, 0.122 - i * 0.029, note, fontsize=7.0, color=MUTED)
    finish(fig, output, "forecast_choices", audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--audit", action="store_true")
    args = cli.parse_args()
    cells, digest = read(args.summary)
    save_source(
        args.output,
        [("group", "family", "truth", "residual", "prediction", "correct", "n", "ties", "complete_sites"), *cells],
        digest,
    )
    draw(cells, args.output, args.audit)
