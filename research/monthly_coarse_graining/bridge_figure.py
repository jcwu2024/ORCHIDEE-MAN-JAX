"""Plot whether a better humidity channel yields a more reliable carbon forecast.

New paired dot plot, using only the project's existing static export style.
B7b old/coupled rows -> relative change of the 58-station signed mean.
B7c historical/coupled rows -> relative change of the strict 7 or 8-station mean.
The two markers identify optimizer seeds, not spatial replication or intervals.
"""

import argparse
import csv
from hashlib import sha256
from math import isfinite
from pathlib import Path

from .window_figure import finish, require, save_source

HERE = Path(__file__).resolve().parent
SEEDS = (43, 71)
B7B = "8cba779e2f0f761b96c139ba168e23c01d343c1da5fef10badb49180e52d4522"
B7C = "91360848248c18490cac025f8371f3add4053bbae73099a987559d6f483e7d04"
COLUMNS = ("panel", "entry", "sites", "seed", "metric", "reference", "candidate", "change_pct")
TRAIN = {
    "q_mae": "地表比湿",
    "q_response_mae": "比湿响应",
    "h_mae": "光合供水",
    "h_response_mae": "供水响应",
    "A": "碳轨迹",
    "D": "碳响应",
}
TRANSFER = {
    "A": "开发站轨迹",
    "B": "开发站原参数",
    "D": "开发站响应",
    "T": "后 24 年综合",
    "AGB_mae": "末年地上生物量",
    "BGB_mae": "末年地下生物量",
}


def read(name, digest):
    path = HERE / (name + ".tsv")
    require(sha256(path.read_bytes()).hexdigest() == digest, "changed numerical source")
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def one(rows, **where):
    choices = [r for r in rows if all(r[k] == str(v) for k, v in where.items())]
    require(len(choices) == 1, "missing or duplicate source row")
    return choices[0]


def pair(panel, entry, n, seed, key, old, new):
    a, b = float(old), float(new)
    require(isfinite(a) and isfinite(b) and a > 0 and b >= 0, "invalid error or denominator")
    return panel, entry, n, seed, key, a, b, 100 * (b - a) / a


def humidity_rows(b, c):
    rows = []
    for s in SEEDS:
        for key in TRAIN:
            r = one(b, cohort="all58", seed=s, metric=key)
            require(r["n"] == r["expected"] == "58" and not r["missing"], "training coverage")
            rows.append(pair("a", "signed", 58, s, key, r["old"], r["coupled"]))
        before, after = [one(c, backend="strict", seed=s, objective=m) for m in ("historical", "coupled")]
        for r in (before, after):
            require(r["development_n"] == "7" and r["long_n"] == "8" and r["family"] == "m48", "transfer coverage")
        for key in TRANSFER:
            n = 7 if key in ("A", "B", "D") else 8
            rows.append(pair("b", "strict", n, s, key, before[key], after[key]))
    return rows


def dots(ax, labels, rows, limits, ticks, full=False):
    from .scaling_figures import INK, MUTED, ORANGE, TEAL

    n = len(labels)
    ax.set(xlim=limits, ylim=(n - 0.5, -0.5), xticks=ticks, yticks=range(n), yticklabels=list(labels.values()))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE4E8", linewidth=0.46)
    ax.tick_params(axis="y", length=0, pad=5, labelcolor=INK, labelsize=7.55)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, lw=0.92, color=MUTED, zorder=1)
    for i, key in enumerate(labels):
        matched = [r for r in rows if r[4] == key]
        require([r[3] for r in matched] == list(SEEDS) and len({r[2] for r in matched}) == 1, "seed pairing")
        if i in (2, 4) and full:
            ax.axhline(i - 0.5, color="#CCD5DC", lw=0.55, zorder=0)
        if i == 3 and not full:
            ax.axhline(i - 0.5, color="#CCD5DC", lw=0.55, zorder=0)
        for r, off, color, mark in zip(matched, (-0.11, 0.11), (TEAL, ORANGE), ("o", "D"), strict=True):
            v = r[-1]
            require(limits[0] < v < limits[1], "change outside panel")
            ax.plot([0, v], [i + off, i + off], color=color, lw=0.86, solid_capstyle="butt", zorder=2)
            ax.plot(
                v,
                i + off,
                marker=mark,
                color=color,
                ms=4 if mark == "o" else 3.7,
                mec="white",
                mew=0.38,
                ls="none",
                zorder=3,
            )
        overall = 100 * (sum(r[6] for r in matched) / sum(r[5] for r in matched) - 1)
        label = f"{overall:+.1f}%".replace("-", "−")
        ax.text(1.047, i, label, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.65, color=INK)


def frame(title, titles, subtitle, height=113):
    from matplotlib.lines import Line2D

    from .scaling_figures import MUTED, ORANGE, TEAL, canvas

    fig = canvas(height)
    fig.text(0.031, 0.932, title, fontsize=11.1, weight="bold")
    fig.text(0.031, 0.873, subtitle, fontsize=7.75, color=MUTED)
    handles = [
        Line2D([], [], color=c, marker=m, markersize=4.1, linestyle="none", label=s)
        for c, m, s in ((TEAL, "o", "种子 43"), (ORANGE, "D", "种子 71"))
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.976, 0.978),
        borderaxespad=0,
        ncol=2,
        handlelength=1,
        handletextpad=0.45,
        columnspacing=1.1,
    )
    grid = fig.add_gridspec(1, 2, left=0.147, right=0.907, bottom=0.276, top=0.756, wspace=0.228 / 0.266)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for i, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        tag_x = 0.031 + 0.494 * i
        fig.text(tag_x, 0.797, "ab"[i], weight="bold", fontsize=9.6)
        fig.text(tag_x + 0.026, 0.797, title, weight="bold", fontsize=8.25)
        fig.text(ax.get_position().x1 + 0.0125, 0.797, "合并", fontsize=7.1, color=MUTED)
        ax.set_xlabel("相对原网络的误差变化（%）", labelpad=5, fontsize=7.5)
    return fig, axes


def notes(fig, lines):
    from .scaling_figures import MUTED

    for y, line in zip((0.112, 0.071, 0.030), lines, strict=True):
        fig.text(0.031, y, line, color=MUTED, fontsize=7.05)


def draw_humidity(output, audit):
    rows = humidity_rows(read("BRIDGE_EXCESS_B_PAIRS", B7B), read("BRIDGE_EXCESS_C_OVERVIEW", B7C))
    save_source(output, [COLUMNS, *rows], sha256((B7B + B7C).encode()).hexdigest())
    fig, axes = frame(
        "比湿预测更准，开发站的调参响应仍未改善",
        ("58 个训练站的前六年", "7 个开发站与 8 个长期站"),
        "加入地表比湿网络后，向左表示误差减少。两幅图的横轴范围不同。",
    )
    dots(axes[0], TRAIN, [r for r in rows if r[0] == "a"], (-30, 5), [-30, -20, -10, 0, 5], True)
    dots(axes[1], TRANSFER, [r for r in rows if r[0] == "b"], (-5, 5), [-4, -2, 0, 2, 4])
    notes(
        fig,
        (
            "a 用训练时的有符号入口。比湿和供水按受光半小时算平均绝对误差。响应指改变参数后相对原配置的变化。",
            "b 用严格入口。前三项为开发站六年结果，后三项为长期训练站连续模拟 48 年的后半段综合误差和末年生物量绝对误差。",
            "碳轨迹、原参数、碳响应及长期综合采用归一化误差。站点等权，右列用两次训练合并后的平均误差计算相对变化。",
        ),
    )
    finish(fig, output, "humidity", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    draw_humidity(args.output, args.audit)
