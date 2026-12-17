"""Show signed March responses at the shared day-one restart."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


def render(root, output, font):
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=font).get_name()
    ink, muted, grid = "#122e3b", "#475e69", "#d9e3e6"
    colors = {"teacher": "#007568", "prototype": "#c55b2c"}
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 11,
            "text.color": ink,
            "axes.unicode_minus": False,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    with (root / "comparison/responses.csv").open(encoding="utf8") as stream:
        rows = {r["field"]: r for r in csv.DictReader(stream) if float(r["h"]) == 0.01}
    fig = plt.figure(figsize=(11.4, 5.4), facecolor="white")
    fig.text(0.05, 0.89, "光合能力提高 1% 时，原型算反了 3 月的变化方向", size=19, weight="bold")
    fig.text(
        0.052, 0.81, "109 站  ·  1962 年  ·  从同一份 1 月 1 日末状态出发，连续模拟到 3 月末", size=11.5, color=muted
    )
    fig.legend(
        handles=[Patch(facecolor=c, label=k) for c, k in zip(colors.values(), ("交付版", "原型"), strict=True)],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.775),
        ncol=2,
        frameon=False,
        handlelength=1.3,
        columnspacing=1.4,
    )
    fig.text(0.052, 0.715, "相对各自基准的月累计变化量（g C/m²）", color=muted)
    for i, (key, title, limits, ticks) in enumerate(
        [
            ("GPP", "总初级生产力  GPP", (-0.54, 0.9), [-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8]),
            ("NPP", "净初级生产力  NPP", (-0.82, 2.7), [-0.5, 0, 0.5, 1, 1.5, 2, 2.5]),
        ]
    ):
        ax = fig.add_axes([0.092 + i * 0.48, 0.23, 0.375, 0.37])
        ax.set_title(title, size=13, color=ink, pad=10, weight="bold")
        ax.set_ylim(limits)
        ax.set_yticks(ticks)
        ax.set_xticks([0, 1], ["参数降低 1%", "参数提高 1%"], color=ink)
        ax.set_xlim(-0.51, 1.51)
        ax.grid(axis="y", color=grid, lw=0.75)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#7b9399", lw=1.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
        for j, (model, c) in enumerate(colors.items()):
            for n, direction in enumerate(("minus", "plus")):
                v = float(rows[key][model + "_" + direction])
                x = n + (j - 0.5) * 0.34
                ax.bar(x, v, color=c, width=0.29)
                ax.annotate(
                    f"{v:+.3f}",
                    (x, v),
                    xytext=(0, 4 if v >= 0 else -4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    color=c,
                    size=10,
                    weight="bold",
                )
    fig.text(
        0.052,
        0.064,
        "从 1 月 2 日的植被更新起改变 VCMAX25。两图纵轴范围不同。结果仅适用于该站这一段干旱过程。",
        color=muted,
        size=10.2,
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "output", "font"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    render(args.input, args.output, args.font)
