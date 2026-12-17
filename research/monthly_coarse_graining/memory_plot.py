"""Render the timing experiment with a local CJK font. Run under py312."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt


def render(root, output, font):
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=font).get_name()
    ink, muted, grid = "#132e3d", "#466070", "#dfe8eb"
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": ink,
            "axes.unicode_minus": False,
        }
    )
    modes = ["move_positive", "move_to_zero", "mean_positive", "mean_all"]
    labels = ["只在有光合的日子间微调", "把极少量移给零光合日", "只在有光合的日子均摊", "按全月天数均摊"]

    def read(site):
        with (root / "fit/recovery.csv").open(encoding="utf8") as stream:
            rows = {r["mode"]: r for r in csv.DictReader(stream) if r["site"].startswith(site + ".")}
        return [float(rows[k]["bias_pct"]) for k in modes]

    dry, other = read("109"), read("359")
    fig = plt.figure(figsize=(11.6, 5.25), facecolor="white")
    fig.text(0.042, 0.89, "月 GPP 总量相同，推算的碳驻留时间可以相差近 18%", fontsize=19, weight="bold")
    fig.text(
        0.044, 0.81, "109 站  ·  用 1962–1981 年的年均地上生物量反演一个参数，其余参数固定", color=muted, fontsize=12
    )
    ax = fig.add_axes([0.30, 0.26, 0.65, 0.47])
    ax.set_xlim(0, 21)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks([0, 5, 10, 15, 20], ["0%", "+5%", "+10%", "+15%", "+20%"])
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.tick_params(length=0, pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=grid, zorder=0)
    ax.set_axisbelow(True)
    for i, v in enumerate(dry):
        y = 3 - i
        c = ["#287765", "#13778a", "#386298", "#b04e2d"][i]
        ax.hlines(y, 0, max(v, 0), linewidth=3.4, color=c)
        ax.scatter([max(v, 0)], [y], s=80, color=c, zorder=3, clip_on=False)
        ax.text(
            max(v, 0) + 0.55,
            y,
            "约 0%" if abs(v) < 0.001 else f"+{v:.2f}%",
            va="center",
            color=c,
            weight="bold",
            fontsize=12,
        )
    fig.text(
        0.043,
        0.12,
        f"图中为相对原始参数的偏差。对照站 359 在相同四项试验中的最大绝对偏差为 {max(map(abs, other)):.3f}%。",
        fontsize=10.5,
    )
    fig.text(
        0.043,
        0.054,
        "数据来自 v6 模拟存档。试验给定水热条件与每日光合输入，逐日更新碳库和呼吸。",
        color=muted,
        fontsize=10,
    )
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=146)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "output", "font"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    render(args.input, args.output, args.font)
