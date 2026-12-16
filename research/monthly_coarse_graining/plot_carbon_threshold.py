"""Plot the audited month directly from carbon_audit.py CSV outputs."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt


def plot(folder, font):
    with (folder / "109_dec1990.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    with (folder / "months.csv").open(encoding="utf-8") as source:
        (record,) = [
            r for r in csv.DictReader(source) if (r["site"], r["year"], r["month"]) == ("109.0-103.0", "1990", "12")
        ]
    day, limit, raw, draw = (np.array([float(row[k]) for row in rows]) for k in ("day", "limit", "raw", "draw"))
    np.testing.assert_allclose(draw, np.maximum(raw - limit, 0), rtol=0, atol=1e-12)
    navy, green, orange, gray = "#162d40", "#087c73", "#c25423", "#506272"
    mpl.rcParams.update(
        {
            "font.family": font,
            "font.size": 11,
            "text.color": navy,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.unicode_minus": False,
        }
    )
    fig, (ax, lower) = plt.subplots(2, 1, sharex=True, figsize=(10, 5.6), height_ratios=[2.2, 1])
    fig.subplots_adjust(left=0.08, right=0.967, bottom=0.16, top=0.79, hspace=0.38)
    fig.text(
        0.065, 0.92, f"月累计碳收入充足，仍有 {np.count_nonzero(draw > 0)} 天动用了已有碳库", size=18, weight="bold"
    )
    fig.text(0.065, 0.855, "109 站   /   1990 年 12 月      ·      每日碳量，单位为克碳每平方米", color=gray)
    for a in (ax, lower):
        a.set_xlim(0.4, 31.6)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dfe8ed", lw=0.8)
    ax.set_ylim(0, 0.77)
    ax.plot(day, limit, color=green, marker="o", ms=4, lw=2, label="当日可用于维持呼吸的上限（80% GPP）")
    ax.plot(day, raw, color=navy, lw=2, label="维持呼吸需求")
    ax.vlines(day[draw > 0], limit[draw > 0], raw[draw > 0], color=orange, lw=2.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.16), ncol=2, frameon=False, fontsize=10)
    lower.bar(day, draw, width=0.72, color=orange)
    lower.set_ylim(0, 0.21)
    lower.set_xticks([1, 5, 10, 15, 20, 25, 31])
    lower.set_xticklabels(["12 月 1 日", "5 日", "10 日", "15 日", "20 日", "25 日", "31 日"])
    lower.text(
        0,
        1.13,
        f"从已有碳库扣除的量      全月合计 {draw.sum():.3f} 克碳每平方米",
        transform=lower.transAxes,
        color=orange,
    )
    fig.text(
        0.065,
        0.025,
        f"按天核算的月 NPP 为 {float(record['npp']):.3f}，只按月总量计算为 {float(record['collapsed_npp']):.3f}。两种算法使用相同的月 GPP 和维持呼吸总量。",
        color=gray,
        fontsize=10,
    )
    fig.savefig(folder / "109_dec1990.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--font", default="Microsoft YaHei")
    args = parser.parse_args()
    plot(args.folder, args.font)
