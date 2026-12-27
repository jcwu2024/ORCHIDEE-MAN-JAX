"""Draw the two directly isolated D7C events from checked numerical evidence only."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import readback_switches_20261227 as check


def draw(archive, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    preferred = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC")
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in preferred if f in available)
    plt.rcParams.update({"font.family": font, "font.size": 11, "axes.unicode_minus": False})
    ink = "#172e40"
    teal = "#00796e"
    orange = "#b74b22"
    grey = "#486375"
    line = "#d9e2e5"
    fig = plt.figure(figsize=(12.6, 6.6), dpi=160, facecolor="white")
    fig.text(0.055, 0.9, "同一站点，两种会改变生物量响应的跳变", fontsize=21, weight="bold", color=ink)
    fig.text(
        0.055,
        0.842,
        "319.0-073.0    /    冻结 D7C    /    1961 年    /    分别从第 160、301 天末的原参状态重启",
        color=grey,
    )
    ax, bx = [fig.add_axes([x, 0.315, 0.38, 0.38]) for x in (0.09, 0.59)]
    for a in (ax, bx):
        a.spines[["left", "right", "top"]].set_visible(False)
        a.spines["bottom"].set_color(line)
        a.tick_params(colors=grey, length=0, pad=6)
        a.grid(axis="y", color=line, linewidth=0.75)
        a.axhline(0, color=grey, lw=1.0)
        a.set_axisbelow(True)
    fig.text(0.055, 0.754, "A   第 177 天根层去留改变 BGB 响应方向", fontsize=14, weight="bold", color=ink)
    fig.text(0.555, 0.754, "B   第 327 天唯一一次光合消失，NPP 升高", fontsize=14, weight="bold", color=ink)
    first = check.D + "_161"
    src = archive.load("plain-01", first)
    h = archive.runs["plain-01"]["windows"][first]["steps"]
    selected = (0.001, 0.0032, 0.0033, 0.004)
    fd = np.array([src["scores.central"][0, h.index(d), 3] for d in selected])
    grad = src["forward"][0, -1, 3]
    rescued = [
        archive.runs["roots-01"]["isolated"]["dry_root_" + suffix]["counterfactual"][3] for suffix in ("33", "40")
    ]
    ax.axhline(grad, color=teal, linestyle="--", lw=1.6)
    ax.scatter(np.arange(4), fd, c=[ink, ink, orange, orange], s=74, zorder=5)
    ax.scatter([2, 3], rescued, c=teal, marker="D", s=62, zorder=5)
    for j, y in enumerate(fd):
        ax.text(
            j, y + (0.032 if y > 0 else -0.06), f"{y:+.3f}", ha="center", fontsize=10, color=ink if y > 0 else orange
        )
    ax.set(xlim=(-0.43, 3.43), ylim=(-0.41, 0.235), yticks=[-0.3, -0.15, 0, 0.15])
    ax.set_xticks(range(4), [f"±{d * 100:.2f}%" for d in selected])
    ax.set_ylabel("第 188 天 BGB 对倍率的斜率", color=grey)
    ax.set_xlabel("VCMAX25 相对扰动（分档）", color=grey, labelpad=8)
    other = archive.load("brackets-01", "last_lit")
    v = np.array([other[side + ".obs"][25, [0, 4, 1]] for side in ("lo", "hi")])
    bx.bar(np.arange(3) - 0.16, v[0], color=ink, width=0.29)
    bx.scatter(np.arange(3) + 0.16, v[1], color=orange, s=68, zorder=4)
    for j, y in enumerate(v[0]):
        bx.text(j - 0.16, y + (0.05 if y > 0 else -0.12), f"{y:+.3f}", ha="center", fontsize=10, color=ink)
        bx.text(j + 0.16, -0.125 if y >= 0 else 0.07, "≈ 0", ha="center", fontsize=10, color=orange)
    bx.set(xlim=(-0.5, 2.5), ylim=(-0.77, 0.8), yticks=[-0.6, -0.3, 0, 0.3, 0.6])
    bx.set_xticks(range(3), ["GPP", "维持呼吸", "NPP"])
    bx.set_ylabel("日碳量（g C / m² / 天）", color=grey)
    bx.set_xlabel("VCMAX25 增幅约 1.735% 的门限两侧", color=grey, labelpad=8)
    fig.text(0.055, 0.143, "圆点为中心差分，虚线为原始 AD。菱形为单项复放。", color=grey, fontsize=10.6)
    fig.text(0.055, 0.098, "只在减参侧恢复第 10 层的判干结果，斜率回到 +0.145 附近。", color=grey, fontsize=10.6)
    fig.text(0.555, 0.143, "深色柱为微正 GPP 日，橙点为零 GPP 日。", color=grey, fontsize=10.6)
    fig.text(0.555, 0.098, "储备不足时，补记抵消呼吸需求，NPP 随之升高。", color=grey, fontsize=10.6)
    fig.text(
        0.055,
        0.028,
        "BGB 单位为 Mg 干物质 / ha。两图均为短窗诊断，不能外推 D9 的事件时间或长期偏差。",
        fontsize=9.3,
        color=grey,
    )
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", metadata={"Software": "Compact switch diagnostics"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(check.Archive(args.root, json.loads((check.HERE / "SWITCH_CASES.json").read_bytes())), args.output)


if __name__ == "__main__":
    main()
