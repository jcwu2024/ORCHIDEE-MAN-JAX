"""Plot the seven-site development comparison only from the final verified report."""

import argparse
import json
from pathlib import Path

import numpy as np

from .delivery_capture import sha, verify

COLUMNS = ("D", "A0", "A")
LABELS = ("参数响应误差 D", "原参数下的误差 A0", "全部情景误差 A")


def audit(report):
    """Check the common rows against the original scores before plotting."""
    names = ("pair_zero", "pair_delta")
    data = report["strict"]["validation"]
    comparison = report["comparison"]["strict"]["validation"]
    ids = [r["site"] for r in data[names[0]]["roster"]["rows"]]
    verify(len(ids) == len(set(ids)) == comparison["scheduled"] == 8, "original development denominator")
    for n in names:
        verify(report["training"]["fits"][n]["fit"]["step"] == 1160, "last update only")
        verify(set(data[n]["sites"]) == set(ids), "development sites")
    paired = [s for s in ids if all(data[n]["sites"][s]["status"] == "ok" for n in names)]
    verify(sorted(paired) == comparison["paired_sites"] and len(paired) > 1, "common sites")
    x = np.empty((len(COLUMNS), len(paired), 2))
    for j, n in enumerate(names):
        for i, s in enumerate(paired):
            score = data[n]["sites"][s]["score"]
            base = score["trajectory"]["base"]
            verify(len(base) == 6, "all six channels")
            x[:, i, j] = score["D"], np.mean(list(base.values())), score["A"]
    verify(np.isfinite(x).all() and np.min(x) >= 0, "non-negative normalized errors")
    delta = x[:, :, 1] - x[:, :, 0]
    leave = (delta.sum(axis=1, keepdims=True) - delta) / (len(paired) - 1)
    for i, col in enumerate(COLUMNS):
        raw = comparison["contrast"][col]
        np.testing.assert_allclose(delta[i], [raw["by_site"][s] for s in paired], atol=1e-12, rtol=0)
        np.testing.assert_allclose(leave[i], [raw["leave_out"][s] for s in paired], atol=1e-12, rtol=0)
        np.testing.assert_allclose(delta[i].mean(), raw["statistics"]["mean"], atol=1e-12, rtol=0)
    return paired, x, leave, len(ids)


def plot(report, base, *, check):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    from .scaling_figures import BLUE, INK, MUTED, ORANGE, TEAL, canvas, export, panel

    ids, values, leave, denom = audit(report)
    count = len(ids)
    fig = canvas(143)
    grid = fig.add_gridspec(
        2, 3, left=0.134, right=0.965, bottom=0.183, top=0.769, hspace=0.64, wspace=0.38, height_ratios=[1.6, 1.0]
    )
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    bottom = fig.add_subplot(grid[1, :])
    better = int(np.count_nonzero(values[0, :, 1] < values[0, :, 0]))
    fig.text(
        0.038,
        0.948,
        f"额外学习调参前后的变化，{count} 个验证站中有 {better} 个站的响应误差下降",
        fontsize=11.3,
        weight="bold",
    )
    fig.text(
        0.038,
        0.894,
        f"开发验证共 {denom} 个名额，两个版本都完成的 {count} 个站参与配对。每行连接同一站的两次结果，横轴误差越小越好。",
        fontsize=7.8,
        color=MUTED,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, markerfacecolor="white", marker="o", markersize=5, ls="none", label="常规目标"),
            Line2D([], [], color=ORANGE, marker="D", markersize=4.3, ls="none", label="额外学习参数响应"),
        ],
        ncols=2,
        loc="center right",
        bbox_to_anchor=(0.977, 0.854),
        fontsize=7.6,
    )
    y = np.arange(count + 1)
    for i, (ax, title) in enumerate(zip(axes, LABELS, strict=True)):
        panel(ax, "abc"[i], title)
        x = np.vstack((values[i], values[i].mean(axis=0)))
        ax.set_ylim(count + 0.6, -0.58)
        ax.set_yticks(y, [s[:3] for s in ids] + ["站均"])
        ax.set_xlim(0, max(0.01, 1.07 * x.max()))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(False)
        ax.axhline(count - 0.5, color=MUTED, lw=0.45, ls=(0, (3, 2)))
        ax.hlines(y, x[:, 0], x[:, 1], color="#8998AA", linewidth=1.1)
        ax.scatter(x[:, 0], y, s=24, facecolors="white", edgecolors=BLUE, linewidths=1.15, zorder=3)
        ax.scatter(x[:, 1], y, s=11, color=ORANGE, marker="D", edgecolors="none", zorder=4)
    axes[0].set_ylabel("站号")
    panel(bottom, "d", "逐次去掉一个站，检查平均误差的变化是否依赖单个站")
    effect = (values[:, :, 1] - values[:, :, 0]).mean(axis=1)
    extent = max(np.max(np.abs(leave)), np.max(np.abs(effect)), 1e-5) * 1.13
    bottom.grid(False)
    bottom.axvline(0, lw=0.7, color=MUTED, ls=(0, (4, 2)))
    bottom.set(
        xlim=(-extent, extent), ylim=(2.6, -0.6), yticks=[0, 1, 2], yticklabels=["响应 D", "原参数 A0", "全部 A"]
    )
    bottom.xaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=3))
    for i, vec in enumerate(leave):
        bottom.hlines(i, vec.min(), vec.max(), lw=1.0, color="#8BA0B3")
        bottom.scatter(
            vec, np.full_like(vec, i), s=14, facecolors="white", edgecolors="#657D94", linewidths=0.85, zorder=3
        )
        bottom.scatter(effect[i], i, marker="D", color=TEAL, s=28, zorder=4)
        flipped = np.flatnonzero(vec * effect[i] < 0)
        if len(flipped) == 1:
            j = int(flipped[0])
            left = vec[j] < 0
            bottom.annotate(
                f"去掉 {ids[j][:3]} 站",
                xy=(vec[j], i),
                xytext=(-6 if left else 6, 0),
                textcoords="offset points",
                ha="right" if left else "left",
                va="center",
                fontsize=7.2,
                color=MUTED,
            )
    bottom.set_xlabel("加响应目标后的误差 − 常规目标的误差     (负值表示改善)", color=INK)
    fig.text(
        0.038,
        0.069,
        "上图给出标准化误差，各图横轴范围不同。下图菱形为全部配对站的平均变化，空心点为每次去掉一站后的平均变化。",
        fontsize=7.1,
        color=MUTED,
    )
    fig.text(
        0.038,
        0.030,
        "线段连接最小值与最大值，仅表示对站点选择的敏感性。两组均用相同 29 站训练，只比较固定种子的第 1,160 步。",
        fontsize=7.1,
        color=MUTED,
    )
    export(fig, base, audit=check)


def run(args):
    raw = (args.review / "run.json").read_bytes()
    receipt = json.loads((args.review / "complete.json").read_bytes())
    verify(
        sha(raw) == receipt["run"] and sha((args.review / "paired.csv").read_bytes()) == receipt["paired"],
        "unverified final assessment",
    )
    report = json.loads(raw)
    args.output.mkdir(exist_ok=False, parents=True)
    plot(report, args.output / "response_comparison", check=args.audit)
    (args.output / "source.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--review", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--audit", action="store_true")
    run(cli.parse_args())
