"""Plot the two positive perturbations from the archived ordinary CPU trajectories."""

import argparse
import csv
import os
import tempfile
from pathlib import Path


def plot(folder):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    with (folder / "responses.csv").open(encoding="utf-8") as src:
        rows = {(r["parameter"], r["variable"], r["period"]): r for r in csv.DictReader(src)}
    navy, teal, rust, gray = "#172d43", "#007873", "#b34721", "#486174"
    mpl.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.size": 10,
            "text.color": navy,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.labelcolor": gray,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
    fig.subplots_adjust(left=0.093, right=0.962, top=0.69, bottom=0.214, wspace=0.115)
    fig.text(0.049, 0.90, "两种参数变化都增加地上生物量，地下响应方向相反", size=16, weight="bold")
    fig.text(
        0.05,
        0.822,
        "359 站    /    1963 年    /    ORCHIDEE-MAN    /    月均生物量相对基准的变化（kg 干物质/ha）",
        color=gray,
    )
    months = range(1, 13)
    for ax, name, label in zip(axes, ("AGB", "BGB"), ("地上生物量  AGB", "地下生物量  BGB")):
        ax.set(xlim=(0.6, 12.45), ylim=(-0.57, 0.57), xticks=list(months), yticks=[-0.5, -0.25, 0, 0.25, 0.5])
        ax.set_title(label, loc="left", fontsize=11, color=navy, weight="bold", pad=10)
        ax.grid(axis="y", lw=0.75, color="#dbe5e9")
        ax.axhline(0, color="#859aaa", lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for p, desc, color, marker in (
            ("vcmax25", "光合能力  VCMAX25  +0.01%", teal, "o"),
            ("alloc_min", "地上边材分配参数  ALLOC_MIN  +0.05%", rust, "s"),
        ):
            changes = [1000 * float(rows[p, name, str(m)]["plus_change"]) for m in months]
            ax.plot(months, changes, label=desc, lw=2.0, marker=marker, ms=4, color=color)
    axes[0].legend(loc="lower left", frameon=False, fontsize=9.5, handlelength=2.4, labelspacing=0.82)
    fig.text(
        0.05,
        0.071,
        "横轴为月份。两次扰动分别从同一上年末状态连续运行一年。幅度为导数校验所用小步长，不能直接比较参数强弱。",
        size=9,
        color=gray,
    )
    with (folder / "responses.png").open("xb") as dst:
        fig.savefig(dst, format="png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    with tempfile.TemporaryDirectory(prefix="orchidee-monthly-response-") as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        plot(parser.parse_args().folder)
