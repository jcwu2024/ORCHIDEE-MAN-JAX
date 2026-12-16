"""Plot annual counts for the fixed training cohort."""

import argparse
import csv
import os
import tempfile
from pathlib import Path


def plot(folder):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    with (folder / "summary/years.csv").open(encoding="utf-8") as src:
        data = list(csv.DictReader(src))
    x = [int(r["step"]) for r in data]
    navy, teal, rust = "#172d43", "#047b79", "#b8461e"
    mpl.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.size": 10,
            "text.color": navy,
            "xtick.color": navy,
            "ytick.color": navy,
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    fig.subplots_adjust(left=0.085, right=0.92, top=0.76, bottom=0.24)
    fig.text(0.065, 0.885, "前 10 年有 32 站出现过负细根分配，到第 44 年累计有 181 站", weight="bold", size=16)
    fig.text(
        0.065, 0.808, "原始 Fortran 年史   /   535 个训练站点   /   累计出现过该现象的站点数", color="#506272", size=10
    )
    ax.set(xlim=(1, 44), ylim=(0, 200), xticks=[1, 5, 10, 15, 20, 25, 30, 35, 40, 44], yticks=[0, 50, 100, 150, 200])
    ax.grid(axis="y", color="#dce5ea", linewidth=0.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    for field, label, color in [
        ("negative_ever", "年均细根分配为负", teal),
        ("negative_near_gpp_ever", "同年细根分配为负、库存近零且 GPP 为正", rust),
    ]:
        vals = [int(r[field]) for r in data]
        ax.plot(x, vals, color=color, lw=2.5, label=label)
        ax.scatter(x[9::10], vals[9::10], color=color, s=23, zorder=4)
        ax.text(44.5, vals[-1], str(vals[-1]), color=color, weight="bold", va="center", size=12)
    ax.legend(loc="upper left", frameon=False, handlelength=2)
    ax.set_xlabel("从 1961 年起算的模拟年序", labelpad=6)
    fig.text(
        0.065,
        0.034,
        "每站在每条曲线中最多计一次。库存近零指年均细根碳不超过 $10^{-7}$ g C/m²。模拟年序与模型内部年龄不同。",
        fontsize=9,
        color="#506272",
    )
    fig.savefig(folder / "root_screen.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    with tempfile.TemporaryDirectory(prefix="orchidee-root-history-") as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        plot(parser.parse_args().folder)
