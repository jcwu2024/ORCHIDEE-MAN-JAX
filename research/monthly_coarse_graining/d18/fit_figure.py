"""Paired D18 validation figure. Read the verified scores only, without replaying a site."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from audit_panel_alignment import require_matplotlib_panel_alignment
from matplotlib.ticker import MaxNLocator

from ..d17.split import require
from .fit_report import BASE, OTHER

SLATE, PALE = "#455968", "#D9E1E6"
MODELS = [
    (OTHER, "D17-C 第 8 轮", "#5D6872", "D"),
    ("D18-01", "微调 1 轮", "#17699C", "o"),
    ("D18-02", "微调 2 轮", "#B95116", "s"),
    ("D18-03", "微调 3 轮", "#00756B", "^"),
]
METRICS = (
    ("mae", "全程年末存量"),
    ("end_abs", "2010 年末存量"),
    ("net5_mae", "滚动五年净增"),
    ("late_net_abs", "后 15 年净增"),
)


def paired_effect(x, y):
    """Negative is better. Recompute the denominator after each single omission."""
    require(
        x.shape == y.shape and x.size == 67 and np.isfinite([x, y]).all() and np.all(x >= 0) and np.all(y >= 0),
        "require same 67 stations",
    )
    require((x.sum() - x > 0).all(), "reference has no dispersion")
    change = 100 * (y.sum() / x.sum() - 1)
    sensitivity = 100 * ((y.sum() - y) / (x.sum() - x) - 1)
    return dict(
        change=change,
        minimum=sensitivity.min(),
        maximum=sensitivity.max(),
        improved=int(np.sum(y < x)),
        worse=int(np.sum(y > x)),
        equal=int(np.sum(y == x)),
    )


def extract(root):
    data = pd.read_csv(root / "by_site.tsv", sep="\t", float_precision="round_trip")
    stats = json.loads((root / "verified.json").read_bytes())
    require(
        len(stats["common"]) == 67
        and data.strict.eq(True).all()
        and len(data) == 5 * 67
        and not data.duplicated(["epoch", "site"]).any(),
        "full strict panel only",
    )
    result = []
    for i, (metric, label) in enumerate(METRICS):
        for j, (organ, name) in enumerate((("AGB", "地上"), ("BGB", "地下"))):
            key = metric + "_" + organ
            table = data.pivot(index="site", columns="epoch", values=key).sort_index()
            require(table.index.tolist() == stats["common"], "station order")
            for model, _, _, _ in MODELS:
                effect = paired_effect(table[BASE].to_numpy(), table[model].to_numpy())
                check = stats["paired"][BASE + "__" + model]["metrics"][key]
                require(effect["improved"] == check["improved"] and effect["worse"] == check["worse"], "count")
                np.testing.assert_allclose(effect["change"], 100 * check["mean"] / table[BASE].mean(), atol=1e-11)
                result.append(
                    dict(
                        metric=key,
                        label=name + " · " + label,
                        position=7 - 2 * i - j,
                        model=model,
                        n=len(table),
                        baseline=table[BASE].mean(),
                        mean=table[model].mean(),
                        **effect,
                    )
                )
    return pd.DataFrame(result)


def plot(root, out):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": SLATE,
            "axes.axisbelow": True,
            "text.color": "#202D38",
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "d18-fit-01",
            "pdf.fonttype": 42,
        }
    )
    data = extract(root)
    out.mkdir(parents=True, exist_ok=False)
    data.to_csv(out / "effects.tsv", sep="\t", index=False, lineterminator="\n")
    fig, axes = plt.subplots(1, 2, figsize=(7.17, 6.1))
    fig.subplots_adjust(left=0.216, right=0.967, bottom=0.157, top=0.775, wspace=0.18)
    late = data[data.metric.str.startswith("late_net_abs_")]
    best = late.loc[late.groupby("metric")["mean"].idxmin()]
    require((best.model == "D18-02").all() and (best.change < 0).all(), "late-growth comparison")
    fig.text(0.035, 0.965, "微调第 2 轮的地上和地下生物量后 15 年净增误差最低", fontsize=11, weight="bold", va="top")
    fig.text(
        0.035,
        0.912,
        "基准为 D17-C 第 6 轮。全部模型在同一组 67 个验证站从 1961 年连续模拟至 2010 年。",
        fontsize=7.6,
        va="top",
        color=SLATE,
    )
    left, right = axes
    for ax, letter, label in zip(axes, "ab", ("平均绝对误差变化（%）", "绝对误差减小的站数"), strict=True):
        ax.text(-0.096, 1.045, letter, transform=ax.transAxes, weight="bold", fontsize=9.2, va="bottom")
        ax.text(0, 1.045, label, transform=ax.transAxes, weight="bold", fontsize=8.4, va="bottom")
        ax.grid(axis="x", color=PALE, lw=0.48)
        ax.set_ylim(-0.55, 7.55)
        ax.set_yticks(np.arange(8))
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", length=2.5, width=0.65, pad=3)
        for y in (1.5, 3.5, 5.5):
            ax.axhline(y, color=PALE, lw=0.55)
    ordered = data.drop_duplicates("position").sort_values("position")
    left.set_yticklabels(ordered.label, fontsize=7.2)
    right.tick_params(labelleft=False)
    left.axvline(0, color=SLATE, lw=0.85, ls="--")
    right.axvline(33.5, color=SLATE, lw=0.85, ls="--")
    left.set_xlim(
        5 * np.floor((min(-1, data.minimum.min()) - 1) / 5), 5 * np.ceil((max(1, data.maximum.max()) + 1) / 5)
    )
    left.xaxis.set_major_locator(MaxNLocator(nbins=5))
    right.set_xlim(-1.5, 68.5)
    right.set_xticks([0, 10, 20, 30, 40, 50, 60, 67])
    for j, (key, label, color, marker) in enumerate(MODELS):
        frame = data[data.model == key]
        y = frame.position + (1.5 - j) * 0.186
        left.hlines(y, frame.minimum, frame.maximum, color=color, lw=1.05, alpha=0.87)
        left.scatter(
            frame.change, y, label=label, marker=marker, c=color, s=16, edgecolors="white", linewidths=0.38, zorder=4
        )
        right.scatter(frame.improved, y, marker=marker, c=color, s=16, edgecolors="white", linewidths=0.38, zorder=4)
        if key == "D18-02":
            for idx, r in frame[frame.metric.str.startswith("late_net_abs_")].iterrows():
                right.text(
                    r.improved + 1.8,
                    y.loc[idx],
                    f"{int(r.improved)} 站",
                    va="center",
                    fontsize=7.3,
                    weight="bold",
                    color=color,
                )
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.028, 0.87),
        ncols=4,
        handletextpad=0.3,
        columnspacing=1.75,
        borderaxespad=0,
        fontsize=7.7,
    )
    fig.text(
        0.035,
        0.074,
        "左图负值表示误差减小。点为全体站结果，横线为逐一去掉一站重算的范围。右图虚线标出半数站。",
        fontsize=7.25,
        color=SLATE,
    )
    fig.text(
        0.035,
        0.035,
        "参照为同参数 Compact。每站等权，全程取 50 个年末，滚动五年取 46 段，后 15 年取 2010 年末减 1995 年末。",
        fontsize=7.25,
        color=SLATE,
    )
    qa = out / "qa"
    qa.mkdir()
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=qa / "layout.json",
        overlay_svg=qa / "layout.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
        require_panel_labels=True,
    )
    fig.savefig(out / "paired_effects.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "paired_effects.svg", metadata={"Date": None})
    fig.savefig(out / "paired_effects.png", dpi=600)
    fig.savefig(out / "paired_effects.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.tables, args.destination)
