"""Training and annual stock errors for the same four terminal D3 networks."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation

from .large_figure import AMBER, BLUE, GREEN, GRID, INK, NAMES, SLATE

STYLES = {
    "P3-m48": (INK, "o", "-"),
    "P3-m96": (BLUE, "s", (0, (4, 1.7))),
    "P3-wide": (AMBER, "^", (0, (2, 1.4))),
    "P3-lstm": (GREEN, "D", "-"),
}


def extract(history, annual, total, common, eligible):
    out = {}
    for key in STYLES:
        item = {}
        training = [r for r in history if r["cohort"] + "-" + r["model"] == key]
        if len(training) != 27 or any(int(r["steps"]) != total for r in training):
            raise ValueError("unmatched training roster")
        for phase, count, loss in (("conditional", 18, "water"), ("joint", 9, "carbon")):
            part = [r for r in training if r["phase"] == phase]
            if [int(r["cycle"]) for r in part] != list(range(1, count + 1)):
                raise ValueError("incomplete phase")
            item[loss] = [float(r[loss]) for r in part]
        series = [r for r in annual if (r["model"], r["mode"]) == (key, "strict")]
        if [int(r["year"]) for r in series] != list(range(1961, 2011)) or any(
            int(r["n"]) != common or int(r["eligible"]) != eligible for r in series
        ):
            raise ValueError("unmatched years or stations")
        for stock in ("AGB", "BGB"):
            item[stock] = [float(r["mae_" + stock]) for r in series]
        if any(not np.isfinite(vals).all() or min(vals) < 0 for vals in item.values()):
            raise ValueError("invalid error measure")
        out[key] = item
    return out


def load(source):
    raw = (source / "LARGE_MANIFEST.json").read_bytes()
    doc = json.loads(raw)
    note = json.loads((source / "LARGE_ANNUAL_MANIFEST.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != note["source"] or doc["absent"]:
        raise ValueError("incomplete annual comparison")

    def read(name, pin):
        table = (source / name).read_bytes()
        if hashlib.sha256(table).hexdigest() != pin:
            raise ValueError("changed figure data")
        return list(csv.DictReader(io.StringIO(table.decode("utf8")), delimiter="\t"))

    history = read("LARGE_HISTORY.tsv", doc["tables"]["LARGE_HISTORY.tsv"])
    annual = read("LARGE_ANNUAL.tsv", note["annual"])
    (total,) = {doc["models"][key]["training"]["sites"] for key in STYLES}
    n, eligible = len(note["common"]["strict"]), len(note["eligible"])
    if not 0 < n <= eligible <= total:
        raise ValueError("station counts")
    return extract(history, annual, total, n, eligible), total, n, eligible


def draw(source, out):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    data, total, n, eligible = load(source)
    out.mkdir(parents=True, exist_ok=False)
    (out / "measurements.json").write_text(
        json.dumps(dict(total=total, common=n, eligible=eligible, curves=data), indent=2, allow_nan=False),
        encoding="utf8",
    )
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
            "font.size": 7.3,
            "axes.labelsize": 7.5,
            "axes.labelcolor": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 144 / 25.4), facecolor="white")
    fig.subplots_adjust(left=0.108, right=0.963, top=0.848, bottom=0.167, hspace=0.74, wspace=0.31)
    panels = (
        ("water", "条件训练中的水热与根系损失", [1, 6, 12, 18]),
        ("carbon", "自主训练中的碳损失", [1, 3, 5, 7, 9]),
        ("AGB", "地上生物量的年末平均绝差", [1961, 1970, 1980, 1990, 2000, 2010]),
        ("BGB", "地下生物量的年末平均绝差", [1961, 1970, 1980, 1990, 2000, 2010]),
    )
    for ax, letter, (field, title, ticks) in zip(axes.flat, "abcd", panels, strict=True):
        training = ticks[0] == 1
        x = np.arange(ticks[0], ticks[-1] + 1)
        for dx, label, size in ((-43, letter, 10), (-30, title, 8.7)):
            offset = ScaledTranslation(dx / 72, 12 / 72, fig.dpi_scale_trans)
            ax.text(0, 1, label, transform=ax.transAxes + offset, fontsize=size, weight="bold", va="baseline")
        if not training:
            ax.axvspan(1995.5, 2010.5, facecolor="#EFF3F7", edgecolor="none", zorder=-1)
        for j, (key, (color, marker, style)) in enumerate(STYLES.items()):
            ax.plot(
                x,
                data[key][field],
                lw=1.05,
                color=color,
                ls=style,
                marker=marker,
                markevery=1 if training else (j, 6),
                ms=3.2,
                mec="white",
                mew=0.34,
                label=NAMES[key],
            )
        ax.set_xticks(ticks)
        ax.set_xlim(x[0] - 0.35, x[-1] + 0.5)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.45)
        ax.tick_params(length=2.5, pad=3, color=SLATE, labelcolor=SLATE)
        ax.spines[["left", "bottom"]].set_color(SLATE)
        ax.set_xlabel("训练轮次" if training else "年份", labelpad=4)
        ax.set_ylabel("平均损失" if training else "吨干物质/公顷", labelpad=5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        ncol=4,
        fontsize=7.7,
        handlelength=2.8,
        handletextpad=0.5,
        columnspacing=2.3,
    )
    fig.text(
        0.027,
        0.049,
        f"上排为 {total} 个训练站每轮的平均损失。每站每轮抽取一种参数配置，两阶段的目标和尺度不同。",
        color=SLATE,
        fontsize=7.1,
    )
    fig.text(
        0.027,
        0.020,
        f"下排为四种模型均严格通过的 {n}/{eligible} 个长记录站。每站从 1961 年连续推演，阴影为 1996–2010 年。",
        color=SLATE,
        fontsize=7.1,
    )
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=out / "alignment.json",
        overlay_svg=out / "alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(out / "learning.pdf")
    fig.savefig(out / "learning.svg")
    fig.savefig(out / "learning.png", dpi=320)
    fig.savefig(out / "learning.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.tables, args.output)
