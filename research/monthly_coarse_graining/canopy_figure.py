"""Plot the signed D11 paired changes. Read only existing remote summaries.

One quantitative grid asks whether a lower station-mean error after the long
epoch coincides with improvement at most sites, for both physical references.
No resampling, inference, new forecasts or recomputation of station errors.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from . import canopy_data as data
from .delivery_capture import verify

ARMS = ("m96", "intraday")
STYLES = (("#12658B", "o", "M96"), ("#AD4D17", "D", "日内注意力"))
GATES = {"strict": "严格入口", "signed": "允许微负日 GPP"}
FIELDS = (("mae", "50 个年末"), ("end_abs", "2010 年末"), ("net5_mae", "五年净增"), ("late_net_abs", "后 15 年净增"))
REFERENCES = (("compact", "紧凑列"), ("native", "完整 JAX"))


def rows(folder, pin):
    summary = data.sealed(folder, pin)
    verify(tuple(summary["arms"]) == ARMS, "both final arms required")
    path = data.checked(folder / "changes.tsv", summary["tables"]["changes"])
    points = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            arm = r["scope"]
            if arm not in ARMS:
                continue
            gate, ref, metric = r["mode"], r["reference"], r["metric"]
            pair = (r["before"], r["after"])
            key = (arm, gate, ref, metric)
            common = int(r["common"])
            verify(
                key not in points
                and pair == (arm + "-J", arm + "-F")
                and int(r["total"]) == 68
                and sum(int(r[k]) for k in ("improved", "worse", "tied")) == common
                and common == len(summary["summary"][f"{arm}/{ref}/{gate}"]["common"])
                and common > 0
                and math.isfinite(float(r["delta"])),
                "unpaired change",
            )
            points[key] = (float(r["delta"]), f"{r['improved']} / {common}")
    plot = {}
    for mode in GATES:
        plot[mode] = [
            (name, stock, title, [points[arm, mode, ref, field + "_" + stock] for arm in ARMS])
            for ref, name in REFERENCES
            for stock in ("AGB", "BGB")
            for field, title in FIELDS
        ]
    return plot


def draw(lines, mode, limits, out):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from audit_panel_alignment import require_matplotlib_panel_alignment
    from matplotlib import font_manager
    from matplotlib.ticker import MaxNLocator

    font_manager.findfont("Microsoft YaHei", fallback_to_default=False)
    dark = "#192D3D"
    quiet = "#435567"
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
            "font.size": 7.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "text.color": dark,
            "xtick.color": quiet,
            "axes.edgecolor": quiet,
            "axes.unicode_minus": True,
        }
    )
    fig, ax = plt.subplots(figsize=(183 / 25.4, 151 / 25.4))
    fig.subplots_adjust(left=0.313, right=0.776, bottom=0.173, top=0.805)
    fig.text(0.026, 0.944, "把联合训练从两年延长到 50 年，生物量误差如何变化？", fontsize=11.6, weight="bold")
    fig.text(0.971, 0.945, GATES[mode], ha="right", fontsize=8, color=quiet)
    fig.text(0.026, 0.889, "逐站比较同一网络的前后两次结果。点越靠左，平均误差降幅越大。", color=quiet, fontsize=8)
    for x, (color, shape, title) in zip((0.741, 0.834), STYLES, strict=True):
        ax.plot(x, 0.897, marker=shape, color=color, ms=4.5, mew=0, transform=fig.transFigure, clip_on=False)
        fig.text(x + 0.017, 0.889, title, color=color, fontsize=8)
    positions = (0.027, 0.125, 0.203, 0.546, 0.838, 0.936)
    for j, label in enumerate(("参照", "生物量", "指标", "平均绝对误差的变化", "M96", "注意力")):
        fig.text(positions[j], 0.835, label, ha="left" if j < 3 else "center", fontsize=7.5, weight="bold")
    ax.set_ylim(15.65, -0.65)
    ax.set_yticks([])
    ticks = MaxNLocator(nbins=6, steps=(1, 2, 2.5, 5, 10)).tick_values(*limits)
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.tick_params(axis="x", labelsize=7, length=2.6, pad=3)
    ax.axvline(0, color="#778A97", linewidth=0.85)
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=0.42, color="#DDE5E9")
    for i, (ref, stock, title, pair) in enumerate(lines):
        y = 0.805 - (i + 0.65) * (0.805 - 0.173) / 16.3
        for j, label in enumerate((ref if i % 8 == 0 else "", stock if i % 4 == 0 else "", title)):
            if label:
                fig.text(positions[j], y, label, va="center", fontsize=7.6, weight="bold" if j < 2 else "normal")
        if i and i % 4 == 0:
            left = 0.026 if i == 8 else 0.119
            divider = y + 0.5 * (0.805 - 0.173) / 16.3
            ax.plot([left, 0.973], [divider] * 2, lw=0.6, color="#B9C7D0", transform=fig.transFigure, clip_on=False)
        for j, ((delta, count), (color, shape, _)) in enumerate(zip(pair, STYLES, strict=True)):
            row = i + (j - 0.5) * 0.37
            ax.plot([0, delta], [row, row], lw=1.25, color=color, solid_capstyle="round")
            ax.plot(delta, row, marker=shape, ms=4.2, color=color, mew=0, clip_on=False)
            fig.text(positions[j + 4], y, count, va="center", ha="center", color=color, fontsize=7.3)
    fig.text(0.545, 0.099, "长程训练减短窗训练（吨干物质 / 公顷）", ha="center", fontsize=7.5)
    fig.text(0.892, 0.099, "改善站数 / 可比站数", ha="center", fontsize=7.5)
    fig.text(
        0.026,
        0.057,
        "每个网络只比较训练前后均跑通且有物理参照的开发站。各站等权，两个参照组有重叠。",
        color=quiet,
        fontsize=7.1,
    )
    fig.text(
        0.026,
        0.024,
        "AGB 为地上生物量，BGB 为地下生物量。五年净增取 46 个滚动窗口，后 15 年净增取 2010 与 1995 年末之差。",
        color=quiet,
        fontsize=7.1,
    )
    fig.canvas.draw()
    prefix = out / mode
    require_matplotlib_panel_alignment(fig, json_out=str(prefix) + ".alignment.json", strict=True)
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(prefix.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    values = rows(a.scores, a.pin)
    # One range for both sign gates, always including zero and every observed change.
    changes = [0.0] + [d for rows_ in values.values() for *_, pair in rows_ for d, _ in pair]
    limits = 1.07 * min(changes), 1.07 * max(changes)
    verify(limits[0] < limits[1], "empty axis")
    a.out.mkdir(parents=True, exist_ok=False)
    for mode in GATES:
        draw(values[mode], mode, limits, a.out)
    with (a.out / "source.json").open("x", encoding="utf8") as f:
        json.dump(dict(scores=a.pin, arms=ARMS, points=values), f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
