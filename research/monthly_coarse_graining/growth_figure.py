"""D4 mechanism figure. Do large-error site interventions transfer to other training sites?

Quantitative grid, double-column 183 x 131 mm, 7 pt minimum. Show all three
preselected trajectories (underestimate, overshoot, late excess) against paired
effects for the separate 63 sites. The latter can overturn the apparent ranking.
The comparison is conditional on a frozen network and injected physical fields.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

INK = "#182f43"
SUBTLE = "#506578"
ROYAL = "#3557a2"
TEAL = "#007b79"
GOLD = "#bf5925"
PURPLE = "#765598"
CLOUD = "#eaf2f7"


def configure():
    mpl.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.5, "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "d4",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SUBTLE,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .6,
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.color": SUBTLE, "ytick.color": SUBTLE, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False,
        "lines.solid_capstyle": "round", "axes.unicode_minus": True, "path.simplify": False,
    })


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, pin):
    require(digest(path) == pin, str(path))
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def data(folder, name, rows):
    with (folder / (name + ".tsv")).open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, delimiter="\t", fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def heading(fig, title, note):
    fig.text(.044, .962, title, fontsize=11, weight="bold", va="center")
    fig.text(.044, .907, note, fontsize=7.5, color=SUBTLE, va="center")


def letter(ax, key, text):
    ax.annotate(key, (0, 1), xycoords="axes fraction", xytext=(-15, 8), textcoords="offset points",
                weight="bold", fontsize=9, va="baseline", ha="left", annotation_clip=False)
    ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                fontsize=8, va="baseline", ha="left", annotation_clip=False)


def years(ax, ticks=(1961, 1980, 1995, 2010)):
    ax.set_xlim(1960.4, 2010.6)
    ax.set_xticks(ticks, [str(k) for k in ticks])
    ax.axvspan(1995.5, 2010.6, fc=CLOUD, lw=0, zorder=-2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.45, color="#d9e2e8")


def export(fig, folder, name, info, labels):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=folder / (name + ".alignment.json"),
        overlay_svg=folder / (name + ".alignment.svg"), panel_ids=list(labels),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
    )
    fig.savefig(folder / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(folder / (name + ".svg"), metadata={"Date": None})
    fig.savefig(folder / (name + ".png"), dpi=300)
    fig.savefig(folder / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    info.update(matplotlib=mpl.__version__, files={p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
    (folder / (name + ".json")).write_bytes((json.dumps(info, indent=2, allow_nan=False) + "\n").encode())


RECEIPT = "cde3cca6116f73526d9d120f96706da82f65c3b7bad1909e935445a05a058dac"
GROUP = ("293.0-085.0", "301.0-081.0", "305.0-087.0")
STYLES = {
    "physical": ("物理参照", INK, "-", 1.5),
    "zero": ("M96 自主", GOLD, "-", 1.45),
    "moisture_roots": ("替换湿度并重算取水", TEAL, "--", 1.4),
    "temperature": ("只替换土温", PURPLE, ":", 1.55),
}
ARMS = {
    "temperature": ("土温", 63), "moisture_roots": ("湿度与取水", 63),
    "supply": ("供水与生长压力", 63), "qsurf": ("地表比湿", 62), "moisture": ("湿度仅供生长", 62),
}


def evidence(source):
    report = source / "run.json"
    require(digest(report) == RECEIPT, "budget receipt")
    files = json.loads(report.read_bytes())["files"]

    def rows(k):
        return table(source / (k + ".tsv"), files[k]["sha256"])

    curves = [r for r in rows("selected") if r["arm"] in STYLES]
    gains = [r for r in rows("paired") if r["group"] == "others" and r["arm"] in ARMS
             and r["metric"] in ("AGB_mae", "BGB_mae")]
    require(len(curves) == 600 and len(gains) == 10, "comparison count")
    for s in GROUP:
        for a in STYLES:
            y = [int(r["year"]) for r in curves if (r["site"], r["arm"]) == (s, a)]
            require(y == list(range(1961, 2011)), "missing trajectory")
    for r in gains:
        require(int(r["sites"]) == ARMS[r["arm"]][1], "wrong denominator")
        require(abs(float(r["zero"]) - float(r["changed"]) - float(r["improvement"])) < 1e-10, "contrast")
    return curves, gains


def trajectories(fig, grid, curves):
    for i, (site, limits) in enumerate(zip(GROUP, ((90, 20), (224, 50), (125, 30)), strict=True)):
        ax = fig.add_subplot(grid[0, 2*i:2*i+2])
        letter(ax, "abc"[i], site)
        years(ax)
        top, step = limits
        ax.set_ylim(0, top)
        ax.set_yticks(range(0, top, step))
        if i == 0:
            ax.set_ylabel("年末 AGB（吨干物质/公顷）")
        for key, (label, color, style, width) in STYLES.items():
            ys = [float(r["AGB"]) for r in curves if r["site"] == site and r["arm"] == key]
            require(0 <= min(ys) < max(ys) < top, "AGB plot range")
            ax.plot(range(1961, 2011), ys, color=color, lw=width, ls=style, label=label)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="center", ncol=4, columnspacing=2,
               bbox_to_anchor=(.52, .852), handlelength=2.7)


def effects(fig, grid, gains):
    vals = {(r["metric"], r["arm"]): r for r in gains}
    for i, (pool, label, limits, ticks) in enumerate((
        ("AGB", "地上生物量", (-1.9, .79), [-1.5, -1, -.5, 0, .5]),
        ("BGB", "地下生物量", (-.68, .32), [-.6, -.4, -.2, 0, .2]),
    )):
        ax = fig.add_subplot(grid[1, i*3:i*3+3])
        letter(ax, "de"[i], label + "  " + pool)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_ylim(-.55, 4.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        tick_labels = [f"{name}  ({n})" for name, n in ARMS.values()] if i == 0 else [""] * len(ARMS)
        ax.set_yticks(range(4, -1, -1), tick_labels)
        ax.axvline(0, color=SUBTLE, lw=.65, zorder=0)
        for j, key in enumerate(ARMS):
            row = vals[pool + "_mae", key]
            x, low, high = (float(row[k]) for k in ("improvement", "min_leave", "max_leave"))
            require(limits[0] < low <= x <= high < limits[1], "gain plot range")
            color = STYLES[key][1] if key in STYLES else SUBTLE
            h = 4 - j
            ax.plot([low, high], [h, h], lw=1.3, color=color, marker="|", ms=4, mew=.7)
            ax.plot([x], [h], marker="o", color=color, ms=5.2)
        ax.set_xlabel("误差减少量（吨干物质/公顷）", labelpad=5)


def draw(source, folder):
    curves, gains = evidence(source)
    folder.mkdir(exist_ok=False, parents=True)
    data(folder, "trajectories", curves)
    data(folder, "contrasts", gains)
    configure()
    fig = plt.figure(figsize=(183/25.4, 131/25.4))
    grid = fig.add_gridspec(2, 6, left=.165, bottom=.136, top=.761, right=.951, hspace=.73, wspace=.85,
                            height_ratios=[1.12, 1])
    heading(fig, "重算取水改善了三个大偏差站，其余站的平均误差却上升",
              "M96 第 9 轮  ·  预选 3 个训练站的年末地上生物量，浅蓝底为 1996–2010 年。各图纵轴范围不同。")
    trajectories(fig, grid, curves)
    fig.text(.044, .429, "其余 63 个训练站   /   后 15 年年末平均绝对误差的变化", fontsize=8.5, weight="bold")
    effects(fig, grid, gains)
    fig.text(.044, .028, "点为自主误差减替换后误差，正值表示改善。线段为逐一去站后的均值范围。括号内为严格配对站数。", color=SUBTLE)
    export(fig, folder, "mechanism", dict(receipt=RECEIPT, script=digest(Path(__file__))), "abcde")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.budget, args.output)
