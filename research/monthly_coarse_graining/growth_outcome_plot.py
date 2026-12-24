"""Compare frozen D4 endpoints using the independently checked annual trajectories.

Quantitative grids (183 mm, editable type, 7 pt or larger). The first
figure contrasts aggregate training and spatial transfer and checks whether
net accumulation also improves. The second reveals which sites drive the
result. Only the strict endpoints common to five runs can enter the first.
For the individual-site figure show all six valid references, even if an
endpoint was rejected. The four short-training records are reported apart.
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from . import growth_figure as art
from . import growth_readback as read

STYLES = {
    "m48": ("M48 对照", "#8594a3", ":", 1.0),
    "m96": ("M96 · 9 轮", "#c77c4b", (0, (4, 2)), 1.05),
    "m96-18": ("M96 · 18 轮", "#a74315", "-", 1.45),
    "lstm": ("LSTM · 9 轮", "#5483af", (0, (2, 2)), 1.05),
    "lstm-18": ("LSTM · 18 轮", "#155b97", "-", 1.45),
}
METRICS = (("long", "长记录训练站"), ("dev", "跨站开发站"))
NAMES = (("AGB", "地上"), ("BGB", "地下"))
YEARS = tuple(range(1961, 2011))


def sources(args):
    audit = read.locked(args.yearly / "audit.json", args.audit)
    report = read.receipt(args.review, audit["report"])
    read.require(report["phase"] == "complete" and set(report["endpoints"]) == set(STYLES), "endpoints")

    def rows(k):
        return read.locked(args.review / (k + ".tsv"), report["files"][k]["sha256"])

    annual = read.locked(args.yearly / "year_ends.tsv", audit["data"])
    read.require(len(annual) == audit["rows"], "daily readback")
    dev = {s: r["status"] for s, r in report["development"].items()}
    read.require(len(dev) == 8 and sum(v == "ok" for v in dev.values()) == 6, "dev denominator")
    index = (audit["report"], args.audit)
    return index, dev, annual, rows("annual"), rows("comparisons"), rows("coverage")


def line(ax, key, y):
    name, color, style, width = STYLES[key]
    read.require(len(y) == len(YEARS) and np.isfinite(y).all(), "incomplete time series")
    ax.plot(YEARS, y, color=color, label=name, ls=style, lw=width, zorder=3 if key.endswith("-18") else 2)


def scale(ax, top):
    ax.set_ylim(0, top * 1.07)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 4, 5, 10], min_n_ticks=3, integer=top >= 4))


def aggregate(annual, comparisons):
    rows = [r for r in annual if r["group"] in dict(METRICS) and r["mode"] == "strict" and r["panel"] == "common"]
    paired = [r for r in comparisons if r["group"] in dict(METRICS) and r["mode"] == "strict"
              and r["panel"] == "common" and r["period"] == "late" and r["metric"] == "net_growth_abs"
              and r["after"] == r["before"]+"-18"]
    read.require(len(rows) == 500 and len(paired) == 4, "missing comparisons")
    counts, result = {}, {}
    for group, _ in METRICS:
        n, = {int(r["n"]) for r in rows if r["group"] == group}
        read.require(2 <= n <= (74 if group == "long" else 6), "common cohort")
        counts[group] = n
        for model in STYLES:
            part = [r for r in rows if (r["group"], r["model"]) == (group, model)]
            read.require(tuple(int(r["year"]) for r in part) == YEARS, "year alignment")
            for k, _ in NAMES:
                result[group, model, k] = np.array([float(r["mae_"+k]) for r in part])
    for row in paired:
        read.require(int(row["n"]) == counts[row["group"]], "net growth membership")
    return rows, paired, counts, result


def net_axis(ax, rows, pool):
    pairs = {(r["group"], r["before"]): r for r in rows}
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, lw=.7, color=art.SUBTLE)
    ticks = []
    for i, (g, s) in enumerate((("long", "训练"), ("dev", "开发"))):
        for j, (m, label) in enumerate((("m96", "M96"), ("lstm", "LSTM"))):
            r = pairs[g, m]
            ticks.append(s + " · " + label)
            x, lo, hi = [float(r[t + "_" + pool]) for t in ("gain", "min_loo", "max_loo")]
            read.require(lo-1e-10 <= x <= hi+1e-10, "invalid interval")
            pos = 3 - 2*i - j
            c = STYLES[m+"-18"][1]
            ax.plot((lo, hi), [pos]*2, lw=1.2, marker="|", ms=5, color=c)
            ax.plot(x, pos, marker="o" if j == 0 else "s", ms=4.7, color=c)
    ax.set_ylim(-.5, 3.5)
    ax.set_yticks([3, 2, 1, 0], ticks)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10]))
    ax.margins(x=.13)


def comparison(folder, title, dev, yearly, annual, comparisons, coverage):
    rows, paired, counts, stats = aggregate(annual, comparisons)
    art.data(folder, "annual", rows)
    art.data(folder, "growth", paired)
    fig = art.plt.figure(figsize=(183/25.4, 166/25.4))
    grid = fig.add_gridspec(3, 2, left=.144, right=.968, bottom=.112, top=.775,
                            height_ratios=(1.1, 1.1, .83), hspace=.62, wspace=.36)
    art.heading(fig, title, "五组模型共同严格通过的站点  ·  阴影为 1996–2010 年  ·  单位均为吨干物质/公顷")
    for i, (group, label) in enumerate(METRICS):
        denom = 74 if group == "long" else len(dev)
        for j, (pool, desc) in enumerate(NAMES):
            ax = fig.add_subplot(grid[i, j])
            art.letter(ax, "abcd"[2*i+j], f"{label}  {counts[group]}/{denom}    {desc} {pool}")
            art.years(ax, (1961, 1970, 1980, 1990, 2000, 2010))
            for model in STYLES:
                line(ax, model, stats[group, model, pool])
            scale(ax, max(max(v) for k, v in stats.items() if k[-1] == pool))
            if j == 0:
                ax.set_ylabel("年末平均绝对误差", labelpad=5)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="center", ncol=5,
               bbox_to_anchor=(.51, .857), columnspacing=1.4, handlelength=2.5)
    for j, (pool, desc) in enumerate(NAMES):
        ax = fig.add_subplot(grid[2, j])
        art.letter(ax, "ef"[j], f"后 15 年{desc}净增长误差减少量")
        net_axis(ax, paired, pool)
    fig.text(.044, .045, "下排为第 9 轮减第 18 轮的累计净增长绝差，正值表示改善。线段为逐一去站后的均值范围。", color=art.SUBTLE)
    fail = [s[:3] for s, v in dev.items() if v != "ok"]
    fig.text(.044, .017, f"开发组保留 8 站分母。{'、'.join(fail)} 站的物理参照未通过，无法配对。", color=art.SUBTLE)
    return fig, "abcdef"


def development(folder, title, dev, yearly, annual, comparisons, coverage):
    valid = [s for s, v in dev.items() if v == "ok"]
    sample = [r for r in yearly if r["group"] == "dev" and r["mode"] == "strict"]
    art.data(folder, "sites", sample)
    status = [r for r in coverage if r["mode"] == "strict" and r["group"] == "dev"]
    art.data(folder, "status", status)
    passed = {(r["model"], r["site"]): r["status"] == "ok" for r in status}
    read.require(len(passed) == 40, "registered forecasts")
    fig = art.plt.figure(figsize=(183/25.4, 182/25.4))
    grid = fig.add_gridspec(4, 3, left=.111, right=.96, top=.797, bottom=.101, hspace=.69, wspace=.35)
    art.heading(fig, title, "从 1961 年独立起跑，不做中途校正。浅蓝底为后 15 年，各图纵轴独立。单位为吨干物质/公顷。")
    handles, missing = {}, set()
    for i, s in enumerate(valid):
        for j, (pool, desc) in enumerate(NAMES):
            row, col = i//3*2 + j, i%3
            ax = fig.add_subplot(grid[row, col])
            art.letter(ax, "abcdefghijkl"[row*3+col], f"{s}   {desc} {pool}")
            art.years(ax)
            target = None
            peak = 0
            for model in STYLES:
                if model == "m48":
                    continue  # Kept in sites.tsv and the primary figure.
                records = [r for r in sample if r["site"] == s and r["model"] == model]
                if not passed[model, s]:
                    read.require(not records, "failed trajectory")
                    missing.add(s[:3]+" "+STYLES[model][0])
                    continue
                read.require(tuple(int(r["year"]) for r in records) == YEARS, "site trajectory")
                source = [float(r["ref_"+pool]) for r in records]
                if target is None:
                    target = source
                    handles["物理参照"], = ax.plot(YEARS, source, color=art.INK, lw=1.5, zorder=4)
                np.testing.assert_array_equal(source, target)
                y = [float(r[pool]) for r in records]
                peak = max(peak, max(source), max(y))
                line(ax, model, y)
                handles[STYLES[model][0]] = ax.lines[-1]
            read.require(target is not None, "no accepted reference available in annual readback")
            scale(ax, peak)
    fig.legend(list(handles.values()), list(handles), loc="center", ncol=len(handles),
               bbox_to_anchor=(.509, .857), columnspacing=1.4, handlelength=2.4)
    note = "未通过严格推演的曲线未绘制，见随图的逐站状态表。" if missing else "四组模型均通过六站的严格推演。"
    fig.text(.044, .048, "8 个开发站未参加训练。163 和 229 的物理参照未通过。" + note, color=art.SUBTLE)
    fig.text(.044, .022, "每组站点先列地上、再列地下年末库存。曲线接近时可在随图数据表查阅原值。", color=art.SUBTLE)
    return fig, "abcdefghijkl"


def main(args):
    index, *evidence = sources(args)
    art.configure()
    args.output.mkdir(parents=True, exist_ok=False)
    draw = {"comparison": comparison, "development": development}[args.figure]
    fig, letters = draw(args.output, args.title, *evidence)
    info = dict(review=index[0], audit=index[1], code=read.digest(Path(__file__)),
                helper=read.digest(Path(art.__file__)), title=args.title)
    art.export(fig, args.output, args.figure, info, letters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("review", "yearly", "output"):
        parser.add_argument("--" + argument, required=True, type=Path)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--figure", choices=("comparison", "development"), required=True)
    parser.add_argument("--title", required=True)
    main(parser.parse_args())
