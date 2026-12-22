"""Does the choice of start still matter decades later? Paired, descriptive comparison.

One frozen model, three preselected training sites. The upper traces show the
signed within-site displacement of each stock. The lower pairs show whether
it actually changes the error against the corresponding physical reference.
Python quantitative grid, 183 by 153 mm. Keep complete source years and
editable vector labels. Reuse the existing project canvas and export checks.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import bridge_cold_audit as a
from .fit_water import scripts
from .window_figure import finish, require, save_source

STOCKS = ("AGB", "BGB")
KEYS = ("physical", "old_physical", "hybrid", "old_hybrid")
HEADER = ("site", "stock", "year", *KEYS, "shift", "err_1961", "err_1963")


def extract(data, summary):
    stations = a.native.SITES
    require(len(data) == 150 and len(summary) == 3, "three complete stations")
    by = {(r["site"], int(r["year"])): r for r in data}
    require(set(by) == {(s, y) for s in stations for y in range(1961, 2011)}, "annual coverage")
    require(tuple(v["site"] for v in summary) == stations, "station order")
    output = []
    for ref in summary:
        site = ref["site"]
        for stock in STOCKS:

            def value(r, k):
                return float(r[k + "_" + stock])

            require(
                all(
                    by[site, y]["old_hybrid_" + stock] == by[site, y]["old_physical_" + stock] == ""
                    for y in (1961, 1962)
                ),
                "no warm-start stocks before 1963",
            )
            pairs = []
            for y in range(1963, 2011):
                row = by[site, y]
                p, q, h, g = (value(row, k) for k in KEYS)
                pairs.append((site, stock, y, p, q, h, g, h - g, h - p, g - q))
            v = np.asarray([r[3:] for r in pairs])
            require(np.isfinite(v).all() and (v[:, :4] >= 0).all(), "nonnegative finite stocks")
            np.testing.assert_allclose(
                [v[-1, -3], *abs(v[:, -2:]).mean(axis=0)],
                [float(ref[stock + k]) for k in ("_change_2010", "_new_mae", "_old_mae")],
                rtol=0,
                atol=1e-12,
            )
            output.extend(pairs)
    return output


def load(folder):
    info, seal = a.sealed(folder)
    require(info["model"] == a.run.MODEL and info["source"] == scripts(info["source"]), "frozen model and method")
    tables = {}
    for key in ("annual", "summary"):
        path = folder / (key + ".tsv")
        a.checked(path, info["tables"][key]["sha256"])
        with path.open(encoding="utf8", newline="") as stream:
            tables[key] = list(csv.DictReader(stream, delimiter="\t"))
    return extract(tables["annual"], tables["summary"]), seal


def draw(rows):
    from matplotlib.lines import Line2D

    from .scaling_figures import BLUE, MUTED, ORANGE, TEAL, canvas, panel

    fig = canvas(153)
    stations = a.native.SITES
    styles = (("-", BLUE, "o"), ((0, (4, 1.6)), ORANGE, "s"), ((0, (6, 1.3, 1.2, 1.3)), TEAL, "^"))
    fig.text(0.04, 0.941, "提前两年起跑，生物量的差距会持续多久？", fontsize=11.3, weight="bold")
    fig.text(
        0.04,
        0.896,
        "同一个混合模型从 1961 年独立起跑，或读取物理模型的 1962 年末状态后从 1963 年起跑。",
        fontsize=7.65,
        color=MUTED,
    )
    handles = [
        Line2D([], [], color=color, ls=ls, marker=mk, lw=1.05, markersize=3.4, label=site)
        for site, (ls, color, mk) in zip(stations, styles, strict=True)
    ]
    fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.852), columnspacing=3.0)
    layout = fig.add_gridspec(
        2, 2, left=0.116, right=0.954, bottom=0.185, top=0.777, wspace=0.315, hspace=0.59, height_ratios=[1.52, 1]
    )
    for col, stock in enumerate(STOCKS):
        unit = ("地上", "地下")[col]
        top = fig.add_subplot(layout[0, col])
        panel(top, "ab"[col], unit + "生物量的年末差值")
        top.axhline(0, color="#82909D", lw=0.85)
        top.set_xlim(1962.8, 2010.5)
        top.set_xticks([1963, 1975, 1987, 1999, 2010])
        top.set_ylabel("两种起点之差（吨/公顷）", fontsize=7.25)
        top.set_yticks(([-4, -2, 0, 2, 4], [-2, -1, 0, 1, 2])[col])
        bound = (4.0, 2.15)[col]
        top.set_ylim(-bound, bound)
        bottom = fig.add_subplot(layout[1, col])
        panel(bottom, "cd"[col], unit + "生物量的误差")
        bottom.grid(False, axis="y")
        bottom.spines["left"].set_visible(False)
        bottom.set_yticks([2, 1, 0], [s[:3] for s in stations])
        bottom.tick_params(axis="y", length=0, pad=4)
        bottom.set_ylim(-0.50, 2.50)
        bottom.set_xlabel("48 个年末的平均绝对误差（吨/公顷）", fontsize=7.3, labelpad=4)
        bottom.set_xticks([0, 1, 2, 3, 4, 5] if col == 0 else [0, 0.5, 1, 1.5, 2, 2.5, 3])
        extent = (5.5, 3.2)[col]
        bottom.set_xlim(0, extent)
        for i, (site, (ls, color, mk)) in enumerate(zip(stations, styles, strict=True)):
            history = [r for r in rows if r[0] == site and r[1] == stock]
            x = np.array([r[2] for r in history])
            y = np.array([r[7] for r in history])
            new, old = abs(np.array([r[-2:] for r in history])).mean(axis=0)
            require(len(x) == 48 and np.max(abs(y)) < bound and max(old, new) < extent, "display limits")
            top.plot(
                x,
                y,
                ls=ls,
                color=color,
                marker=mk,
                markevery=[7, 17, 27, 37, 47],
                markersize=3.0,
                lw=1.06,
                clip_on=False,
            )
            j = 2 - i
            bottom.plot([old, new], [j, j], color=color, lw=1.0, zorder=2)
            for k, (point, solid) in enumerate(((old, False), (new, True))):
                bottom.plot(
                    point,
                    j,
                    marker="o",
                    markersize=4.35,
                    mfc=color if solid else "white",
                    mec=color,
                    mew=0.88,
                    ls="none",
                    zorder=3,
                )
                left = (old <= new) == (k == 0)
                bottom.annotate(
                    f"{point:.2f}",
                    xy=(point, j),
                    xytext=(-5 if left else 5, 0),
                    textcoords="offset points",
                    ha="right" if left else "left",
                    va="center",
                    color=color if solid else MUTED,
                    fontsize=7.1,
                )
    notes = (
        "上排为 1961 年起跑的年末库存减去 1963 年起跑的年末库存。正值表示提前起跑后模拟的生物量更高。",
        "下排空心点为 1963 年起跑，实心点为 1961 年起跑。各自与同起点物理模型比较，均取 1963–2010 年。",
        "单位为吨干物质/公顷。三个站均在训练集中，原参数、同一份权重，逐年连续推演。结果用于检查起点迁移。",
    )
    for y, note in zip((0.096, 0.063, 0.030), notes, strict=True):
        fig.text(0.04, y, note, color=MUTED, fontsize=7.05)
    return fig


def main(args):
    rows, digest = load(args.input)
    save_source(args.output, [HEADER, *rows], digest)
    finish(draw(rows), args.output, "cold1961", args.audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("input", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    main(parser.parse_args())
