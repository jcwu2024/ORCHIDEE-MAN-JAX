"""Does including establishment in training reduce long-horizon stock errors?

A three-station paired comparison, keeping the entire signed annual history to
show whether the 1986–2010 mean absolute errors hide drift or crossovers. AGB
and BGB must both improve under the protocol. One descriptive Python grid
(183 x 142 mm), one seed and no uncertainty estimates. The common zero is
the same-origin physical reference. Omit only unavailable strict trajectories.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import bridge_cold_audit as audit
from .fit_water import scripts
from .window_figure import finish, require, save_source

STOCKS = ("AGB", "BGB")
MODELS = ("physical", "warm", "cold")
HEADER = ("site", "stock", "year", *MODELS, "error_warm", "error_cold")


def extract(annual, scores):
    selected = [
        r
        for r in annual
        if int(r["start"]) == 1961
        and r["group"] in MODELS
        and r["mode"] == ("control" if r["group"] == "physical" else "strict")
    ]
    by = {(r["site"], r["group"], int(r["year"])): r for r in selected}
    require(len(by) == len(selected), "duplicates")
    rows = []
    expected = [
        r
        for r in scores
        if r["mode"] == "strict" and r["group"] in MODELS[1:] and int(r["start"]) == 1961 and r["variable"] in STOCKS
    ]
    require(len(expected) == 12, "three stations, two models, two stocks")
    for site in audit.native.SITES:
        for stock in STOCKS:
            fields = {}
            for g in MODELS:
                records = [by.get((site, g, y)) for y in range(1961, 2011)]
                if all(r is None for r in records) and g != "physical":
                    fields[g] = None
                else:
                    require(all(records), "incomplete year-end series")
                    x = np.asarray([float(r[stock]) for r in records])
                    require(np.isfinite(x).all() and x.min() >= 0, "stock")
                    fields[g] = x
            for g in MODELS[1:]:
                (ref,) = [r for r in expected if (r["site"], r["group"], r["variable"]) == (site, g, stock)]
                y = fields[g]
                if y is None:
                    require(not ref["mae"], "missing forecast with a score")
                    fields["error_" + g] = None
                else:
                    diff = fields["error_" + g] = y - fields["physical"]
                    np.testing.assert_allclose(
                        [abs(diff[25:]).mean(), diff[25:].mean(), diff[-1]],
                        [float(ref[k]) for k in ("mae", "bias", "error2010")],
                        atol=1e-12,
                        rtol=0,
                    )
            for i in range(50):
                rows.append((site, stock, 1961 + i, *(None if fields[k] is None else fields[k][i] for k in HEADER[3:])))
    require(len(rows) == 300, "full panel")
    return rows


def load(folder):
    r, receipt = audit.sealed(folder)
    require(r["source"] == scripts(r["source"]), "frozen method")
    tables = []
    for k in ("annual", "scores"):
        file = folder / (k + ".tsv")
        audit.checked(file, r["tables"][k]["sha256"])
        with file.open(encoding="utf8", newline="") as f:
            tables.append(list(csv.DictReader(f, delimiter="\t")))
    return extract(*tables), receipt


def draw(rows):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    from .scaling_figures import BLUE, MUTED, ORANGE, canvas, panel

    fig = canvas(142)
    fig.text(0.042, 0.94, "从建群开始训练，能否减小几十年后的生物量偏差？", fontsize=11.1, weight="bold")
    fig.text(
        0.042,
        0.893,
        "两组模型都从 1961 年独立推演到 2010 年。曲线为混合模型减去同起点的物理模型，正值表示高估。",
        fontsize=7.35,
    )
    shade = "#ECF1F5"
    styles = [dict(color=ORANGE, lw=1.12, ls=(0, (4, 1.9))), dict(color=BLUE, lw=1.35)]
    fig.legend(
        handles=[
            Line2D([], [], label=txt, **spec)
            for spec, txt in zip(styles, ("1963–1985 年训练", "1961–1985 年训练"), strict=True)
        ]
        + [Patch(facecolor=shade, label="1986–2010 年评分期")],
        loc="center left",
        bbox_to_anchor=(0.033, 0.843),
        ncol=3,
        fontsize=7.4,
        columnspacing=2.2,
    )
    grid = fig.add_gridspec(2, 3, left=0.108, right=0.977, bottom=0.173, top=0.737, wspace=0.25, hspace=0.55)
    years = np.arange(1961, 2011)
    for i, stock in enumerate(STOCKS):
        values = [float(x) for row in rows if row[1] == stock for x in row[-2:] if x is not None]
        low, high = min([0.0, *values]), max([0.0, *values])
        padding = max(0.09 * (high - low), 0.1)
        for j, site in enumerate(audit.native.SITES):
            ax = fig.add_subplot(grid[i, j])
            here = [row for row in rows if row[:2] == (site, stock)]
            np.testing.assert_array_equal([row[2] for row in here], years)
            ax.axvspan(1985.5, 2010.5, color=shade, lw=0, zorder=-2)
            ax.axhline(0, color="#778791", lw=0.76)
            header = []
            for k, style in enumerate(styles):
                if here[0][k - 2] is None:
                    header.append("未通过")
                    continue
                v = np.array([row[k - 2] for row in here])
                header.append(f"{abs(v[25:]).mean():.2f}")
                ax.plot(years, v, **style)
            panel(ax, chr(97 + i * 3 + j), site[:3] + "  站    " + " → ".join(header))
            ax.set_xlim(1960.5, 2010.5)
            ax.set_ylim(low - padding, high + padding)
            ax.set_xticks([1961, 1985, 2010])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            if j == 0:
                ax.set_ylabel(("地上" if i == 0 else "地下") + "生物量偏差（吨/公顷）", fontsize=7.35)
    fig.text(
        0.042,
        0.073,
        "各图标题给出评分期 25 个年末的平均绝对误差，依次为从 1963 年和从 1961 年开始训练的结果。",
        fontsize=7.05,
        color=MUTED,
    )
    fig.text(
        0.042,
        0.032,
        "三个训练站，单一种子，原参数，严格入口。单位为吨干物质/公顷。1986 年曾用于此前的模型研发。",
        fontsize=7.05,
        color=MUTED,
    )
    return fig


def main(args):
    rows, receipt = load(args.input)
    save_source(args.output, [HEADER, *rows], receipt)
    finish(draw(rows), args.output, "origin25", args.audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    main(parser.parse_args())
