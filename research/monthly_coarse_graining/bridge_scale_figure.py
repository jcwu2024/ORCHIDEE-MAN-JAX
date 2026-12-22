"""C1. Does a scale benefit travel beyond stations with newly extended training histories?

Quantitative grid, Python, 183 x 159 mm. Paired changes by cohort (a, b) distinguish
coverage from width. The strict common development trajectories (c, d) locate persistent
errors in time. One random seed. Site deletion ranges describe sensitivity, not confidence
intervals. Reuse only the project's canvas, export, and audit helpers. Keep all yearly
means, counts, site lists and plotted differences in the source CSV.
"""

import argparse
import csv
from pathlib import Path
from statistics import fmean

import numpy as np

from . import bridge_scale_compare as comparison
from .compact_audit import read_json, sha
from .fit_water import scripts
from .window_figure import finish, require, save_source

MODELS = comparison.MODELS
GROUPS = {
    "old8": "首批长记录",
    "b15_12": "第二批长记录",
    "expanded": "本轮新增",
    "short4": "仅训练六年",
    "dev7": "跨站开发",
}
LABELS = ("小网络 · 20 站（基准）", "宽网络 · 20 站", "小网络 · 35 站", "宽网络 · 35 站")
STOCKS = ("AGB", "BGB")
COLUMNS = ("group", "planned", "common_sites", "model", "variable", "year", "mae", "change", "omit_min", "omit_max")


def load(root):
    base = root / comparison.review.scale.BASE / "comparison" / str(comparison.SEED)
    seal = read_json(base / "complete.json")
    meta = read_json(base / "run.json", seal["run"])
    require(meta["seed"] == 43 and meta["source"] == scripts(comparison.SOURCES), "C1 source or seed")
    tables = {}
    for label in ("scores", "pairs", "coverage", "training"):
        path = base / (label + ".tsv")
        receipt = meta["files"][label]
        require(sha(path) == receipt["sha"], "C1 changed table")
        with path.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        require(len(rows) == receipt["count"], "C1 row count")
        tables[label] = rows
    training = comparison.keyed(tables["training"], "model")
    require([int(training[m,]["long_sites"]) for m in MODELS] == [20, 20, 35, 35], "C1 training labels")
    development = {}
    for m in MODELS:
        data, record, digest = comparison.review.load(root, m, 43, "dev48")
        proof = meta["proof"][m]
        require(digest == proof["reviews"]["dev48"] and record["proof"]["fit"] == proof["fit"], "C1 dev48 receipt")
        development[m] = data["annual"]
    return extract(tables, development), seal["run"]


def annual_errors(rows, sites, variable):
    """All 48 years of precisely the same common sites. No forecast from another entry."""
    require(sites and len(set(sites)) == len(sites), "nonempty distinct common sites")
    selected = [r for r in rows if r["site"] in sites and r["backend"] == "strict"]
    by = comparison.keyed(selected, "site", "year")
    years = comparison.review.YEARS
    require(set(by) == {(s, str(y)) for s in sites for y in years}, "48 years per development site")
    result = []
    for year in years:
        values = [by[s, str(year)] for s in sites]
        err = [abs(float(r["model_" + variable]) - float(r["ref_" + variable])) for r in values]
        require(np.isfinite(err).all(), "invalid development trajectories")
        result.append((year, fmean(err)))
    return result


def extract(tables, development):
    coverage = comparison.keyed([r for r in tables["coverage"] if r["backend"] == "strict"], "group", "model")
    scores = comparison.keyed(
        [r for r in tables["scores"] if r["backend"] == "strict" and r["scope"] == "common"],
        "group",
        "model",
        "variable",
    )
    pairs = comparison.keyed(
        [
            r
            for r in tables["pairs"]
            if r["backend"] == "strict" and r["metric"] == "mae" and r["baseline"] == MODELS[0]
        ],
        "group",
        "candidate",
        "variable",
    )
    result = []
    for g in GROUPS:
        names = comparison.same([coverage[g, m]["common_sites"] for m in MODELS])
        planned = int(comparison.same([coverage[g, m]["planned"] for m in MODELS]))
        sites = names.split()
        require(
            len(sites) >= 2 and all(len(sites) == int(coverage[g, m]["common"]) for m in MODELS),
            "leave-one-out requires multiple matched sites",
        )
        for v in STOCKS:
            ref = float(scores[g, MODELS[0], v]["mae"])
            for m in MODELS:
                score = scores[g, m, v]
                require(int(score["n"]) == len(sites), "C1 common score denominator")
                value = float(score["mae"])
                delta = value - ref
                lo = hi = None
                if m != MODELS[0]:
                    p = pairs[g, m, v]
                    lo, hi = float(p["omit_min"]), float(p["omit_max"])
                    np.testing.assert_allclose(
                        [ref, value, delta], [float(p[k]) for k in ("before", "after", "change")], rtol=1e-10, atol=1e-9
                    )
                    require(lo - 1e-9 <= delta <= hi + 1e-9, "inconsistent range")
                header = (g, planned, names, m, v)
                result.append((*header, None, value, delta, lo, hi))
                if g == "dev7":
                    history = annual_errors(development[m], sites, v)
                    np.testing.assert_allclose(fmean(z for y, z in history if y >= 1987), value, atol=1e-7, rtol=0)
                    result.extend((*header, y, z, None, None, None) for y, z in history)
    return result


def draw(rows):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    from .scaling_figures import BLUE, MUTED, ORANGE, TEAL, canvas, panel

    fig = canvas(159)
    layout = fig.add_gridspec(2, 2, left=0.159, right=0.973, bottom=0.15, top=0.798, wspace=0.48, hspace=0.51)
    colors = ("#606B78", BLUE, TEAL, ORANGE)
    marks = (None, "o", "s", "D")
    styles = ("--", "-.", (0, (4, 1.5)), "-")
    fig.text(0.035, 0.943, "ORCHIDEE-MAN 混合模型的长期生物量误差", weight="bold", fontsize=11.3)
    fig.text(
        0.035,
        0.898,
        "图例中的站数指 58 个训练站里使用 24 年记录的站数，其余站用 6 年。所有模型从同一初态连续推演 48 年。",
        fontsize=7.6,
        color=MUTED,
    )
    handles = [
        Line2D([], [], color=c, ls=style, marker=marker, markersize=3.5, lw=1.1, label=label)
        for c, style, marker, label in zip(colors, styles, marks, LABELS, strict=True)
    ]
    fig.legend(handles=handles, ncol=4, loc="center", bbox_to_anchor=(0.5, 0.858), columnspacing=1.8)
    cohorts = list(GROUPS)
    aggregate = {(r[0], r[3], r[4]): r for r in rows if r[5] is None}
    for col, v in enumerate(STOCKS):
        title = ("地上生物量", "地下生物量")[col]
        ax = fig.add_subplot(layout[0, col])
        panel(ax, "ab"[col], title + "的误差变化")
        ax.grid(False, axis="y")
        ax.grid(True, axis="x", color="#E3E9ED", linewidth=0.45)
        ax.axvline(0, color="#82919E", lw=0.8, zorder=1)
        y = np.arange(len(cohorts))[::-1]
        labels = []
        for group, center in zip(cohorts, y, strict=True):
            first = aggregate[group, MODELS[0], v]
            labels.append(f"{GROUPS[group]}  {len(first[2].split())}/{first[1]}")
            for j, m in enumerate(MODELS[1:], 1):
                row = aggregate[group, m, v]
                at = center + (2 - j) * 0.218
                ax.plot([row[8], row[9]], [at, at], color=colors[j], lw=1.05, zorder=2)
                ax.plot(row[7], at, color=colors[j], marker=marks[j], markersize=3.45, linestyle="none", zorder=3)
        ax.set_yticks(y, labels)
        ax.set_ylim(-0.56, len(cohorts) - 0.44)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.085)
        ax.set_xlabel("相对基准组的误差变化（吨/公顷）", labelpad=4, fontsize=7.35)

        bx = fig.add_subplot(layout[1, col])
        panel(bx, "cd"[col], "跨站开发 · " + title + "逐年误差")
        bx.axvspan(1986.5, 2010, color="#ECF1F5", zorder=0)
        for j, m in enumerate(MODELS):
            series = [(r[5], r[6]) for r in rows if r[5] is not None and r[3] == m and r[4] == v]
            x, y = zip(*series, strict=True)
            bx.plot(x, y, color=colors[j], ls=styles[j], lw=1.12 if j == 3 else 0.94)
        bx.set_xlim(1963, 2010)
        bx.set_ylim(bottom=0)
        bx.set_xticks([1963, 1975, 1987, 1999, 2010])
        bx.yaxis.set_major_locator(MaxNLocator(nbins=4))
        bx.set_ylabel("平均绝对误差（吨/公顷）", labelpad=4, fontsize=7.35)
    notes = (
        "上排比较 1987–2010 年各年末干物质的平均绝对误差。负值为改善。横线表示逐一去掉一站后，误差变化的范围。",
        "各站等权，分数为四组均成功的站数 / 该组站数。下排阴影为后 24 年。6 个跨站开发站未参加训练，曾用于研发。",
        "以 ORCHIDEE-MAN-JAX 为参照。小网络有 34,512 个参数，宽网络有 75,504 个。严格入口，种子 43。",
    )
    for y, note in zip((0.084, 0.053, 0.022), notes, strict=True):
        fig.text(0.035, y, note, color=MUTED, fontsize=7.0)
    return fig


def run(args):
    rows, digest = load(args.root)
    save_source(args.output, [COLUMNS, *rows], digest)
    finish(draw(rows), args.output, "scale", args.audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())
