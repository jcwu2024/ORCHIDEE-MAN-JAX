"""Render matched changes and an uninterrupted biomass history from sealed CPU predictions."""

import argparse
import csv
import json
from collections import defaultdict
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from .window_figure import finish, require, save_source

FAMILIES = {"m48": "原门控", "m96": "加宽门控", "attention": "日内注意力", "timescale": "快慢记忆"}
SEEDS = (17, 43, 71)
BATCH = ("short", "more", "extended")
BACKENDS = {"strict": "严格入口", "signed": "有符号入口"}
PANELS = {
    "T": "后 24 年综合误差变化（%）",
    "D": "开发站调参响应误差变化（%）",
    "AGB": "末年地上生物量绝对误差变化（t/ha）",
    "BGB": "末年地下生物量绝对误差变化（t/ha）",
}
YEARS = tuple(range(1963, 2011))
EFFECT_FIELDS = (
    "family",
    "seed",
    "mode",
    "metric",
    "reference",
    "candidate",
    "effect",
    "common_sites",
    "expected",
    "evidence",
)
TRACK_FIELDS = ("family", "seed", "mode", "channel", "year", "complete", "bias", "mae")


def read(folder, backend, kind):
    require(backend in BACKENDS, "unknown entry")
    seal = json.loads((folder / "complete.json").read_bytes())
    raw = (folder / "run.json").read_bytes()
    require(sha256(raw).hexdigest() == seal["run"], "changed batch summary")
    meta = json.loads(raw)
    table = "pairs" if kind == "changes" else "annual"
    path = folder / (table + ".tsv")
    require(sha256(path.read_bytes()).hexdigest() == seal[table], "changed table")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    require(len(rows) == meta["counts"][table] and meta["counts"]["work"] == 60, "unfinished batch")
    selected = [v for v in rows if v["task"] == "expanded" and v["backend"] == backend]
    if kind == "changes":
        return EFFECT_FIELDS, effects(selected), seal["run"]
    require(kind == "biomass", "unknown figure")
    return TRACK_FIELDS, tracks(selected, meta["main"]), seal["run"]


def effects(rows):
    cells = {}
    for r in rows:
        if r["aggregation"] != "seed" or r["metric"] not in PANELS:
            continue
        seed, mode, metric = int(r["seed"]), r["candidate_mode"], r["metric"]
        key = r["family"], seed, mode, metric
        n, expected = int(r["n"]), int(r["expected"])
        evidence = "prior" if mode == "extended" and seed == 17 else "new"
        require(
            key not in cells
            and r["reference_mode"] == "short"
            and r["evidence"] == evidence
            and 0 <= n <= expected
            and expected == (7 if metric == "D" else 8),
            "unmatched effect",
        )
        a, b, value = None, None, None
        if n:
            a, b = float(r["before_mean"]), float(r["after_mean"])
            require(isfinite(a) and isfinite(b) and min(a, b) >= 0, "invalid errors")
            if metric in ("T", "D"):
                require(a > 0, "undefined relative change")
                value = float(r["relative_pct"])
                check = 100 * (b - a) / a
            else:
                value = float(r["delta_mean"])
                check = b - a
            require(isclose(check, value, abs_tol=1e-10, rel_tol=1e-12), "different paired change")
        cells[key] = (*key, a, b, value, n, expected, evidence)
    order = [(f, s, m, k) for f in FAMILIES for s in SEEDS for m in BATCH[1:] for k in PANELS]
    require(set(cells) == set(order), "incomplete comparison matrix")
    return [cells[k] for k in order]


def tracks(rows, main):
    """Select a common complete panel before computing any annual averages."""
    require(len(set(main)) == len(main) == 8, "long roster")
    expected = {(site, y) for site in main for y in YEARS}
    values = defaultdict(dict)
    references = {}
    for row in rows:
        if row["role"] != "main" or int(row["seed"]) == 17:
            continue
        key = (row["family"], int(row["seed"]), row["mode"])
        at = row["site"], int(row["year"])
        require(at in expected and at not in values[key], "unexpected site or year")
        delta = {}
        for k in ("AGB", "BGB"):
            x, y = float(row[k + "_physical"]), float(row[k + "_predicted"])
            require(
                isfinite(y) and isfinite(x) and references.setdefault((at, k), x) == x, "different biomass controls"
            )
            delta[k] = y - x
        values[key][at] = delta
    data = []
    runs = [(f, s) for f in FAMILIES for s in SEEDS[1:]]
    require(values.keys() <= {(f, s, m) for f, s in runs for m in BATCH}, "unplanned training")
    for f, s in runs:
        complete = all(values[f, s, m].keys() == expected for m in BATCH)
        for mode in BATCH:
            for k in ("AGB", "BGB"):
                for year in YEARS:
                    errors = [values[f, s, mode][site, year][k] for site in main] if complete else []
                    data.append(
                        (
                            f,
                            s,
                            mode,
                            k,
                            year,
                            complete,
                            fmean(errors) if complete else None,
                            fmean(map(abs, errors)) if complete else None,
                        )
                    )
    require(any(r[5] for r in data), "no common complete trajectories")
    return data


def base(backend, title, subtitle, labels, height, bottom, *, changes=False):
    from .scaling_figures import MUTED, canvas

    fig = canvas(height)
    fig.text(0.036, 0.945, title, fontsize=11.4, weight="bold")
    fig.text(0.036, 0.899, subtitle + "　" + BACKENDS[backend], fontsize=7.9, color=MUTED)
    fig.legend(handles=labels, loc="center", bbox_to_anchor=(0.507, 0.846), ncols=len(labels), fontsize=7.6)
    grid = fig.add_gridspec(
        2,
        2,
        left=0.154 if changes else 0.093,
        right=0.971,
        top=0.767,
        bottom=bottom,
        hspace=0.453,
        wspace=0.535 if changes else 0.27,
    )
    return fig, [fig.add_subplot(cell) for cell in grid]


def draw_changes(data, backend, output, audit):
    from matplotlib.lines import Line2D

    from .scaling_figures import MUTED, ORANGE, TEAL, panel

    # Keep the same axes for the strict and signed versions of this sealed batch.
    limits = {
        "T": ((-78, 28), range(-75, 26, 25)),
        "D": ((-30, 32), range(-30, 31, 15)),
        "AGB": ((-45, 12), range(-40, 11, 10)),
        "BGB": ((-15, 4.6), range(-12, 5, 4)),
    }
    style = {"more": ("o", ORANGE), "extended": ("D", TEAL)}
    labels = [
        Line2D([], [], color=color, marker=m, ls="none", ms=4.6, label=name)
        for (m, color), name in zip(style.values(), ("6 年数据再训 5 轮", "8 站改用 24 年，仍训 10 轮"), strict=True)
    ]
    if any(r[7] < r[8] for r in data):
        labels.append(
            Line2D([], [], marker="o", mfc="white", mec=MUTED, ls="none", ms=4.6, label="空心表示部分站未完成")
        )
    fig, axes = base(
        backend,
        "多训练五轮和延长记录，哪种能减少误差？",
        "58 站训练。每个点都与同一结构、同一种子的 6 年数据 10 轮结果比较。零线左侧表示改善。",
        labels,
        185,
        0.15,
        changes=True,
    )
    for i, (metric, title) in enumerate(PANELS.items()):
        ax = axes[i]
        panel(ax, "abcd"[i], title)
        ax.grid(False)
        ax.grid(axis="x", color="#DDE4E8", linewidth=0.42)
        ax.axvline(0, color=MUTED, lw=0.86, zorder=1)
        ax.spines["left"].set_visible(False)
        ax.set(ylim=(3.49, -0.49))
        ticks = [j + t * 0.305 for j in range(4) for t in (-1, 0, 1)]
        ax.set_yticks(ticks, [str(s) for _ in FAMILIES for s in SEEDS], fontsize=6.6)
        ax.tick_params(axis="y", length=0, pad=3.5)
        for j, label in enumerate(FAMILIES.values()):
            ax.annotate(
                label,
                (0, j),
                xycoords=("axes fraction", "data"),
                xytext=(-16, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=7.1,
            )
        for boundary in (0.5, 1.5, 2.5):
            ax.axhline(boundary, lw=0.53, color="#D9E2E7", zorder=0)
        extent = [0.0]
        for f, s, mode, k, _, _, delta, n, total, _ in data:
            if k != metric or delta is None:
                continue
            m, c = style[mode]
            y = list(FAMILIES).index(f) + (SEEDS.index(s) - 1) * 0.305 + (-0.07625 if mode == "more" else 0.07625)
            ax.plot(
                delta,
                y,
                marker=m,
                mfc=c if n == total else "white",
                mec=c,
                mew=0.78,
                ms=3.45 if m == "o" else 3.05,
                zorder=3,
            )
            extent.append(delta)
        (lo, hi), positions = limits[metric]
        require(lo < min(extent) and max(extent) < hi, "effect outside shared axis")
        ax.set(xticks=positions, xlim=(lo, hi))
    notes = (
        "每种网络的 17、43、71 是三次训练的随机种子。延长记录的 17 为已有结果，43 和 71 为本轮重复。",
        "a、c、d 在 8 个训练站连续预测 48 年，分别检查后 24 年和 2010 年末。b 用 7 个开发站的联合参数改动。",
        "误差在共同完成的站点上等权计算。站点不足的配对不计为通过。生物量按每公顷干物质吨数计。",
    )
    for j, note in enumerate(notes):
        fig.text(0.035, 0.086 - 0.028 * j, note, fontsize=7.05, color=MUTED)
    finish(fig, output, "training_changes", audit)


def draw_biomass(data, backend, output, audit):
    import numpy as np
    from matplotlib.lines import Line2D

    from .scaling_figures import MUTED, ORANGE, TEAL, panel

    limits = (
        ((0, 40), range(0, 41, 10)),
        ((0, 13.5), range(0, 13, 3)),
        ((-16, 36), range(-10, 31, 10)),
        ((-5.5, 12.5), range(-4, 13, 4)),
    )
    styles = {
        "short": (MUTED, (0, (4, 2)), "6 年数据 10 轮"),
        "more": (ORANGE, (0, (1.5, 1.35)), "6 年数据 15 轮"),
        "extended": (TEAL, "solid", "8 站改用 24 年，仍训 10 轮"),
    }
    n = len({(r[0], r[1]) for r in data if r[5]})
    labels = [Line2D([], [], color=c, ls=ls, lw=1.7, label=name) for c, ls, name in styles.values()]
    fig, axes = base(
        backend,
        "连续预测 48 年，生物量误差怎样累积？",
        f"58 站训练。在 8 个训练站上，保留三种方案都完整的 {n}/8 组新重复。灰底是共同外推期。",
        labels,
        164,
        0.172,
    )
    for i, (k, index) in enumerate((("AGB", 7), ("BGB", 7), ("AGB", 6), ("BGB", 6))):
        ax = axes[i]
        label = "地上生物量" if k == "AGB" else "地下生物量"
        label += "平均绝对误差" if index == 7 else "平均偏差"
        panel(ax, "abcd"[i], label + "（t/ha）")
        ax.axvspan(1986.5, 2010, color="#ECF1F4", lw=0, zorder=-2)
        ax.set(xticks=[1963, 1968, 1976, 1986, 1998, 2010], xlim=(1963, 2010))
        if index == 6:
            ax.axhline(0, color="#8C9BA7", lw=0.75, zorder=0)
        (lo, hi), positions = limits[i]
        ax.set(yticks=positions, ylim=(lo, hi))
        for mode, (color, ls, _) in styles.items():
            yearly = defaultdict(list)
            for r in data:
                if (r[2], r[3], r[5]) == (mode, k, True):
                    yearly[r[4]].append(r[index])
            require(set(yearly) == set(YEARS) and all(len(v) == n for v in yearly.values()), "incomplete curve")
            matrix = np.asarray([yearly[y] for y in YEARS], dtype=float)
            lower, upper = np.percentile(matrix, (25, 75), axis=1, method="linear")
            mean = matrix.mean(axis=1)
            require(
                min(lower.min(), mean.min()) >= lo and max(upper.max(), mean.max()) < hi, "curve outside shared axis"
            )
            ax.fill_between(YEARS, lower, upper, facecolor=color, alpha=0.135, lw=0, zorder=1)
            ax.plot(YEARS, mean, lw=1.4, color=color, ls=ls, zorder=3)
    notes = (
        "每年末先对同站的混合模型与原物理模型求差，再对站点和配对训练取均值。偏差为正表示高估。",
        "长记录仅覆盖 1963–1986 年。1987–2010 年只用于评分。全部方案从 1962 年末开始，期间不重置状态。",
        "新重复为四种网络与种子 43、71 的组合。线为均值，色带为各组合站均误差的第 25 至 75 百分位。",
    )
    for j, note in enumerate(notes):
        fig.text(0.037, 0.092 - 0.031 * j, note, fontsize=7.0, color=MUTED)
    finish(fig, output, "biomass_history", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--backend", choices=tuple(BACKENDS), required=True)
    parser.add_argument("--kind", choices=("changes", "biomass"), required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    header, rows, digest = read(args.summary, args.backend, args.kind)
    save_source(args.output, [header, *rows], digest)
    render = draw_changes if args.kind == "changes" else draw_biomass
    render(rows, args.backend, args.output, args.audit)
