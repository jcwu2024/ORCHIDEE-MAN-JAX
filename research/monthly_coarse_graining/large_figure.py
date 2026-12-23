"""Matched biomass sensitivity, failure counts and CPU cost. Requires the released numeric tables."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation

NAMES = {"P1-m48": "首批 M48", "P3-m48": "全批 M48", "P3-m96": "M96", "P3-wide": "加宽门控", "P3-lstm": "双层 LSTM"}
GROUPS = {"initial": "原有站", "added": "新增长站", "short": "短记录站"}
INK = "#203341"
SLATE = "#53687B"
GREEN = "#007666"
AMBER = "#B0591B"
GRID = "#D7E0E4"
BLUE = "#326B9B"


def load(path):
    manifest = json.loads((path / "LARGE_MANIFEST.json").read_bytes())

    def source(name):
        key = "LARGE_" + name + ".tsv"
        raw = (path / key).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["tables"][key]:
            raise ValueError("table was replaced")
        return list(csv.DictReader(io.StringIO(raw.decode("utf8")), delimiter="\t"))

    return source("PAIRS"), source("SITES"), source("SPEED"), manifest["absent"]


def contrasts(data, coverage):
    result = {}
    for r in data:
        if r["mode"] != "strict" or r["period"] != "late" or r["metric"] not in ("mae_AGB", "mae_BGB"):
            continue
        if coverage:
            if r["group"] not in GROUPS or r["before_model"] != "P1-m48":
                continue
            key = r["group"]
        else:
            if r["group"] != "long" or r["before_model"] != "P3-m48":
                continue
            key = r["after_model"]
        stats = result.setdefault(key, {})
        name = r["metric"][-3:]
        if name in stats:
            raise ValueError("duplicate pair")
        n = int(r["paired"])
        mean = float(r["delta"]) if n else None
        lo, hi = (float(r[k]) for k in ("loo_min", "loo_max")) if n > 1 else (mean, mean)
        if n > 1 and not lo - 1.0e-8 <= mean <= hi + 1.0e-8:
            raise ValueError("incorrect paired range")
        stats[name] = dict(n=n, N=int(r["total"]), mean=mean, lo=lo, hi=hi)
    order = GROUPS if coverage else NAMES
    out = {}
    for k, label in order.items():
        if k in result:
            item = result[k]
            if len(item) != 2 or item["AGB"]["n"] != item["BGB"]["n"]:
                raise ValueError("biomass sample mismatch")
            out[label] = item
    if not out:
        raise ValueError("no paired comparison")
    return out


def counts(rows, costs):
    result = {}
    for c in costs:
        k = c["model"]
        d = {}
        for mode in ("strict", "signed"):
            part = [r for r in rows if r["model"] == k and r["mode"] == mode]
            if not part or len({r["site"] for r in part}) != len(part):
                raise ValueError("incomplete failure roster")
            d[mode] = sum(r["status"] != "ok" for r in part)
            if "total" in d and len(part) != d["total"]:
                raise ValueError("different forecast denominators")
            d["total"] = len(part)
        result[k] = d
    if len({r["total"] for r in result.values()}) != 1:
        raise ValueError("unmatched station counts")
    return result


def label(ax, letter, title):
    def offset(x, y):
        return ax.transAxes + ScaledTranslation(x / 72.0, y / 72.0, ax.figure.dpi_scale_trans)

    ax.text(0, 1, letter, transform=offset(-54, 26), weight="bold", fontsize=10, va="baseline", color=INK)
    ax.text(0, 1, title, transform=offset(-41, 26), weight="bold", fontsize=8.7, va="baseline", color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.45)
    ax.tick_params(axis="y", length=0, pad=5, labelcolor=INK)
    ax.tick_params(axis="x", length=2.5, pad=3, color=SLATE, labelcolor=SLATE)
    ax.spines["bottom"].set_color(SLATE)


def legend(ax, names, styles):
    entries = [
        Line2D([], [], marker=marker, color=color, markersize=5, linestyle="none", label=name)
        for name, (marker, color) in zip(names, styles, strict=True)
    ]
    ax.legend(
        handles=entries,
        loc="lower left",
        bbox_to_anchor=(-0.024, 1.015),
        borderaxespad=0,
        ncol=2,
        handlelength=1.2,
        handletextpad=0.25,
        columnspacing=1.6,
        fontsize=7.25,
    )


def interval(ax, mid, lo, hi, y, marker, color):
    if mid is None:
        return
    ax.hlines(y, lo, hi, color=color, lw=1.4, zorder=2)
    if hi - lo > 0:
        ax.vlines([lo, hi], y - 0.045, y + 0.045, color=color, lw=0.8, zorder=2)
    ax.scatter([mid], [y], s=24, marker=marker, color=color, edgecolors="white", linewidths=0.45, zorder=3)


def errors(ax, data, extent, *, right):
    styles = (("o", GREEN), ("D", AMBER))
    legend(ax, ("地上生物量", "地下生物量"), styles)
    ax.axvline(0, color=SLATE, lw=0.85, ls=(0, (3, 2)))
    # Keep a common horizontal scale. Print the mean changes on the less crowded side.
    ranges = [v for pair in data.values() for v in pair.values() if v["n"]]
    edge = max([0] + [v["hi"] for v in ranges]) if right else min([0] + [v["lo"] for v in ranges])
    ticks = []
    for i, (name, pair) in enumerate(data.items()):
        ticks.append(f"{name}   {pair['AGB']['n']}/{pair['AGB']['N']}")
        for j, (key, style) in enumerate(zip(("AGB", "BGB"), styles, strict=True)):
            v = pair[key]
            y = i + (-0.14 if j == 0 else 0.14)
            interval(ax, v["mean"], v["lo"], v["hi"], y, *style)
            if v["n"]:
                ax.annotate(
                    f"{v['mean']:+.2f}".replace("-", "−"),
                    xy=(edge, y),
                    xytext=(6 if right else -6, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left" if right else "right",
                    color=style[1],
                    fontsize=7.0,
                )
    ax.set_yticks(range(len(ticks)), labels=ticks)
    ax.set_ylim(len(ticks) - 0.50, -0.50)
    ax.set_xlim(*extent)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("年末平均绝差的变化（吨干物质/公顷）", labelpad=5)


def failures(ax, coverage):
    styles = (("o", INK), ("s", BLUE))
    legend(ax, ("拒绝负日 GPP", "保留负日 GPP"), styles)
    largest = max(v[k] for v in coverage.values() for k in ("strict", "signed"))
    for j, (key, (marker, color)) in enumerate(zip(("strict", "signed"), styles, strict=True)):
        for i, v in enumerate(coverage.values()):
            y = i + (-0.14 if j == 0 else 0.14)
            ax.hlines(y, 0, v[key], lw=1.1, color=color)
            ax.scatter([v[key]], [y], marker=marker, s=22, color=color, zorder=3)
    ax.set_yticks(range(len(coverage)), labels=[NAMES[k] for k in coverage])
    ax.set_ylim(len(coverage) - 0.5, -0.5)
    hi = max(1, largest)
    ax.set_xlim(-0.05 * hi, hi * 1.08)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.set_xlabel(f"未通过的站点数（共 {next(iter(coverage.values()))['total']} 站）", labelpad=5)


def times(ax, cost):
    styles = (("o", INK), ("s", BLUE))
    legend(ax, ("仅正推", "正推并求导"), styles)
    hi = []
    for j, (kind, key) in enumerate((("forward", "signed_forward_s"), ("reverse", "reverse_s"))):
        for i, row in enumerate(cost):
            if row[key] == "NA" or (kind == "reverse" and row["duality_pass"] != "1"):
                raise ValueError("failed timing requires a separately disclosed figure")
            v, a, b = (float(row[k]) for k in (key, kind + "_min_s", kind + "_max_s"))
            if not 0 < a <= v <= b:
                raise ValueError("timing interval")
            interval(ax, v, a, b, i + (-0.14 if j == 0 else 0.14), *styles[j])
            hi.append(b)
    ax.set_yticks(range(len(cost)), labels=[NAMES[c["model"]] for c in cost])
    ax.set_ylim(len(cost) - 0.5, -0.5)
    ax.set_xlim(0, max(hi) * 1.08)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.set_xlabel("连续 50 年单核耗时（秒）", labelpad=5)


def draw(source, out):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    pairs, rows, cost, absent = load(source)
    a, b = contrasts(pairs, True), contrasts(pairs, False)
    coverage = counts(rows, cost)
    if absent or set(coverage) != set(NAMES):
        raise ValueError("incomplete fit requires a separately disclosed figure")
    out.mkdir(exist_ok=False, parents=True)
    evidence = dict(coverage=a, architecture=b, failures=coverage, timing=cost)
    (out / "measurements.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
            "font.size": 7.3,
            "axes.labelsize": 7.6,
            "axes.labelcolor": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.65,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(183 / 25.4, 141 / 25.4), gridspec_kw=dict(height_ratios=[1.0, 1.1]), facecolor="white"
    )
    fig.subplots_adjust(left=0.133, right=0.976, top=0.87, bottom=0.15, hspace=0.81, wspace=0.43)
    for ax, letter, title in zip(
        axes.flat,
        "abcd",
        ("M48 从 35 站扩至 78 站", "同用 78 站，与 M48 比较", "连续推演 50 年的失败数", "同站推演与参数求导"),
        strict=True,
    ):
        label(ax, letter, title)
    xs = [
        r[k] for d in (a, b) for group in d.values() for r in group.values() for k in ("lo", "hi") if r[k] is not None
    ]
    span = max(max(xs, default=0), 0) - min(min(xs, default=0), 0)
    extent = (min(0, min(xs, default=0)) - 0.09 * max(span, 0.01), max(0, max(xs, default=0)) + 0.09 * max(span, 0.01))
    errors(axes[0, 0], a, extent, right=True)
    errors(axes[0, 1], b, extent, right=False)
    failures(axes[1, 0], coverage)
    times(axes[1, 1], cost)
    fig.text(
        0.028,
        0.036,
        "上排为 1996–2010 年误差变化，负值表示改善。横线为逐站剔除范围，左侧为严格通过的配对站数 / 总站数。",
        fontsize=7.1,
        color=SLATE,
    )
    fig.text(
        0.028,
        0.009,
        "耗时取 021 站保留负日 GPP 时 3 次预热后运行的中位数，横线为最小至最大值。所有训练使用种子 43。",
        fontsize=7.1,
        color=SLATE,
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
    fig.savefig(out / "comparison.pdf")
    fig.savefig(out / "comparison.svg")
    fig.savefig(out / "comparison.png", dpi=320)
    fig.savefig(out / "comparison.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.tables, args.output)
