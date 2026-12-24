"""Reproduce the D5 internal review figures from pinned public tables with Matplotlib.

Run from the research checkout. Add the nature-figure scripts on PYTHONPATH
for the render-time alignment audit. No dynamical site data are opened.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import multisoil_roster as roster  # noqa: E402

INK = "#1C3340"
GRID = "#DDE4E7"
SPLITS = (("train", "训练", "#486778", "o"), ("dev", "开发", "#A36300", "^"), ("test", "检验", "#963A72", "s"))


def defaults():
    mpl.rcParams.update(
        {
            "font.family": ["Arial", "Microsoft YaHei", "sans-serif"],
            "font.sans-serif": ["Arial", "Microsoft YaHei", "Noto Sans SC", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.55,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "text.color": INK,
            "legend.frameon": False,
        }
    )


def panel(ax, letter, title):
    for text, x in ((letter, -19), (title, 0)):
        ax.annotate(
            text,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(x, 8),
            textcoords="offset points",
            va="baseline",
            fontsize=8,
            weight="bold",
            annotation_clip=False,
        )


def coverage_groups():
    rows = roster.load_roster()
    groups = []
    for name, label, color, marker in SPLITS:
        group = [r for r in rows if r["candidate_split"] == name]
        data = roster.describe(group)
        rain = data["climate"]["1961-1995"]
        soil = np.array([data["njsc"][str(t)] for t in (1, 2, 3, 4, 5, 7)])
        climate = np.array(
            [
                data["absolute_lat_over20"],
                rain["rain_under_500"],
                rain["rain_over_3000"],
                data["warning_any"],
                data["default_soil"]["1"],
                data["western_gap"],
            ]
        )
        coords = np.array([(int(r["longitude"]), int(r["latitude"])) for r in group])
        label = f"{label}  {len(group)} 站 / {data['blocks']} 块"
        groups.append((label, color, marker, coords, soil, climate))
    return groups


def coverage():
    groups = coverage_groups()
    fig = plt.figure(figsize=(183 / 25.4, 140 / 25.4))
    grid = fig.add_gridspec(
        2, 2, left=0.098, right=0.961, bottom=0.167, top=0.873, hspace=0.48, wspace=0.42, height_ratios=(1.22, 1)
    )
    a, b, c = [fig.add_subplot(item) for item in (grid[0, :], grid[1, 0], grid[1, 1])]
    panel(a, "a", "669 站空间划分候选")
    panel(b, "b", "USDA 土壤质地")
    panel(c, "c", "气候与输入覆盖")
    a.set(xlim=(-182, 182), ylim=(-42, 42))
    a.axvspan(-180, -120, facecolor="#F5EEDF", zorder=-2)
    a.set_xticks(np.arange(-180, 181, 60), ["180°W", "120°W", "60°W", "0°", "60°E", "120°E", "180°E"])
    a.set_yticks(np.arange(-40, 41, 20), ["40°S", "20°S", "0°", "20°N", "40°N"])
    a.grid(color=GRID, lw=0.42, zorder=0)
    a.set_axisbelow(True)
    a.text(-150, 30, "16 站无检验块", color="#754810", fontsize=6.5, ha="center", va="center")
    for i, (label, color, marker, coords, soil, climate) in enumerate(groups):
        a.scatter(*coords.T, label=label, marker=marker, color=color, s=4.1, linewidths=0)
        for ax, counts in ((b, soil), (c, climate)):
            ax.scatter(
                100 * counts / len(coords),
                np.arange(len(counts)) + (i - 1) * 0.209,
                marker=marker,
                color=color,
                s=10.5,
                linewidths=0,
                zorder=3,
            )
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.526, 0.983),
        markerscale=1.9,
        handletextpad=0.1,
        columnspacing=2.3,
    )
    for ax, labels in (
        (b, ["1", "2", "3", "4", "5", "7"]),
        (c, ["纬度高于 20°", "少雨", "多雨", "低温或雪", "默认土类", "西经缺口"]),
    ):
        ax.set_yticks(range(6), labels)
        ax.set_xticks(range(0, 51, 10))
        ax.set(xlim=(-1.6, 52), ylim=(5.57, -0.57), xlabel="占各组站点的比例 (%)")
        ax.grid(axis="x", color=GRID, lw=0.52)
        ax.tick_params(axis="y", length=0)
    fig.text(
        0.05,
        0.057,
        "经度缺口为 180°W 至 120°W。纬度取绝对值。少雨和多雨指 1961–1995 年平均年降雨量低于 500 或高于 3,000 mm。",
        fontsize=6.5,
    )
    fig.text(
        0.05,
        0.025,
        "低温或雪为 1961–2010 年六小时驱动出现气温不高于 0 °C 或降雪。默认土类为土图缺测时采用的 2 类。",
        fontsize=6.5,
    )
    return fig, {
        "source": roster.ROSTER.name,
        "sha256": roster.ROSTER_HASH,
        "counts": {
            label: dict(soil=soil.tolist(), climate=climate.tolist()) for label, _, _, _, soil, climate in groups
        },
    }


def annual_arrays(table):
    """Use both annual endpoints and validate all 300 signed differences before drawing."""
    from .multisoil_common import SITES

    years = np.arange(1961, 2011)
    rows = roster.read_table(table)
    ordered = sorted(SITES, key=SITES.get)
    roster.require(len(rows) == 300, "annual station-years")
    series = []
    for site in ordered:
        block = [r for r in rows if r["site"] == site]
        roster.require([int(r["year"]) for r in block] == years.tolist(), "full chronological record")
        code = SITES[site]
        roster.require(all(int(r["usda"]) == code for r in block), "soil class")
        native = np.array([[float(r[k + "_native"]) for k in ("AGB", "BGB")] for r in block])
        compact = np.array([[float(r[k + "_compact"]) for k in ("AGB", "BGB")] for r in block])
        delta = np.array([[float(r["delta_" + k]) for k in ("AGB", "BGB")] for r in block])
        roster.require(np.isfinite(native).all() and np.isfinite(compact).all(), "finite stock")
        roster.require(min(native.min(), compact.min()) >= 0, "stock bounds")
        np.testing.assert_array_equal(compact - native, delta)
        series.append((site, code, native, compact, abs(delta).max(1)))
    return years, series


def trajectories(table):
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    years, series = annual_arrays(table)
    colors = ["#1A6081", "#B4501A"]
    fig = plt.figure(figsize=(183 / 25.4, 165 / 25.4))
    grid = fig.add_gridspec(
        3, 3, left=0.103, right=0.963, bottom=0.183, top=0.873, hspace=0.59, wspace=0.34, height_ratios=(1, 1, 0.84)
    )
    labels = ["地上生物量", "地下生物量"]
    keys = [Line2D([], [], lw=1.7, color=color, label=name) for name, color in zip(labels, colors, strict=True)]
    keys += [
        Line2D([], [], lw=0.9, color=INK, label="完整 JAX"),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgewidth=0.65,
            markersize=3.3,
            color=INK,
            label="紧凑物理",
        ),
    ]
    fig.legend(
        handles=keys, loc="upper center", bbox_to_anchor=(0.508, 0.987), ncol=4, columnspacing=1.8, handletextpad=0.5
    )
    fig.text(0.508, 0.928, "1961–2010 年末库存，单位为吨干物质/公顷。各站纵轴分别设置。", ha="center", fontsize=7)
    for i, (site, code, native, compact, _) in enumerate(series):
        ax = fig.add_subplot(grid[i // 3, i % 3])
        panel(ax, "abcdef"[i], f"USDA {code}    {site}")
        for j, color in enumerate(colors):
            ax.plot(years, native[:, j], color=color, lw=0.85, zorder=2)
            ax.scatter(years, compact[:, j], edgecolor=color, facecolor="none", s=5.8, linewidths=0.4, zorder=3)
        ax.set(xlim=(1960.15, 2010.85), ylim=(0, max(native.max(), compact.max()) * 1.1))
        ax.set_xticks([1961, 1980, 2000, 2010])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, steps=[1, 2, 4, 5, 10]))
        ax.grid(axis="y", color=GRID, lw=0.45)
    ax = fig.add_subplot(grid[2, :])
    panel(ax, "g", "各年末地上与地下生物量绝对偏差的较大值")
    limits = [1e-8, 1e-6, 1e-4, 1e-2, 1]
    shades = ["#E7EDEF", "#BCD8DC", "#72B6B8", "#377C8F", "#234965", "#61235C"]
    errors = np.stack([row[4] for row in series])
    bins = np.searchsorted(limits, errors, side="left")
    ax.imshow(
        bins,
        extent=(1960.5, 2010.5, 5.5, -0.5),
        origin="upper",
        aspect="auto",
        cmap=ListedColormap(shades),
        vmin=0,
        vmax=5,
        interpolation="none",
    )
    ax.set_xticks([1961, 1970, 1980, 1990, 2000, 2010])
    ax.set_yticks(range(6), [f"USDA {row[1]}" for row in series])
    ax.tick_params(axis="y", length=0, labelsize=6.5)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    for y in np.arange(0.5, 5.5):
        ax.axhline(y, color="white", lw=0.7)
    labels = ["≤ 1e−8", "1e−8 至 1e−6", "1e−6 至 1e−4", "1e−4 至 0.01", "0.01 至 1", "> 1"]
    legend = [Patch(fc=c, ec="none", label=t) for c, t in zip(shades, labels, strict=True)]
    fig.legend(
        handles=legend,
        bbox_to_anchor=(0.507, 0.127),
        ncol=6,
        loc="upper center",
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.5,
        fontsize=6.5,
    )
    fig.text(
        0.03,
        0.055,
        "同一原参数、气象与时钟。两条物理轨迹均从 1961 年冷启动，逐年传递自身状态。色阶区间含上界，单位同上。",
        fontsize=6.5,
    )
    fig.text(
        0.03, 0.023, "每种土类只取一个训练站。图 g 只显示年末库存差异，逐日碳量与水热状态的验收结果另列。", fontsize=6.5
    )
    return fig, dict(
        source=table.name,
        sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        cuts=limits,
        bin_counts=np.bincount(bins.ravel(), minlength=6).tolist(),
        sites=[row[0] for row in series],
    )


def sensitivity(table):
    """One representable float64 step upward or downward in each water layer, once."""
    rows = roster.read_table(table)
    years = np.arange(1974, 2011)
    sites = {"1": "221.0-087.0", "2": "021.0-111.0"}
    scenarios = ("replay", "plus_ulp", "minus_ulp")
    series = {}
    if len(rows) != 222:
        raise ValueError("two pilot sites x three scenarios x 37 years")
    for code, name in sites.items():
        for mode in scenarios:
            data = [r for r in rows if r["site"] == name and r["usda"] == code and r["scenario"] == mode]
            np.testing.assert_array_equal([int(r["year"]) for r in data], years)
            x = np.array([float(r["delta_AGB"]) for r in data])
            y = np.cumsum([int(r["zero_mismatch"]) for r in data])
            if not np.isfinite(x).all() or (mode == "replay" and (x.any() or y.any())):
                raise ValueError("replay or value check")
            series[code, mode] = x, y
    base = max(np.max(abs(series["2", m][0])) for m in scenarios)
    if base >= 3e-12 or any(series["2", m][1].any() for m in scenarios):
        raise ValueError("USDA 2 caption")
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 85 / 25.4))
    fig.subplots_adjust(left=0.084, right=0.963, wspace=0.29, top=0.716, bottom=0.285)
    style = [("plus_ulp", "#A34020", "o", "较大"), ("minus_ulp", "#14657C", "s", "较小")]
    for j, ax in enumerate(axes):
        panel(ax, "ab"[j], ("年末地上生物量变化（吨干物质/公顷）", "GPP 是否为零的判断不同（累计天数）")[j])
        ax.grid(axis="y", color=GRID, lw=0.45)
        for m in scenarios[1:]:
            ax.plot(
                years,
                series["2", m][j],
                color="#61656B",
                linestyle=(0, (3, 2)),
                lw=0.8,
                label="2 类，两方向均贴近零线" if m == "plus_ulp" else "_nolegend_",
            )
        for mode, color, marker, label in style:
            ax.plot(
                years,
                series["1", mode][j],
                color=color,
                linewidth=1.1,
                marker=marker,
                markersize=2.5,
                markevery=3,
                label="1 类，取相邻" + label + "值",
            )
        ax.set_xticks([1974, 1985, 1995, 2005, 2010])
        ax.set_xlim(1973.3, 2010.8)
    axes[0].set_yticks([-6, -4, -2, 0, 1])
    axes[0].set_ylim(-6.5, 1.35)
    axes[1].set_ylim(-10, 455)
    axes[1].set_yticks([0, 100, 200, 300, 400])
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.999),
        fontsize=6.5,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    fig.text(
        0.5, 0.851, "仅在 1973 年末将 11 层含水量分别改为相邻的双精度数，随后连续运行紧凑物理模型 37 年。", ha="center"
    )
    fig.text(
        0.034,
        0.146,
        "两图均与同站未改动的轨迹比较。右图统计两条轨迹中仅一条 GPP 为零的天数，并按年累加。两站原样重跑均逐值相同。",
        fontsize=6.5,
    )
    fig.text(
        0.034,
        0.085,
        "1 类站为 221.0-087.0，2 类站为 021.0-111.0。2 类两条曲线均与虚线重合，年末库存绝差小于 3e−12，零值日全部一致。",
        fontsize=6.5,
    )
    fig.text(
        0.034,
        0.022,
        "这一试验检验同一计算过程对微小初态变化的敏感性。每类仅一个站，不能据此估计该土类的发生率。",
        fontsize=6.5,
    )
    return fig, dict(
        source=table.name,
        sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        sites=sites,
        usda2_max=base,
        annual_data={k + "_" + m: [a.tolist(), b.tolist()] for (k, m), (a, b) in series.items()},
    )


def save(fig, output, name, evidence):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    output.mkdir(parents=True, exist_ok=False)
    path = output / name
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=f"{path}.alignment.json",
        overlay_svg=f"{path}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.svg")
    fig.savefig(f"{path}.png", dpi=300)
    fig.savefig(f"{path}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    evidence.update(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), matplotlib=mpl.__version__)
    (output / "source.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("figure", choices=["coverage", "trajectories", "sensitivity"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--annual", type=Path, default=roster.HERE / "MULTISOIL_ANNUAL.tsv")
    parser.add_argument("--roundoff", type=Path, default=roster.HERE / "MULTISOIL_ROUNDOFF.tsv")
    args = parser.parse_args()
    defaults()
    if args.figure == "sensitivity":
        fig, evidence = sensitivity(args.roundoff)
    else:
        fig, evidence = coverage() if args.figure == "coverage" else trajectories(args.annual)
    save(fig, args.out, args.figure, evidence)


if __name__ == "__main__":
    main()
