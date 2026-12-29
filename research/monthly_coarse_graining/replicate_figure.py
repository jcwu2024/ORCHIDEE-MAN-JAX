"""D13 fixed-cohort learning curves. All figure values come from signed station summaries."""

import argparse
import math
from pathlib import Path

from . import replicate_tables as tb
from .delivery_capture import verify
from .succession_figure import GATES, QUIET, REFS, STYLES, heading, save, style

STAGES = ("F1", "F2", "F3", "F4", "F5")
LABELS = (
    "训练损失",
    "成功推演至 2010 年的开发站数",
    "地上生物量存量误差",
    "地下生物量存量误差",
    "地上生物量后 15 年净增误差",
    "地下生物量后 15 年净增误差",
)


def points(doc, tables, gate, ref):
    panel = doc["panels"][f"{ref}/{gate}/own/long43"]
    n = len(panel["common"])
    fit = {r["model"]: r for r in tables["training"]}
    metrics = {
        r["model"]: r
        for r in tables["metrics"]
        if (r["mode"], r["reference"], r["scope"], r["both"]) == (gate, ref, "long43", "0")
    }
    verify(set(metrics) == set(panel["models"]) and n > 1 and len(metrics) == 10, "missing paired endpoint")
    values = {}
    for arm in tb.ARMS:
        names = ["s43-" + arm + "-" + s for s in STAGES]
        verify(
            all(int(metrics[s]["n"]) == n and int(fit[s]["seen"]) == 363 and int(fit[s]["years"]) == 50 for s in names),
            "unequal comparisons",
        )
        values[arm] = dict(
            loss=[float(fit[s]["loss"]) for s in names],
            effective=[int(fit[s]["stations"]) for s in names],
            success=[int(metrics[s]["success"]) for s in names],
            **{k: [float(metrics[s][k]) for s in names] for k in tb.FOCUS},
        )
        verify(all(math.isfinite(x) and x >= 0 for series in values[arm].values() for x in series), "y axis")
    return dict(n=n, values=values)


def plot(out, gate, ref, curve):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(3, 2, figsize=(183 / 25.4, 166 / 25.4))
    fig.subplots_adjust(left=0.10, right=0.955, bottom=0.17, top=0.798, wspace=0.26, hspace=0.68)
    heading(
        fig,
        gate,
        "50 年联合训练中的生物量误差",
        f"{REFS[ref]} 参照    |    两种网络、五轮均可比的 {curve['n']} 站    |    种子 43",
        trend=True,
    )
    for i, (ax, key, label) in enumerate(zip(axes.flat, ("loss", "success", *tb.FOCUS), LABELS, strict=True)):
        ax.text(-0.14, 1.15, chr(97 + i), transform=ax.transAxes, va="center", weight="bold", fontsize=9.5)
        ax.text(0, 1.15, label, transform=ax.transAxes, va="center", weight="bold", fontsize=8.3)
        ax.set_xticks(list(range(1, 6)), STAGES)
        ax.set_xlim(0.79, 5.21)
        ax.grid(axis="y", lw=0.45, color="#DDE5EA")
        for arm, (color, marker, _) in STYLES.items():
            yy = curve["values"][arm][key]
            ax.plot(
                range(1, 6),
                yy,
                linestyle="-" if arm == "m96" else "--",
                lw=1.3,
                color=color,
                marker=marker,
                markersize=5.1 if arm == "m96" else 3.75,
                markeredgewidth=0.48,
                markeredgecolor="white",
            )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, integer=key == "success"))
        ax.margins(y=0.20)
        if key == "success":
            values = [v for r in curve["values"].values() for v in r[key]]
            ax.set_ylim(min(60, min(values) - 0.7), max(67, max(values) + 0.7))
    counts = [" / ".join(map(str, curve["values"][a]["effective"])) for a in tb.ARMS]
    foot = [
        "F1–F5 为连续五轮训练的固定末步。每轮打乱 363 个站的顺序，各站有一次更新机会。开发成功数按全部 68 站统计。",
        f"a 按实际更新站计，M96 各轮 {counts[0]} 站，日内注意力 {counts[1]} 站。",
        "c–f 为平均绝对误差（吨干物质/公顷）。存量取 1961–2010 年各年末，后期净增取 2010 减 1995 年末。",
    ]
    for k, line in enumerate(foot):
        fig.text(0.029, 0.101 - 0.037 * k, line, color=QUIET, fontsize=7.1)
    save(fig, out / f"{gate}-{ref}")


def render(summary, out):
    doc, rows = tb.read_summary(summary, "training", "metrics")
    charts = {gate: {ref: points(doc, rows, gate, ref) for ref in REFS} for gate in GATES}
    style()
    out.mkdir(parents=True)
    for gate, group in charts.items():
        for ref, curve in group.items():
            plot(out, gate, ref, curve)
    source = dict(
        summary=tb.pool.digest(summary / "summary.json"),
        metrics=doc["tables"]["metrics"],
        training=doc["tables"]["training"],
        stages=STAGES,
        charts=charts,
    )
    tb.rx.write_once(out / "source.json", source)
    print({g: {r: c["n"] for r, c in group.items()} for g, group in charts.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    render(a.summary, a.out)
