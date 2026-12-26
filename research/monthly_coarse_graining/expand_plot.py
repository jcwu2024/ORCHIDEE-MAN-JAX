"""Frozen M96 transfer. Map the coverage boundary, annual stocks and matched late-growth bias.

One row per registered station, grouped by previous training. The paired columns
are actual unsmoothed year-end AGB and BGB. Failed comparisons keep their row.
Requires the alignment audit module on PYTHONPATH. No model or raw site access.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from audit_panel_alignment import require_matplotlib_panel_alignment
from matplotlib.lines import Line2D

INK, MUTED, BASE, TRACE = "#172F42", "#455D70", "#183D57", "#CE822D"
STRICT, SIGNED, EDGE = "#007C71", "#814890", "#A7B9C4"
YEARS = np.arange(1961, 2011)
VARS = ("AGB", "BGB")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def table(folder, manifest, name):
    raw = (folder / ("EXPAND_" + name + ".tsv")).read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf8")), delimiter="\t"))
    check(manifest[name] == dict(sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows)), "table digest " + name)
    return rows


def rows(folder):
    data = (folder / "run.json").read_bytes()
    check(json.loads((folder / "complete.json").read_bytes()) == {"report": hashlib.sha256(data).hexdigest()}, "seal")
    doc = json.loads(data)["tables"]
    sites, series, scores, supplements = (table(folder, doc, key) for key in ("SITES", "ANNUAL", "SCORES", "DIRECT"))
    check(len(sites) == len({r["site"] for r in sites}) == 8 and len(series) == 400, "all eight sites")
    for station in sorted(sites, key=lambda s: s["cohort"]):
        site = station["site"]
        a = [row for row in series if row["site"] == site]
        check([int(r["year"]) for r in a] == YEARS.tolist(), "time order")
        direct = station["comparison"] == "supplement"
        data_rows = supplements if direct else scores
        late = {r["mode"]: r for r in data_rows if r["site"] == site and r["span"] == "late"}
        check(set(late) == {"signed", "strict"}, "both modes")
        mode = next((k for k in ("strict", "signed") if late[k]["status"] == "ok"), None)
        check(mode is None or direct != (station["eligible"] == "1"), "overlap or unsupported score")
        values = {}
        for name in ("native", "compact", "strict", "signed"):
            if name == "compact" and station["rejection"] == "warm_branch":
                check(not any(r["AGB_compact"] or r["BGB_compact"] for r in a), "incomplete compact trajectory")
                continue
            source = "direct_" + name if direct and name in late else name
            if name in late and late[name]["status"] != "ok":
                check(not any(any(r.get(v + "_" + source) for v in VARS) for r in a), "rejected values")
                continue
            values[name] = np.array([[float(r[v + "_" + source]) for v in VARS] for r in a])
            check(np.isfinite(values[name]).all() and values[name].min() >= 0, "finite nonnegative stock axes")
        if mode:
            for j, variable in enumerate(VARS):
                gap = values[mode][:, j] - values["native"][:, j]
                np.testing.assert_allclose(
                    [gap[-1], gap[-1] - gap[34]],
                    [float(late[mode][key + "_" + variable]) for key in ("end_bias", "net_change_bias")],
                    atol=1e-10,
                    rtol=0,
                )
        yield station, values, mode


def scaled(peak):
    check(np.isfinite(peak) and peak >= 0, "invalid peak")
    power = 1.0
    while peak >= power * 10:
        power *= 10
    return power * next(x for x in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12) if x * power >= 1.04 * peak)


def diagram(ax, values, mode, j):
    top = scaled(max(np.max(series[:, j]) for series in values.values()))
    ax.set_xlim(1960.4, 2010.8)
    ax.set_ylim(0, top)
    ax.set_yticks((0, top), ("0", f"{top:g}"))
    ax.set_xticks((1961, 1978, 1995, 2010))
    ax.tick_params(length=2.0, pad=2.0, labelsize=6.5, width=0.52, colors=MUTED)
    ax.axvline(1995.5, lw=0.6, color=EDGE, ls=(0, (2, 2)), zorder=0)
    ax.plot(YEARS, values["native"][:, j], color=BASE, lw=1.35)
    if "compact" in values:
        ax.plot(YEARS, values["compact"][:, j], color=TRACE, lw=0.68, ls=(0, (2, 2)))
    if mode is not None:
        ax.plot(
            YEARS,
            values[mode][:, j],
            color=STRICT if mode == "strict" else SIGNED,
            lw=1.2,
            ls="-" if mode == "strict" else (0, (4, 1.6)),
        )


def status(station, mode):
    if station["rejection"] == "warm_branch":
        return "土温越界", MUTED
    if station["comparison"] == "supplement":
        reason = "日量超限" if station["daily_ok"] == "0" else "状态超限"
        return reason + (" · 直比" if mode else " · 未通过"), MUTED
    if mode == "strict":
        return "物理通过", STRICT
    if mode == "signed":
        return "仅补充通过", SIGNED
    if station["eligible"] == "1":
        return "网络未通过", MUTED
    if station["daily_ok"] == "0":
        return "日量超限", MUTED
    if station["state_fail"] == "column.fast.rstruct":
        return "结构阻力超限", MUTED
    return ("状态超限" if station["pair_ok"] == "0" else "碳账未过"), MUTED


def delta(pair):
    return "   /   ".join(f"{x:+.1f}".replace("-", "−") for x in pair)


def render(folder, dest):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": EDGE,
            "axes.linewidth": 0.55,
            "legend.frameon": False,
            "text.color": INK,
        }
    )
    records = list(rows(folder))
    fig, axes = plt.subplots(8, 2, figsize=(183 / 25.4, 232 / 25.4), dpi=360)
    fig.subplots_adjust(left=0.207, right=0.775, bottom=0.112, top=0.843, hspace=0.35, wspace=0.24)
    fig.text(0.026, 0.954, "八站年末生物量与后期增长偏差", weight="bold", fontsize=12)
    fig.text(0.974, 0.954, "ORCHIDEE-MAN   /   1961–2010", fontsize=8, ha="right", color=MUTED)
    keys = [
        Line2D([], [], color=BASE, lw=1.5, label="完整 JAX"),
        Line2D([], [], color=TRACE, lw=1.0, ls=(0, (2, 2)), label="紧凑物理"),
        Line2D([], [], color=STRICT, lw=1.3, label="冻结 M96 · 严格入口"),
    ]
    if any(mode == "signed" for _, _, mode in records):
        keys.append(Line2D([], [], color=SIGNED, lw=1.2, ls="--", label="冻结 M96 · 补充入口"))
    fig.legend(
        handles=keys,
        loc="center left",
        bbox_to_anchor=(0.02, 0.917),
        ncol=len(keys),
        columnspacing=1.65,
        handlelength=2.5,
        handletextpad=0.65,
        fontsize=7.3,
    )
    centers = [ax.get_position().x0 + ax.get_position().width / 2 for ax in axes[0]]
    for x, title in zip(
        (0.026, *centers, 0.887), ("站号与土类", "地上生物量  AGB", "地下生物量  BGB", "偏差   AGB / BGB"), strict=True
    ):
        fig.text(x, 0.87, title, fontsize=7.8, weight="bold", ha="left" if x < 0.1 else "center")
    for i, (station, values, mode) in enumerate(records):
        for j, ax in enumerate(axes[i]):
            diagram(ax, values, mode, j)
            ax.tick_params(labelbottom=i == 7)
        y = axes[i, 0].get_position().y0 + axes[i, 0].get_position().height / 2
        role = "新站" if station["cohort"] == "new" else "旧站"
        fig.text(0.026, y + 0.017, station["site"].replace(".0", ""), weight="bold", fontsize=8)
        fig.text(0.026, y - 0.004, role + "  ·  USDA " + station["usda"], color=MUTED, fontsize=6.5)
        text, color = status(station, mode)
        fig.text(0.026, y - 0.024, text, color=color, fontsize=6.5)
        if mode is None:
            fig.text(0.887, y, "未评分", color=MUTED, fontsize=7, ha="center", va="center")
        else:
            error = values[mode] - values["native"]
            fig.text(0.887, y + 0.005, delta(error[-1]), ha="center", color=INK, weight="bold", fontsize=7.4)
            fig.text(0.887, y - 0.018, delta(error[-1] - error[34]), ha="center", color=MUTED, fontsize=7)
    notes = [
        "单位为吨干物质 / 公顷。纵轴刻度独立。竖虚线为 1995 年末，全程连续推演。",
        "右栏为 M96 减完整 JAX。上行为 2010 年末库存偏差，下行为 1996–2010 年净增长偏差。",
        "直比站的紧凑物理未通过，仅补充对照完整 JAX。新站均在旧训练块内，新增土壤输入权重为零。",
    ]
    for i, note in enumerate(notes):
        fig.text(0.026, 0.064 - i * 0.019, note, color=MUTED, fontsize=6.9)
    dest.mkdir(exist_ok=False)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=dest / "alignment.json",
        overlay_svg=dest / "alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(dest / "stocks.pdf", facecolor="white")
    fig.savefig(dest / "stocks.svg", facecolor="white")
    fig.savefig(dest / "stocks.png", dpi=360, facecolor="white")
    fig.savefig(dest / "stocks.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    render(a.tables, a.output)
