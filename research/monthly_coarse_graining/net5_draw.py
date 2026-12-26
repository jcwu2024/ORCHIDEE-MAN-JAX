"""Within-site effects of the fixed growth term and diagnostic trajectories, using sealed D8 output.

Python/Matplotlib. Uses the D7 study's vector, 360 dpi PNG and 600 dpi TIFF export and strict
alignment check. No smoothing, replacement of failures, or averaging over model replicas.
"""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from audit_panel_alignment import require_matplotlib_panel_alignment

from . import joint_draw as base
from .joint_draw import INK, SITES, TEXT, YEARS, Line2D, check, plt

METHODS = ("C", "G")
MEASURES = ("net5_mae", "late_net_abs", "mae")
STOCKS = ("AGB", "BGB")
MARKS = (("#125E92", "o"), ("#AE5018", "s"))
CURVES = {
    "ref": dict(color=INK, linewidth=1.60, zorder=2),
    "C": dict(color="#007E78", linewidth=1.10, zorder=3),
    "G": dict(color="#A73E58", linewidth=1.15, linestyle=(0, (3.5, 1.8)), zorder=4),
}


def export(fig, target, name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=target / (name + "-alignment.json"),
        overlay_svg=target / (name + "-alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(target / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(target / (name + ".svg"), metadata={"Date": None})
    fig.savefig(target / (name + ".png"), dpi=360)
    fig.savefig(target / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def data(folder, pin):
    report = folder / "report-01"
    check(base.digest((report / "run.json").read_bytes()) == pin, "wrong release")
    meta = base.report(report, "report")["tables"]

    def read(tag):
        raw = (report / f"NET5_{tag}.tsv").read_bytes()
        check(base.digest(raw) == meta[tag]["sha256"], tag)
        rows = list(csv.DictReader(raw.decode("utf8").splitlines(), delimiter="\t"))
        check(len(rows) == meta[tag]["rows"], "missing rows")
        return rows

    sites, pairs, annual = (read(tag) for tag in ("SITES", "PAIRS", "ANNUAL"))
    scores = {(r["site"], r["model"], r["mode"]): r for r in sites}
    effects = {(r["site"], r["mode"]): r for r in pairs}
    check(len(sites) == len(scores) == 76 and len(pairs) == len(effects) == 38, "scope")
    ids = {
        label: tuple(r["site"] for r in pairs if r["group"] == label and r["mode"] == "strict")
        for label in ("unseen", "old", "extra")
    }
    check(set(ids["unseen"]) == set(SITES) and len(ids["old"]) == 10 and len(ids["extra"]) == 4, "split")
    order = SITES + ids["old"] + ids["extra"]
    trajectories = {}
    for key, row in scores.items():
        site, arm, mode = key
        check((row["joint"] == "0") == (site in SITES), "training scope")
        check(site not in SITES or row["d4_through"] == "NA", "prior exposure")
        seq = [v for v in annual if (v["site"], v["model"], v["mode"]) == key]
        check((row["status"] == "ok") == bool(seq), "failed trajectory")
        if not seq:
            continue
        check([int(v["year"]) for v in seq] == YEARS.tolist(), "year axis")
        a, b = (np.array([[float(v[f"{prefix}_{k}"]) for k in STOCKS] for v in seq]) for prefix in ("jax", "network"))
        check(np.isfinite([a, b]).all() and min(a.min(), b.min()) >= 0, "stock range")
        np.testing.assert_array_equal(trajectories.setdefault((site, "ref"), a), a)
        trajectories[key] = b
        residual = np.vstack((np.zeros(2), b - a))
        errors = (
            abs(residual[5:] - residual[:-5]).mean(0),
            abs(residual[-1] - residual[35]),
            abs(residual[1:]).mean(0),
        )
        np.testing.assert_allclose(
            errors, [[float(row[f"{m}_{k}"]) for k in STOCKS] for m in MEASURES], rtol=0, atol=1e-10
        )
    differences = False
    for (site, mode), row in effects.items():
        check(site in order and mode in ("strict", "signed"), "unexpected row")
        for m in METHODS:
            check(row[m + "_status"] == scores[site, m, mode]["status"], "eligibility")
            a, b = (trajectories.get((site, m, k)) for k in ("strict", "signed"))
            differences |= not np.array_equal(a, b)
        if all(row[m + "_status"] == "ok" for m in METHODS):
            for metric in MEASURES:
                for k in STOCKS:
                    field = metric + "_" + k
                    c, g = (float(scores[site, m, mode][field]) for m in METHODS)
                    check(abs(g - c - float(row[field + "_delta"])) < 1e-10, "paired effect")
    return order, effects, trajectories, differences


def heading(fig, title, mode):
    fig.text(0.029, 0.945, title, fontsize=11.3, weight="bold")
    entry = "严格入口" if mode == "strict" else "有符号日 GPP 入口"
    fig.text(0.971, 0.945, "1961–2010    /    " + entry, ha="right", color=TEXT, fontsize=7.4)


def footer(fig, notes):
    for i, line in enumerate(notes):
        fig.text(0.029, 0.089 - i * 0.026, line, fontsize=7.1, color=TEXT)


def contrasts(target, order, effects, mode):
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 184 / 25.4), dpi=360)
    fig.subplots_adjust(left=0.219, right=0.960, top=0.814, bottom=0.157, wspace=0.24)
    heading(fig, "五年净增长约束改变了哪些站的误差？", mode)
    handles = [
        Line2D([], [], color=c, marker=m, linewidth=1.1, markersize=3.6, label=label)
        for (c, m), label in zip(MARKS, ("地上生物量  AGB", "地下生物量  BGB"), strict=True)
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.021, 0.903), ncol=2, fontsize=7.5)
    fig.text(0.965, 0.896, "新增约束后的绝对误差减去原误差     负值表示改善", ha="right", fontsize=7.4)
    labels = ("五年净增长", "后 15 年净增长", "年末存量")
    positions = np.arange(len(order)) + np.array([0] * 5 + [0.8] * 10 + [1.6] * 4)
    for i, (ax, metric) in enumerate(zip(axes, MEASURES, strict=True)):
        bounds = ax.get_position()
        fig.text(bounds.x0, 0.847, "abc"[i], fontsize=9, weight="bold")
        fig.text((bounds.x0 + bounds.x1) / 2, 0.847, labels[i], ha="center", fontsize=8.2, weight="bold")
        ax.set_ylim(positions[-1] + 0.65, -0.65)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.axvline(0, color="#899BA9", lw=0.70, zorder=1)
        ax.axhspan(-0.65, 4.65, color="#EDF4F8", lw=0, zorder=0)
        ax.axhline((positions[14] + positions[15]) / 2, color="#B9C8D3", lw=0.52, zorder=0)
        extent = 0.0
        for j, (site, y) in enumerate(zip(order, positions, strict=True)):
            row = effects[site, mode]
            if i == 0:
                yp = bounds.y1 - (y + 0.65) / (positions[-1] + 1.3) * bounds.height
                if j in (0, 5, 15):
                    fig.text(
                        0.029,
                        yp,
                        {0: "未参训", 5: "原十站", 15: "扩入四站"}[j],
                        va="center",
                        fontsize=7.5,
                        weight="bold",
                    )
                text = site.replace(".0", "") + (" *" if row["strict_pair"] == "0" else "")
                fig.text(0.201, yp, text, va="center", ha="right", fontsize=7.3, weight="bold" if j < 5 else "normal")
            if not all(row[m + "_status"] == "ok" for m in METHODS):
                ax.text(0.03, y, "未通过", transform=ax.get_yaxis_transform(), va="center", fontsize=6.6)
                continue
            for k, (color, marker) in enumerate(MARKS):
                x = float(row[metric + "_" + STOCKS[k] + "_delta"])
                extent = max(extent, abs(x))
                yy = y + (-0.16 if k == 0 else 0.16)
                ax.plot([0, x], [yy, yy], color=color, lw=1.05)
                ax.plot(x, yy, marker, color=color, markersize=3.35, markeredgewidth=0)
        span = base.limit(extent)
        ax.set_xlim(-1.03 * span, 1.03 * span)
        ticks = [v * span for v in (-1, -0.5, 0, 0.5, 1)]
        ax.set_xticks(ticks, [f"{x:g}".replace("-", "−") for x in ticks])
        ax.tick_params(length=2.3, labelsize=7, width=0.55)
    footer(
        fig,
        [
            "每行对应同一个站，横轴单位为吨干物质 / 公顷，各列刻度不同。浅蓝色标出五个内部诊断站。",
            "五年净增长按 46 个滚动窗口计分，后 15 年净增长为 2010 年末减去 1995 年末，存量按 50 个年末计分。",
            "参照为同输入、原参数的完整 JAX。星号表示物理配对仅通过方法研究判据。两次训练使用相同的样本顺序。",
        ],
    )
    export(fig, target, "paired" if mode == "strict" else "paired-signed")


def trajectories(target, series, mode):
    fig, axes = plt.subplots(len(SITES), 2, figsize=(183 / 25.4, 167 / 25.4), dpi=360)
    fig.subplots_adjust(left=0.160, right=0.708, top=0.809, bottom=0.157, hspace=0.32, wspace=0.28)
    heading(fig, "未参训五站的生物量轨迹与后期增长", mode)
    handles = [
        Line2D([], [], label=label, **s)
        for s, label in zip(CURVES.values(), ("完整 JAX", "原损失  C", "加入五年净增长  G"), strict=True)
    ]
    fig.legend(
        handles=handles, loc="center left", bbox_to_anchor=(0.021, 0.901), ncol=3, handlelength=3.6, fontsize=7.5
    )
    for col, name in enumerate(("地上生物量  AGB", "地下生物量  BGB")):
        pos = axes[0, col].get_position()
        fig.text((pos.x0 + pos.x1) / 2, 0.845, name, fontsize=8.1, ha="center", weight="bold")
    fig.text(0.029, 0.845, "内部诊断站", fontsize=7.6, weight="bold")
    fig.text(0.853, 0.845, "后 15 年净增长   AGB / BGB", ha="center", fontsize=7.5, weight="bold")
    for j, site in enumerate(SITES):
        active = {m: series[site, m, mode] for m in METHODS if (site, m, mode) in series}
        if (site, "ref") in series:
            active["ref"] = series[site, "ref"]
        for col, ax in enumerate(axes[j]):
            base.ticks(ax, (1961, 1980, 1995, 2010), (1960.5, 2010.6))
            if not active:
                ax.set_axis_off()
                continue
            peak = base.limit(max(x[:, col].max() for x in active.values()))
            ax.set_ylim(0, peak)
            ax.set_yticks([0, peak / 2, peak], ["0", f"{peak / 2:g}", f"{peak:g}"])
            ax.tick_params(labelbottom=j == len(SITES) - 1)
            ax.axvspan(1995.5, 2010.6, color="#ECF2F5", lw=0)
            for m, style in CURVES.items():
                if m in active:
                    ax.plot(YEARS, active[m][:, col], **style)
        pos = axes[j, 0].get_position()
        y = (pos.y0 + pos.y1) / 2
        fig.text(0.029, y, site.replace(".0", ""), va="center", fontsize=8.1, weight="bold")
        for i, (m, style) in enumerate(CURVES.items()):
            amount = "未通过"
            if m in active:
                amount = "   /   ".join(f"{v:+.2f}".replace("-", "−") for v in active[m][-1] - active[m][34])
            y0 = y + 0.027 * (1 - i)
            fig.text(0.748, y0, "JAX" if i == 0 else m, fontsize=7.2, weight="bold", color=style["color"], va="center")
            fig.text(0.971, y0, amount, fontsize=7.2, va="center", ha="right")
    footer(
        fig,
        [
            "曲线为年末存量，各图纵轴独立。阴影为 1996–2010 年。右侧为 2010 年末减去 1995 年末的净增长量。",
            "单位均为吨干物质 / 公顷。两组模型从相同初态自主模拟 50 年，参照为同输入、原参数的完整 JAX。",
            "五站均在历史训练空间块内。前四站与已知难例 323 分组报告，只作内部诊断。",
        ],
    )
    export(fig, target, "growth" if mode == "strict" else "growth-signed")


def draw(folder, target, pin):
    base.style()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Arial"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "D8",
            "savefig.facecolor": "white",
        }
    )
    order, effects, series, differs = data(folder, pin)
    target.mkdir(exist_ok=False)
    for mode in ("strict", "signed") if differs else ("strict",):
        contrasts(target, order, effects, mode)
        trajectories(target, series, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-pin", required=True)
    args = parser.parse_args()
    draw(args.study, args.output, args.report_pin)
