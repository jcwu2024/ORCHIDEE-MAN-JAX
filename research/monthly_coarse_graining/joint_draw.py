"""Plot the five internal diagnostics and the prespecified models, using sealed output only.

The second sheet is a descriptive, post-hoc trace. Daily LAI comes from the compact
teacher. Stocks and fluxes are compared with full JAX. No smoothed values, pooling
of sites, error bands from years, or substitution of signed runs for failed strict ones.
Requires the nature-figure audit_panel_alignment module on PYTHONPATH.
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

SITES = ("307.0-087.0", "329.0-085.0", "219.0-087.0", "143.0-079.0", "323.0-083.0")
YEARS = np.arange(1961, 2011)
INK, TEXT, EDGE = "#14283C", "#455969", "#9DAEBB"
ORDER = ("ref", "M96", "A", "C")
STYLE = {
    "ref": dict(color=INK, linewidth=1.65, zorder=2),
    "M96": dict(color="#BE5A17", linewidth=1.12, linestyle=(0, (4, 1.7)), zorder=4),
    "A": dict(color="#824C98", linewidth=1.05, linestyle=(0, (1.2, 1.35)), zorder=5),
    "C": dict(color="#007E78", linewidth=1.23, zorder=3),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def report(path, stage):
    raw = (path / "run.json").read_bytes()
    check(json.loads((path / "complete.json").read_bytes()) == {"report": digest(raw)}, "unsealed data")
    row = json.loads(raw)
    check(row["stage"] == stage, "wrong artifact")
    return row


def parse(path, tag, token):
    raw = (path / f"JOINT_{tag}.tsv").read_bytes()
    check(digest(raw) == token, "unverified " + tag)
    return list(csv.DictReader(io.StringIO(raw.decode("utf8")), delimiter="\t"))


def data(folder):
    path = folder / "report-01"
    meta = report(path, "summary")["tables"]
    scores, annual = (parse(path, k, meta[k]["sha256"]) for k in ("SCORES", "ANNUAL"))
    group = [r for r in scores if r["group"] == "unseen"]
    check({r["site"] for r in group} == set(SITES), "changed diagnostic cohort")
    check(all(r["joint"] == "0" and r["d4_through"] == "NA" for r in group), "fit exposure")
    check(len(group) == 5 * 2 * len(SITES), "incomplete diagnostic denominator")
    traces = {}
    for r in group:
        key = r["site"], r["model"], r["mode"]
        series = [x for x in annual if (x["site"], x["model"], x["mode"]) == key]
        check(key not in traces and (r["status"] == "ok") == bool(series), "duplicate or failed case")
        traces[key] = None
        if not series:
            continue
        check([int(x["year"]) for x in series] == YEARS.tolist(), "incomplete year axis")
        raw = [
            np.array([[float(x[f"{label}_{k}"]) for k in ("AGB", "BGB", "NPP")] for x in series])
            for label in ("jax", "network")
        ]
        check(np.isfinite(raw).all() and min(x[:, :2].min() for x in raw) >= 0, "invalid stocks")
        err = raw[1][:, :2] - raw[0][:, :2]
        np.testing.assert_allclose(
            [abs(err).mean(0), err[-1] - err[34]],
            [[float(r[k + "_" + v]) for v in ("AGB", "BGB")] for k in ("mae", "late_net_bias")],
            atol=1e-10,
            rtol=0,
        )
        traces[key] = raw
    return {r["site"]: r["usda"] for r in group}, traces


def series_for(traces, site, mode):
    result = {}
    for (s, m, b), pair in traces.items():
        if s != site or pair is None:
            continue
        if "ref" in result:
            np.testing.assert_array_equal(pair[0], result["ref"])
        result["ref"] = pair[0]
        if b == mode and m in ORDER:
            result[m] = pair[1]
    return result


def canopy_data(folders, traces):
    series, levels = {}, None
    refs = series_for(traces, SITES[-1], "signed")
    for folder in folders:
        meta = report(folder, "canopy")
        check(meta["site"] == SITES[-1], "wrong station")
        if levels is not None:
            np.testing.assert_array_equal(levels, meta["levels"])
        levels = np.array(meta["levels"])
        annual = parse(folder, "CANOPY", meta["annual"])
        raw = (folder / "dawn.npz").read_bytes()
        check(digest(raw) == meta["series"], "daily LAI")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            for key in f.files:
                model = "ref" if key == "compact" else key
                if model not in ORDER:
                    continue
                tag = "compact_lai_full_jax_flux" if key == "compact" else key
                rows = [r for r in annual if r["model"] == tag]
                check([int(x["year"]) for x in rows] == YEARS.tolist(), "incomplete canopy years")
                lai = f[key].reshape(50, 365)
                check(np.isfinite(lai).all() and lai.min() >= 0, "invalid LAI")
                if model in series:
                    check(model == "ref", "duplicated model")
                    np.testing.assert_array_equal(lai, series[model])
                series[model] = lai
                np.testing.assert_array_equal(lai.max(1), [float(r["max_lai"]) for r in rows])
                np.testing.assert_array_equal([float(r["NPP"]) for r in rows], refs[model][:, 2])
    check(set(series) == set(refs), "missing signed results")
    return series, refs, levels


def style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 7,
            "text.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": EDGE,
            "axes.linewidth": 0.55,
            "legend.frameon": False,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
        }
    )


def header(fig, title, subtitle, ref, y):
    fig.text(0.029, 0.942, title, fontsize=11.5, weight="bold")
    fig.text(0.971, 0.942, subtitle, ha="right", fontsize=7.4, color=TEXT)
    handles = [
        Line2D([], [], label=label, **STYLE[model])
        for model, label in zip(ORDER, (ref, "原 M96", "A   十站联合训练", "C   第二阶段扩样"), strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.022, y),
        ncol=4,
        columnspacing=1.85,
        handlelength=3.5,
        handletextpad=0.7,
        fontsize=7.2,
    )


def save(fig, target, name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=target / (name + "-alignment.json"),
        overlay_svg=target / (name + "-alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(target / (name + ".pdf"), facecolor="white")
    fig.savefig(target / (name + ".svg"), facecolor="white")
    fig.savefig(target / (name + ".png"), dpi=360, facecolor="white")
    fig.savefig(target / (name + ".tiff"), dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def limit(peak):
    check(np.isfinite(peak) and peak >= 0, "invalid peak stock")
    power = 0.001
    while peak >= 10 * power:
        power *= 10
    return next(v * power for v in (1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12) if v * power >= 1.06 * peak)


def ticks(ax, x, xlim):
    ax.tick_params(length=2.1, width=0.55, pad=2.8, labelsize=6.6)
    ax.set_xlim(*xlim)
    ax.set_xticks(x)


def stock_axes(ax, series, col):
    ticks(ax, (1961, 1980, 1995, 2010), (1960.5, 2010.6))
    if not series:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "无可用序列", ha="center", transform=ax.transAxes)
        return
    top = limit(max(v[:, col].max() for v in series.values()))
    ax.set_yticks([0, top / 2, top], ["0", f"{top / 2:g}", f"{top:g}"])
    ax.set_ylim(0, top)
    ax.axvspan(1995.5, 2010.6, color="#ECF2F5", lw=0, zorder=0)
    for name in ORDER:
        if name in series:
            ax.plot(YEARS, series[name][:, col], **STYLE[name])


def stocks(target, ids, traces, mode):
    fig, axes = plt.subplots(len(SITES), 2, figsize=(183 / 25.4, 176 / 25.4), dpi=360)
    fig.subplots_adjust(left=0.192, right=0.735, top=0.815, bottom=0.152, hspace=0.30, wspace=0.26)
    label = "严格入口" if mode == "strict" else "有符号日 GPP 入口"
    header(fig, "未参与训练的五站能否跟上后期增长？", "1961–2010    /    " + label, "完整 JAX", 0.902)
    for j, name in enumerate(("地上生物量  AGB", "地下生物量  BGB")):
        bb = axes[0, j].get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.85, name, ha="center", weight="bold", fontsize=8)
    fig.text(0.029, 0.85, "内部诊断站", weight="bold", fontsize=8)
    fig.text(0.873, 0.85, "后期净增长偏差  AGB / BGB", ha="center", weight="bold", fontsize=7.4)
    for i, site in enumerate(SITES):
        seq = series_for(traces, site, mode)
        for k, ax in enumerate(axes[i]):
            stock_axes(ax, seq, k)
            ax.tick_params(labelbottom=i == len(SITES) - 1)
        bounds = axes[i, 0].get_position()
        y = (bounds.y0 + bounds.y1) / 2
        fig.text(0.029, y + 0.012, site.replace(".0", ""), fontsize=8.5, weight="bold")
        fig.text(0.029, y - 0.010, "USDA " + ids[site], color=TEXT, fontsize=7.1)
        fig.text(0.029, y - 0.031, "已知难例" if site == SITES[-1] else "本批新站", color=TEXT, fontsize=7)
        for j, m in enumerate(ORDER[1:]):
            cell = "未通过"
            if m in seq:
                bias = seq[m][:, :2] - seq["ref"][:, :2]
                cell = "  /  ".join(f"{v:+.2f}".replace("-", "−") for v in (bias[-1] - bias[34]))
            yy = y + 0.025 * (1 - j)
            fig.text(0.777, yy, m, va="center", fontsize=7, weight="bold", color=STYLE[m]["color"])
            fig.text(0.977, yy, cell, va="center", ha="right", fontsize=7, color=INK)
    notes = [
        "年末生物量单位为吨干物质 / 公顷。各图纵轴独立。浅色区域为 1996–2010 年。",
        "右列为模型与完整 JAX 在后 15 年净增长量上的差值。负数表示低估，未通过的入口不绘线。",
        "五站都在历史训练块内，未用于模型训练。全程连续推演，末段只作分段诊断。",
    ]
    for n, text in enumerate(notes):
        fig.text(0.029, 0.086 - n * 0.024, text, fontsize=7.1, color=TEXT)
    save(fig, target, "unseen" if mode == "strict" else "unseen-signed")


def canopy(target, daily, refs, levels):
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 146 / 25.4), dpi=360)
    fig.subplots_adjust(left=0.099, right=0.967, top=0.754, bottom=0.186, hspace=0.58, wspace=0.28)
    header(fig, "323 站的生长轨迹何时分开？", "323.0-083.0    /    有符号日 GPP 入口", "物理参照", 0.891)
    a, b, c, d = axes.flat
    for ax, label, title in zip(
        (a, b, c, d),
        "abcd",
        ("1964 年日初叶面积指数", "1965–2001 年内最大叶面积指数", "年内最多可积分叶层数", "年净初级生产力  (g C / m²)"),
        strict=True,
    ):
        pos = ax.get_position()
        fig.text(pos.x0 - 0.061, pos.y1 + 0.034, label, weight="bold", fontsize=9.5)
        fig.text(pos.x0, pos.y1 + 0.034, title, weight="bold", fontsize=8.1)
    ticks(a, (1, 90, 180, 270, 365), (0, 366))
    ticks(b, (1965, 1977, 1989, 2001), (1964.7, 2001.3))
    for ax in (c, d):
        ticks(ax, (1961, 1980, 1995, 2010), (1960.5, 2010.5))
    for ax, upper in ((a, 0.50), (b, 0.40)):
        upper = max(upper, 1.05 * max(np.max(x[3] if ax is a else x[4:41]) for x in daily.values()))
        ax.set_ylim(0, upper)
        ax.set_yticks([0, *levels[2:4]], ("0", *(f"{v:.3f}" for v in levels[2:4])))
        for x in levels[2:4]:
            ax.axhline(x, color=TEXT, lw=0.7, ls=(0, (2.5, 2.5)), zorder=1)
    c.set_ylim(0, 20)
    c.set_yticks((0, 5, 10, 15, 20))
    d.axhline(0, color=EDGE, lw=0.55, zorder=1)
    for model in ORDER:
        if model not in daily:
            continue
        lai = daily[model]
        layers = np.where(lai > 0, np.searchsorted(levels, lai, side="right"), 0)
        a.plot(np.arange(1, 366), lai[3], **STYLE[model])
        b.plot(YEARS[4:41], lai[4:41].max(1), **STYLE[model])
        c.plot(YEARS, layers.max(1), **STYLE[model])
        d.plot(YEARS, refs[model][:, 2], **STYLE[model])
    notes = [
        "a 横轴为年内日序，b–d 为年份。两条横虚线为进入第三、第四叶层的叶面积指数阈值。",
        "a–c 物理参照来自紧凑列，d 来自完整 JAX。可积分叶层数只反映叶面积条件，光合还受气象和供水限制。",
        "同初态、原参数、连续 50 年推演。曲线为单站事后诊断，不能单独识别因果。",
    ]
    absent = [m for m in ORDER[1:] if m not in daily]
    if absent:
        notes[-1] += "   未通过  " + " / ".join(absent)
    for i, note in enumerate(notes):
        fig.text(0.029, 0.102 - i * 0.029, note, color=TEXT, fontsize=7)
    save(fig, target, "canopy")


def draw(folder, canopy_dirs, target):
    style()
    ids, traces = data(folder)
    layers = canopy_data(canopy_dirs, traces)
    target.mkdir(exist_ok=False)
    stocks(target, ids, traces, "strict")
    if any(x is None for (_, m, _), x in traces.items() if m in ORDER):
        stocks(target, ids, traces, "signed")
    canopy(target, *layers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--canopy", required=True, type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    draw(args.study, args.canopy, args.output)
