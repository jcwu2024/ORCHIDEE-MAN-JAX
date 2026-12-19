"""Describe physical transfer at the prespecified sites without rerunning a model."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import psutil

from . import forward_deployment as deployment
from . import forward_run
from .compact_audit import check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

SERIES = ("base", "main", "metric")
SOURCES = ("transfer_figure", "forward_deployment", "forward_run")
PANEL = ("loss", "deviation", "future")
ARMS = ("base", "mix1", "mix2", "mix3", "mix4")


def checked_scalar(x):
    verify(x >= 0 and np.isfinite(x), "finite nonnegative score")
    return float(x)


def align(audit, forecast):
    """Neither missing targets nor repeated site identifiers can change the plotted population."""
    sites = list(forecast["ledger"])
    verify(
        [r["site"] for r in audit["physical"]["sites"]] == sites
        and all(audit[key] == forecast[key] for key in ("candidate", "selection", "inputs", "labels")),
        "same short and long inventory",
    )
    table = {}
    for k, name in (("main", "main"), ("metric", "metric_estimator")):
        group = audit[name]
        verify(group["run"] == forecast["inverse"][k], "same fitted parameters")
        items = group["experiments"]
        rows = {(r["site"], r["tag"]): r for r in items}
        verify(len(items) == len(rows) == 160 and rows.keys() == deployment.targets(sites), "all original targets")
        table[k] = rows
    return table


def short_result(site, table):
    """Full paired sets only. Missing scores stay missing, distinct from a true zero."""
    changed = []
    null = []
    for arm in ARMS:
        for n in (0, 1):
            tag = f"{arm}-noise{n}"
            pair = [table[k][site, tag] for k in deployment.METHODS]
            verify(
                all((r["site"], r["tag"], r["arm"], r["noise"]) == (site, tag, arm, n) for r in pair), "trial identity"
            )
            if any(r["status"] != "ok" for r in pair):
                continue
            m, w = pair
            verify(
                m["reference"] == w["reference"]
                and m["expected"] == w["expected"]
                and m["baseline"]["objective"] == w["baseline"]["objective"],
                "same clean physical baseline",
            )
            if arm == "base":
                verify(m["expected"] == [1.0] * 4 and m["baseline"]["objective"] == 0, "true no-change target")
                errors = np.asarray([r["relative_parameter_error"] for r in pair])
                verify(errors.shape == (2, 4) and np.isfinite(errors).all(), "two vectors of four parameters")
                null.append([0.0, *np.max(np.abs(errors), axis=1)])
            else:
                changed.append([checked_scalar(v["objective"]) for v in (m["baseline"], m["fitted"], w["fitted"])])
    result = dict(changed_pairs=len(changed), control_pairs=len(null))
    for field, samples, expected, fn in (("loss", changed, 8, np.median), ("deviation", null, 2, np.max)):
        values = fn(samples, axis=0) if len(samples) == expected else [None] * len(SERIES)
        for k, v in zip(SERIES, values, strict=True):
            result[f"{field}_{k}"] = None if v is None else checked_scalar(v)
    return result


def long_result(ledger, row):
    win = row["windows"][deployment.WINDOW]
    verify(win["days"] == 15330 and win["observations"] == 1092, "fixed 42-year window")
    output = {}
    for k in forward_run.ARMS:
        status = ledger["arms"][k].get("physical", {}).get("status", "unavailable")
        verify((status == "ok") == row["availability"]["physical"][k], "physical completion")
        output[f"physical_{k}"] = status
    for k in SERIES:
        loss = win["physical"][k]
        ready = output["physical_truth"] == output[f"physical_{k}"] == "ok"
        verify((loss is not None) == ready, "paired future trajectory")
        output[f"future_{k}"] = None if loss is None else checked_scalar(loss["rms_in_sigma"])
    return output


def collect(audit, forecast):
    table = align(audit, forecast)
    stations = audit["changed_comparison"]["station_medians"]["all"]["sites"]
    medians = {s["site"]: s for s in stations}
    output = []
    for i, (site, item) in enumerate(forecast["ledger"].items()):
        tag = forward_run.design(i)[1]
        verify((item["site"], item["slot"], item["tag"]) == (site, i + 1, tag), "original site allocation")
        row = dict(slot=i + 1, site=site, long_target=tag, short_status=item["physical_six_year"])
        row.update(short_result(site, table))
        if row["changed_pairs"] == 8:
            meta = medians[site]
            verify(meta["complete"] and all(meta[k] == row["loss_" + k] for k in deployment.METHODS), "station medians")
        row.update(long_result(item, forecast["sites"][site]))
        output.append(row)
    return output


def write_table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def no_data(row, field):
    if row["short_status"] != "admitted":
        return "物理未准入"
    if field == "future":
        return "长期真值缺失" if row["physical_truth"] != "ok" else "回代缺失"
    return "配对不全"


def tick_values(top, root_scale):
    """Choose rounded ticks in raw units. The first panel includes zero and uses square-root spacing."""
    if root_scale:
        extended = np.sqrt(top)
        step = 10 ** np.floor(np.log10(extended / 4))
        width = next(k * step for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if 4 * k * step >= extended)
        count = int(np.ceil(extended / width))
        return np.square(width * np.arange(1 + count))
    from matplotlib.ticker import MaxNLocator

    return MaxNLocator(nbins=5, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(0, top)


def forecast_log_axis(values):
    """Use raw scores on a log axis only when every observed value is positive."""
    if not values or min(values) <= 0:
        return None
    low, high = np.log10([min(values), max(values)])
    padding = max(0.04 * (high - low), (0.8 - (high - low)) / 2)
    limits = 10.0 ** np.array([low - padding, high + padding])
    decades = 10.0 ** np.arange(np.floor(low - padding), np.ceil(high + padding) + 1)
    ticks = np.outer(decades, [1, 2, 5]).ravel()
    return limits, ticks[(ticks >= limits[0]) & (ticks <= limits[1])]


def plot(rows, out, audit_scripts):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    sys.path.insert(0, str(audit_scripts.resolve()))
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    finally:
        sys.path.pop(0)
    font = next(
        (
            name
            for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC")
            if name in font_manager.get_font_names()
        ),
        None,
    )
    verify(font is not None, "a Chinese sans-serif font is required")
    settings = {
        "font.family": "sans-serif",
        "font.sans-serif": [font, "Arial", "DejaVu Sans"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "orchidee-man-transfer",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#4A5257",
        "xtick.color": "#2A353D",
        "ytick.color": "#2A353D",
        "text.color": "#172B38",
    }
    labels = ["初始参数", "普通反演", "加权反演（含先验）"]
    style = [
        dict(marker="s", color="#64727A", markerfacecolor="#64727A", markersize=3.5),
        dict(marker="o", color="#006CA5", markerfacecolor="white", markersize=4.1),
        dict(marker="D", color="#BE5000", markerfacecolor="#BE5000", markersize=3.5),
    ]
    titles = ("前三年的物理拟合", "原参数正确时的误调", "后 42 年的物理预报")
    subtitles = ("4 种干预，各含无噪和加噪观测", "每站 2 个不变对照，4 个参数", "每站 1 个预定加噪目标")
    xlabels = ("拟合损失中位数（平方根间距）", "最大绝对偏移（%）", "标准化残差均方根")
    with plt.rc_context(settings):
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(183 / 25.4, 154 / 25.4),
            dpi=360,
            gridspec_kw=dict(left=0.101, right=0.985, bottom=0.110, top=0.820, wspace=0.145),
        )
        for j, (ax, field) in enumerate(zip(axes, PANEL, strict=True)):
            ax.set_ylim(len(rows) - 0.40, -0.60)
            ax.set_yticks(range(len(rows)), [r["site"] for r in rows] if j == 0 else [])
            ax.tick_params(axis="y", labelsize=6.4, pad=4, length=0)
            ax.tick_params(axis="x", labelsize=6.5, length=2.4, width=0.6, pad=3)
            ax.text(0, 1.109, "abc"[j], transform=ax.transAxes, fontsize=9, fontweight="bold", va="baseline")
            ax.text(0.085, 1.109, titles[j], transform=ax.transAxes, fontsize=8, fontweight="bold", va="baseline")
            ax.text(0.085, 1.052, subtitles[j], transform=ax.transAxes, fontsize=6.6, color="#44545D", va="baseline")
            vals = [[r[field + "_" + k] for k in SERIES] for r in rows]
            present = [v for row_vals in vals for v in row_vals if v is not None]
            scale = forecast_log_axis(present) if field == "future" else None
            if scale is not None:
                limits, ticks = scale
                positions = ticks
                ax.set_xscale("log")
                ax.minorticks_off()
                ax.set_xlim(*limits)
            else:
                top = max(present, default=0.0)
                ticks = tick_values(top if top > 0 else 1.0, j == 0)
                positions = np.sqrt(ticks) if j == 0 else ticks
                ax.set_xlim(-0.038 * positions[-1], 1.038 * positions[-1])
            xlabel = xlabels[j] + ("（对数轴）" if scale is not None else "")
            ax.set_xlabel(xlabel, fontsize=7, labelpad=5)
            ax.set_xticks(positions, [f"{v:g}" for v in ticks])
            ax.set_axisbelow(True)
            for i, (row, v) in enumerate(zip(rows, vals, strict=True)):
                if i:
                    ax.axhline(i - 0.5, color="#E1E6E9", linewidth=0.5, zorder=0)
                ready = [k for k, x in enumerate(v) if x is not None]
                if not ready:
                    ax.text(
                        0.5,
                        i,
                        no_data(row, field),
                        transform=ax.get_yaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=6.1,
                        color="#556269",
                    )
                    continue
                ax.vlines(positions, i - 0.5, i + 0.5, color="#DDE3E7", linewidth=0.5, zorder=0)
                x = [np.sqrt(v[k]) if j == 0 else v[k] for k in ready]
                y = [i + (k - 1) * 0.237 for k in ready]
                ax.plot(x, y, color="#AEBBC2", linewidth=0.65, solid_capstyle="round", zorder=2)
                for k, u, h in zip(ready, x, y, strict=True):
                    ax.plot(u, h, linestyle="none", markeredgewidth=0.85, zorder=3, **style[k])
                if len(ready) < 3:
                    # Mark a partial row in the gutter without placing a data marker on the zero tick.
                    ax.text(
                        1.02, i, "*", transform=ax.get_yaxis_transform(), va="center", fontsize=6.8, color="#556269"
                    )
        handles = [
            Line2D([], [], linestyle="none", markeredgewidth=0.85, label=name, **s)
            for name, s in zip(labels, style, strict=True)
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.996),
            frameon=False,
            ncol=3,
            columnspacing=2.6,
            handlelength=1.15,
            handletextpad=0.5,
            fontsize=7.2,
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
        fig.savefig(out / "transfer.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "transfer.svg", metadata={"Date": None})
        fig.savefig(out / "transfer.png", dpi=360)
        fig.savefig(out / "transfer.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig)
    return dict(font=font, matplotlib=matplotlib.__version__, width_mm=183, height_mm=154)


def run(args):
    psutil.Process().cpu_affinity([args.cpu])
    source = scripts(SOURCES)
    forecast, long_digest = deployment.read_forecast(args.forecast)
    audit = read_json(args.audit, forecast["audit"])
    rows = collect(audit, forecast)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "stations.csv", rows)
    details = plot(rows, args.output, args.audit_scripts)
    check_file(args.audit, forecast["audit"])
    check_file(args.forecast / "report.json", long_digest)
    verify(source == scripts(SOURCES), "plotting source changed")
    files = {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    write(
        args.output / "complete.json",
        dict(
            audit=forecast["audit"],
            forecast=long_digest,
            source=source,
            files=files,
            rendering=details,
            alignment_code=sha(args.audit_scripts / "audit_panel_alignment.py"),
            python=sys.executable,
            numpy=np.__version__,
            command=sys.argv,
            cpu=args.cpu,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forecast", "audit", "output", "audit-scripts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
