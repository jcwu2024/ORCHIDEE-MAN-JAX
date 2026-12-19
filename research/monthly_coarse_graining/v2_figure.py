"""Plot paired changes from the original strict pilot reviews, without running a model."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

import psutil

from .delivery_capture import verify

START = "roots_joint"
WEIGHTS = "bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065"
GROUPS = {
    "observation": ("control", "all", "projected"),
    "signed": ("signed_control", "signed_process"),
    "checked": ("checked_control", "checked_process"),
}
LABELS = {
    "control": "原损失",
    "all": "加全部观测误差",
    "projected": "加投影误差",
    "signed_control": "原损失",
    "signed_process": "加同冠层约束",
    "checked_control": "原损失",
    "checked_process": "加同冠层约束",
}
METRICS = ("A", "D", "GPP")
MISSING = {"GPP": "083.0-113.0", "A": "229.0-117.0", "D": "229.0-117.0"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reviews(pilot):
    reviews, receipts = {}, {}
    for study in GROUPS:
        folder = pilot / "review" / study
        raw = (folder / "run.json").read_bytes()
        receipts[study] = hashlib.sha256(raw).hexdigest()
        receipt = json.loads((folder / "complete.json").read_bytes())
        reviews[study] = json.loads(raw)
        verify(receipt["run"] == receipts[study] and reviews[study]["study"] == study, "review identity")
    return reviews, receipts


def value(site, metric):
    if site["status"] != "ok":
        return None
    if metric == "GPP":
        window = site["windows"]["second24"]
        verify(window["available"] and (window["first_year"], window["last_year"]) == (1987, 2010), "window")
        result = abs(window["relative_percent"]["GPP"])
        expected = 100 * abs(window["predicted"]["GPP"] / window["physical"]["GPP"] - 1)
        verify(math.isclose(result, expected, abs_tol=1e-10), "absolute cumulative GPP error")
    else:
        result = site["score"][metric]
    verify(math.isfinite(result) and result >= 0, "invalid error")
    return result


def paired(series, baseline, metric, model):
    verify(list(series) == list(baseline), "station identity and order")
    for name, ref in baseline.items():
        item = series[name]
        x, y = value(ref, metric), value(item, metric)
        if metric == "GPP" and x is not None and y is not None:
            verify(ref["physical_daily"] == item["physical_daily"], "different physical GPP")
        yield dict(
            metric=metric,
            model=model,
            station=name,
            status=item["status"],
            original_status=ref["status"],
            original=x,
            candidate=y,
            change=None if x is None or y is None else y - x,
        )


def collect(reviews):
    rows = []
    ref = reviews["observation"]
    base = ref["validation"][START]
    original = ref["long"]["candidates"][START]
    verify(base["candidate"]["fit"]["weights"] == WEIGHTS, "first release weights")
    for study, names in GROUPS.items():
        report = reviews[study]
        cohort = report["validation"]
        long = report["long"]["candidates"]
        verify(
            set(cohort) == set(long) == {START, *names}
            and cohort[START]["report_sha256"] == base["report_sha256"]
            and long[START]["provenance"]["report_sha256"] == original["provenance"]["report_sha256"],
            "frozen release mismatch",
        )
        for name in names:
            verify(
                cohort[name]["roster"] == base["roster"]
                and cohort[name]["candidate"] == long[name]["provenance"]["candidate"]
                and report["training"][name]["fit"] == cohort[name]["candidate"]["fit"],
                "paired inputs or weights",
            )
            for metric in METRICS:
                source = long if metric == "GPP" else cohort
                pair = list(paired(source[name]["sites"], source[START]["sites"], metric, name))
                verify(
                    len(pair) == (4 if metric == "GPP" else 8)
                    and [r["station"] for r in pair if r["original"] is None] == [MISSING[metric]]
                    and all(r["status"] == r["original_status"] for r in pair),
                    "coverage changed, inspect failures before plotting",
                )
                estimate = mean(r["candidate"] for r in pair if r["change"] is not None)
                check = (
                    long[name]["absolute_percent"]["second24"]["GPP"]
                    if metric == "GPP"
                    else cohort[name]["summary"]["all"]["metrics"][metric]
                )
                verify(math.isclose(estimate, check["mean"], abs_tol=1e-12), "station average")
                rows.extend(pair)
    return rows


def plot(rows, out, scripts):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    sys.path.insert(0, str(scripts.resolve()))
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    finally:
        sys.path.pop(0)
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC") if f in font_manager.get_font_names()), None)
    verify(font is not None, "Chinese sans-serif font required")
    dark, quiet, accent = "#18303D", "#526979", "#076C72"
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": [font, "Arial", "DejaVu Sans"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "paired-changes",
        "axes.linewidth": 0.55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": quiet,
        "axes.labelcolor": dark,
        "text.color": dark,
        "xtick.color": quiet,
        "ytick.color": dark,
        "legend.frameon": False,
    }
    titles = ("碳量轨迹", "参数响应", "后 24 年累计 GPP")
    labels = ("标准化误差 A 的变化", "标准化误差 D 的变化", "绝对百分误差的变化（百分点）")
    centers = [0, 1, 2, 3.45, 4.45, 5.90, 6.90]
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 124 / 25.4))
        fig.subplots_adjust(left=0.218, right=0.976, top=0.79, bottom=0.135, wspace=0.205)
        for j, (metric, ax) in enumerate(zip(METRICS, axes, strict=True)):
            points = [r for r in rows if r["metric"] == metric and r["change"] is not None]
            # A and D share a normalized scale, unlike absolute percentage errors.
            scope = ("GPP",) if j == 2 else ("A", "D")
            span = [r["change"] for r in rows if r["metric"] in scope and r["change"] is not None]
            lower, upper = min(span), max(span)
            scale = max(abs(lower), abs(upper), 1e-8)
            lo, hi = min(-0.28 * scale, lower) - 0.08 * scale, max(0.28 * scale, upper) + 0.08 * scale
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
            ax.set_ylim(7.48, -0.58)
            ax.set_yticks(centers, labels=LABELS.values() if j == 0 else [""] * len(centers))
            ax.tick_params(axis="y", length=0, pad=7)
            ax.tick_params(axis="x", length=3, width=0.55, labelsize=6.5)
            ax.axvline(0, color="#78909A", lw=0.7, zorder=0)
            for divider in (2.725, 5.175):
                ax.axhline(divider, color="#C9D5DA", lw=0.6, zorder=0)
            for divider in (0.535, 1.535, 3.985, 6.435):
                ax.axhline(divider, color="#E1E8EB", lw=0.4, ls=(0, (3, 3)), zorder=0)
            first = [r["original"] for r in points if r["model"] == "control"]
            info = (
                f"训练站 {len(first)}/4  ·  第一版均值 {mean(first):.2f}%"
                if j == 2
                else f"验证站 {len(first)}/8  ·  第一版均值 {mean(first):.4f}"
            )
            ax.text(0, 1.096, "abc"[j], fontsize=9, weight="bold", transform=ax.transAxes)
            ax.text(0.10, 1.096, titles[j], fontsize=8.5, weight="bold", transform=ax.transAxes)
            ax.text(0.10, 1.035, info, fontsize=6.6, color=quiet, transform=ax.transAxes)
            for name, center in zip(LABELS, centers, strict=True):
                vals = [p["change"] for p in points if p["model"] == name]
                verify(len(vals) == len(first), "unequal display coverage")
                # Keep a gap around the mean and preserve the order in the source roster.
                offsets = (-0.39, -0.29, -0.19, 0.16, 0.26, 0.36, 0.46) if len(vals) == 7 else (-0.20, 0.2, 0.32)
                ax.scatter(vals, [center + k for k in offsets], s=6.5, color="#8394A1", linewidths=0, zorder=2)
                ax.scatter(mean(vals), center, s=19, marker="D", color=accent, linewidths=0, zorder=3)
            ax.set_xlabel(labels[j], labelpad=6, fontsize=7)
        left = axes[0]
        for y, txt in ((1, "原版续训"), (3.95, "保留负值续训"), (6.4, "完整重训")):
            left.text(
                -0.89,
                y,
                txt,
                ha="left",
                va="center",
                weight="bold",
                fontsize=6.7,
                color=quiet,
                transform=left.get_yaxis_transform(),
            )
        handles = [
            Line2D([], [], ls="none", marker="o", color="#8394A1", ms=3, label="单站"),
            Line2D([], [], ls="none", marker="D", color=accent, ms=4, label="站均值"),
        ]
        fig.text(0.018, 0.94, "相对第一版的误差变化", fontsize=10.5, weight="bold")
        fig.text(0.359, 0.94, "负值为改善，正值为退化", fontsize=7.8, color=quiet)
        fig.legend(
            handles=handles,
            loc="center right",
            bbox_to_anchor=(0.983, 0.95),
            ncol=2,
            fontsize=7.5,
            handletextpad=0.25,
            columnspacing=1.2,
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
        fig.savefig(out / "comparison.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "comparison.svg", metadata={"Date": None})
        fig.savefig(out / "comparison.png", dpi=360)
        fig.savefig(out / "comparison.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig)
    return dict(font=font, matplotlib=matplotlib.__version__, width_mm=183, height_mm=124)


def run(args):
    psutil.Process().cpu_affinity([args.cpu])
    reports, receipts = read_reviews(args.pilot)
    rows = collect(reports)
    args.output.mkdir(exist_ok=False, parents=True)
    with (args.output / "stations.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rendering = plot(rows, args.output, args.audit_scripts)
    verify(read_reviews(args.pilot)[1] == receipts, "inputs changed")
    record = dict(
        reviews=receipts,
        source=digest(Path(__file__)),
        command=sys.argv,
        cpu=args.cpu,
        python=sys.executable,
        alignment=digest(args.audit_scripts / "audit_panel_alignment.py"),
        files={p.name: digest(p) for p in sorted(args.output.iterdir())},
        **rendering,
    )
    (args.output / "complete.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pilot", "audit-scripts", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=16)
    run(parser.parse_args())
