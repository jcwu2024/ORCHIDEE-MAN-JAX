"""Two D10 questions. Where does batching help? How do matched stock and growth errors change?

The speed experiment uses the first real M96 update and three hot repetitions.
The quantitative panels use only checked data. No interpolation, external images
or independent-test outcomes. The paired plot preserves each station and ties.
All growth values are absolute errors in Mg dry matter per hectare.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import forge_pool as spec
from . import teacher50_store as store
from .delivery_capture import verify

BLUE, ORANGE = "#176591", "#BB541C"
CPU, GPU = "#465974", "#007968"
ENDPOINTS = ("m96-P", "intraday-P", "m96-J", "intraday-J")


def table(folder, name, pin):
    path = folder / (name + ".tsv")
    verify(spec.digest(path) == pin, "figure table")
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def matched(annual, station, reference, mode):
    def keep(r):
        return r["reference"] == reference and r["mode"] == mode

    trajectories, gains = {}, {}
    for name in ENDPOINTS:
        rows = [r for r in annual if keep(r) and r["scope"] == "D10" and r["model"] == name]
        sites = [r for r in station if keep(r) and r["common_D10"] == "1" and r["model"] == name]
        verify([int(r["year"]) for r in rows] == list(range(1961, 2011)) and len(sites) > 0, "continuous period")
        ids = sorted(r["site"] for r in sites)
        verify(len(ids) == len(set(ids)) and all(int(r["common"]) == len(ids) for r in rows), "denominator")
        if name == ENDPOINTS[0]:
            common = ids
        verify(ids == common, "unpaired predictions")
        trajectories[name] = np.array([[float(r["mae_" + k]) for k in ("AGB", "BGB")] for r in rows])
        gains[name] = np.array(
            [[float(r["late_net_abs_" + k]) for k in ("AGB", "BGB")] for r in sorted(sites, key=lambda v: v["site"])]
        )
        for a in (trajectories[name], gains[name]):
            verify(np.isfinite(a).all() and a.min() >= 0, "finite absolute errors")
    return common, trajectories, gains


def style(axis, letter, title):
    axis.set_title(title, loc="left", fontsize=8, pad=7, fontweight="bold")
    axis.text(-0.18, 1.075, letter, va="baseline", ha="left", transform=axis.transAxes, fontsize=10, fontweight="bold")
    axis.set_axisbelow(True)
    axis.tick_params(length=3, width=0.7)
    axis.grid(axis="y", color="#E5E8EB", linewidth=0.5)


def performance(plt, rows):
    import matplotlib.ticker as ticker

    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 84 / 25.4))
    fig.subplots_adjust(left=0.105, right=0.977, bottom=0.21, top=0.75, wspace=0.34)
    for j, (stage, title) in enumerate((("P", "Water and heat · 73 days"), ("J", "Coupled model · 365 days"))):
        r = [v for v in rows if v["stage"] == stage and v["task"] == "segment"]
        axis = axes[j]
        batch = np.array([int(v["batch"]) for v in r])
        verify(len(batch) >= 4 and np.all(np.diff(batch) > 0) and batch[0] == 1, "batch ladder")
        axis.set_xscale("log", base=2)
        style(axis, "ab"[j], title)
        for key, label, color, marker in (
            ("cpu", "Windows CPU, one core", CPU, "o"),
            ("gpu", "WSL GPU, RTX 3050", GPU, "^"),
        ):

            def rate(field):
                return np.array([int(v["days"]) * int(v["batch"]) / float(v[key + "_" + field + "_s"]) for v in r])

            y = rate("hot")
            check = [float(v[key + "_station_days_s"]) for v in r]
            np.testing.assert_allclose(y, check, rtol=1e-12)
            axis.errorbar(
                batch,
                y,
                yerr=np.stack((y - rate("max"), rate("min") - y)),
                label=label,
                color=color,
                lw=1.35,
                elinewidth=0.7,
                capthick=0.7,
                capsize=2.2,
                marker=marker,
                ms=4,
                markeredgecolor="white",
                markeredgewidth=0.4,
            )
        axis.set_xticks(batch, [str(b) for b in batch])
        axis.set_xlim(0.84, batch[-1] * 1.19)
        axis.set_ylim(bottom=0)
        axis.set_xlabel("Stations per parallel batch")
        axis.set_ylabel("Station-days per second")
        axis.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        axis.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.99))
    return fig, list(axes)


def errors(plt, ids, curves, gains, reference, mode):
    import matplotlib.ticker as ticker

    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 153 / 25.4))
    fig.subplots_adjust(left=0.106, right=0.977, bottom=0.11, top=0.815, wspace=0.35, hspace=0.58)
    years = np.arange(1961, 2011)
    styles = [
        (BLUE, "--", "M96 · pretraining"),
        (ORANGE, "--", "Attention · pretraining"),
        (BLUE, "-", "M96 · coupled"),
        (ORANGE, "-", "Attention · coupled"),
    ]
    for j, stock in enumerate(("AGB", "BGB")):
        top, bottom = axes[:, j]
        style(top, "ab"[j], stock + " stock at year-end")
        for name, (c, ls, label) in zip(ENDPOINTS, styles, strict=True):
            top.plot(years, curves[name][:, j], label=label, lw=1.25, ls=ls, color=c)
        top.set_xticks([1961, 1970, 1980, 1990, 2000, 2010])
        top.set_xlim(1960, 2011)
        top.set_ylim(bottom=0)
        top.set_xlabel("Year")
        top.set_ylabel("Mean absolute error (Mg ha⁻¹)")
        style(bottom, "cd"[j], stock + " gain from 1995 to 2010")
        x, y = gains["m96-J"][:, j], gains["intraday-J"][:, j]
        limit = max(x.max(), y.max()) * 1.07
        verify(limit > 0, "zero range")
        bottom.plot([0, limit], [0, limit], lw=0.9, color="#697480", ls="--", zorder=1)
        bottom.scatter(x, y, s=16, color=GPU, edgecolors="white", linewidths=0.35, alpha=0.85, zorder=2)
        bottom.set_xlim(-0.025 * limit, limit)
        bottom.set_ylim(-0.025 * limit, limit)
        bottom.set_xlabel("M96 absolute error (Mg ha⁻¹)")
        bottom.set_ylabel("Attention absolute error (Mg ha⁻¹)")
        for ax in (bottom.xaxis, bottom.yaxis, top.yaxis):
            ax.set_major_locator(ticker.MaxNLocator(nbins=5))
    teacher = "Compact" if reference == "compact" else "Full JAX"
    fig.text(
        0.51,
        0.966,
        f"{teacher} reference   /   {mode} run   /   {len(ids)} matched development stations",
        ha="center",
        fontsize=8,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        columnspacing=1.25,
    )
    return fig, list(axes.flat)


def save(fig, axes, folder, name):
    import matplotlib.pyplot as plt
    from audit_panel_alignment import require_matplotlib_panel_alignment

    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=list("abcd"[: len(axes)]),
        json_out=folder / (name + ".alignment.json"),
        overlay_svg=folder / (name + ".overlay.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(folder / (name + ".svg"))
    fig.savefig(folder / (name + ".pdf"))
    fig.savefig(folder / (name + ".png"), dpi=300)
    fig.savefig(folder / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(name, flush=True)


def run(a):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    base = a.root / spec.OUT
    report, pin = store.sealed(base / "tables", a.summary)
    verify(report["protocol"] == spec.PROTOCOL, "registration")
    annual = table(base / "tables", "annual", report["tables"]["annual"])
    speed = table(base / "tables", "speed", report["tables"]["speed"])
    station = table(base / "scores", "stations", report["score"]["tables"]["stations"])
    dest = a.output
    dest.mkdir(parents=True)
    groups = {}
    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    ):
        save(*performance(plt, speed), dest, "throughput")
        for ref in ("compact", "native"):
            ids, curves, gains = matched(annual, station, ref, "strict")
            groups[ref] = ids
            save(*errors(plt, ids, curves, gains, ref, "strict"), dest, ref)
    files = {x.name: spec.digest(x) for x in sorted(dest.iterdir())}
    print(store.seal(dest, dict(summary=pin, common=groups, files=files, source=spec.source("forge_figure"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--summary", required=True)
    run(p.parse_args())
