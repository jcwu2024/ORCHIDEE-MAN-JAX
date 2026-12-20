"""Common publication-size rendering for the two round-one descriptive figures."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont

INK = "#203041"
BLUE = "#21629C"
ORANGE = "#C75326"
TEAL = "#08796C"
MUTED = "#536677"
VIOLET = "#735393"


def canvas(height_mm):
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "DengXian", "Source Han Sans SC", "SimHei"):
        try:
            findfont(FontProperties(family=family), fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("This Chinese-language figure needs a Chinese sans-serif font")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family, "Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "legend.frameon": False,
            "legend.fontsize": 7.4,
            "legend.handlelength": 2.3,
            "legend.handletextpad": 0.6,
            "legend.columnspacing": 1.4,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "orchidee-man-scaling-1",
            "savefig.facecolor": "white",
        }
    )
    return plt.figure(figsize=(183 / 25.4, height_mm / 25.4), dpi=300)


def panel(ax, tag, text):
    ax.text(0, 1.07, tag, ha="left", va="bottom", transform=ax.transAxes, fontsize=9.4, weight="bold")
    ax.annotate(
        text,
        xy=(0, 1.07),
        xycoords=ax.transAxes,
        xytext=(12, 0),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.3,
        weight="bold",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DAE1E7", linewidth=0.44)


def export(fig, base: Path, *, audit):
    """Supply the external panel-alignment script on PYTHONPATH for the audited release."""
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, json_out=base.with_suffix(".alignment.json"))
    fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(base.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(base.with_suffix(".png"), dpi=600)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
