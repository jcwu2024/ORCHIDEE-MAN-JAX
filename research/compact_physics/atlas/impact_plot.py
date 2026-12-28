"""Visualize the two requested annual contrasts using only the paired, sealed delivery."""

import os
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from . import delivery, source

SITES = ("247.0-113.0", "273.0-101.0")


def draw(path, rows, font):
    # No figure dependencies at station runtime or during source validation.
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    prop = font_manager.FontProperties(fname=font)
    family = prop.get_name()
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "font.size": 11})
    ink = "#142b3b"
    light = "#466171"
    colors = ("#00736c", "#ab4522")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), facecolor="white", sharex=True)
    fig.subplots_adjust(left=0.092, right=0.97, top=0.792, bottom=0.156, hspace=0.53, wspace=0.22)
    fig.text(0.041, 0.935, "两站的年末库存与年度净增差异", fontsize=20, weight="bold", color=ink)
    fig.text(
        0.042, 0.88, "统一 Compact 减完整 JAX    ·    1961–2010 年原参数    ·    Mg 干物质/ha", fontsize=12, color=light
    )
    lines = []
    for j, site in enumerate(SITES):
        station = [r for r in rows if r["site"] == site]
        years = np.array([int(r["year"]) for r in station])
        np.testing.assert_array_equal(years, np.arange(1961, 2011))
        for k, (key, title) in enumerate((("_difference", "年末库存"), ("_increment_difference", "年度净增"))):
            ax = axes[j, k]
            ax.axhline(0, color="#738d99", lw=0.86, zorder=1)
            ax.axvline(1995, color="#9baeb9", lw=1.0, ls=(0, (2, 3)), zorder=1)
            for n, field in enumerate(("agb", "bgb")):
                y = np.array([float(r[field + key]) for r in station])
                verify(np.isfinite(y).all(), "nonfinite annual series")
                style = "-" if n == 0 else (0, (4, 2))
                ax.plot(years, y, color=colors[n], lw=2.05, ls=style, zorder=3)
                ax.scatter([2010], [y[-1]], color=colors[n], s=24, zorder=4)
                if j == k == 0:
                    lines.append(Line2D([], [], color=colors[n], ls=style, lw=2.4))
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#becdd3")
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="y", color="#e3eaec", linewidth=0.78)
            ax.set_axisbelow(True)
            ax.tick_params(colors=light, axis="both", labelbottom=True, length=0, pad=6, labelsize=10)
            ax.set_xticks([1961, 1970, 1980, 1990, 1995, 2000, 2010])
            ax.set_xlim(1960, 2011)
            ax.margins(y=0.125)
            ax.set_title(f"{site}    {title}差值", loc="left", pad=13, fontsize=13, color=ink, weight="bold")
    fig.legend(
        lines,
        ["地上 AGB", "地下 BGB"],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.96),
        frameon=False,
        ncol=2,
        labelcolor=ink,
    )
    fig.text(
        0.042,
        0.054,
        "两站均未通过原一致性检验。净增按各自相邻年末计算，首年起点为零。竖虚线标出 1995 年，四图纵轴范围各异。",
        fontsize=10.3,
        color=light,
    )
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def run(args, record):
    name, pin = args.candidate
    verify(re.fullmatch(r"delivery-\d{2}", name), "delivery")
    base = args.root / source.OUT / name
    r = store.sealed(base, pin)[0]
    verify(r["snapshot"] == source.PIN and r["physics"] == source.PHYSICS, "delivery identity")
    rows = delivery.data(base / "annual.tsv", r["tables"]["annual"]["sha256"])
    verify({x["site"] for x in rows if x["selected"] == "full_jax"} >= set(SITES), "display is for rejected pairs")
    font = Path(os.environ["WINDIR"]) / "Fonts" / "msyh.ttc"
    folder = args.cache.parent / "figure-cache"
    folder.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(folder)
    f = args.output / "annual.png"
    draw(f, rows, font)
    import matplotlib
    from PIL import Image

    with Image.open(f) as img:
        size = list(img.size)
        img.verify()
    record.update(
        proof=args.candidate,
        sites=list(SITES),
        table=r["tables"]["annual"]["sha256"],
        image=sha(f.read_bytes()),
        pixels=size,
        matplotlib=matplotlib.__version__,
        font=sha(font.read_bytes()),
        diagnostic=True,
    )
    print(record["pixels"], record["image"])


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
