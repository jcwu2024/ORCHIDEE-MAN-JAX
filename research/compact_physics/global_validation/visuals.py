"""Three aligned geographic views of the study population; no interpolation or area weighting."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

GRID = "fc4f9e594d6411615c8240f078288c0eedde7947f2a8d38e7f19d28ef4793684"
NEUTRAL = "#98A7B4"
BLUE = "#1B658C"
WARM = "#BD4829"
PLUM = "#6A4B8A"
INK = "#17364C"
GREY = "#506579"
MARKS = [
    [
        ("ran", "双程完成", BLUE, "o"),
        ("weather", "入口超域", PLUM, "s"),
        ("soil", "土温下限", "#D8831E", "^"),
        ("ice", "年界冰", "#17786C", "v"),
        ("leaf", "叶碳下限", WARM, "D"),
        ("water", "土壤水量超限", "#652827", "P"),
        ("other", "其他退出", GREY, "X"),
        ("pending", "待核", NEUTRAL, "o"),
    ],
    [("pass", "年均通过", BLUE, "o"), ("miss", "年均超限", WARM, "s"), ("na", "无全期结论", NEUTRAL, "o")],
    [
        ("strict", "严格通过", BLUE, "o"),
        ("D7", "仅过 D7", "#A26312", "^"),
        ("miss", "分离", WARM, "s"),
        ("input", "驱动异", "#007160", "P"),
        ("partial", "仅六列", PLUM, "D"),
        ("na", "未能配对", NEUTRAL, "o"),
    ],
]


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(str(path))
    return data


def groups(r):
    st = r["status"]
    reason = r["first_reason"]
    if st == "completed":
        a = "ran"
    elif st == "forcing_excluded":
        a = "weather"
    elif reason == "soil_at_or_below_zero":
        a = "soil"
    elif reason == "icy_year_boundary":
        a = "ice"
    elif reason == "soil_balance":
        a = "water"
    elif reason == "leaf_floor":
        a = "leaf"
    elif st in ("not_started", "started_no_terminal", "sealed_awaiting_checks"):
        a = "pending"
    else:
        a = "other"
    b = {"True": "pass", "False": "miss", "": "na"}[r["paper_annual"]]
    c = {
        "strict": "strict",
        "D7_only": "D7",
        "partial_pair": "partial",
        "D7_biomass_only": "miss",
        "divergence": "miss",
        "no_current_full": "na",
        "": "na",
    }[r["pairs"]]
    if r.get("needs_driver_resolution") == "True":
        if c not in ("strict", "D7", "miss"):
            raise ValueError("not a paired decision")
        c = "input"
    if (a == "ran") != (b != "na") or (a != "ran" and c != "na"):
        raise ValueError("wrong annual comparison range")
    return a, b, c


def load(batch, summary):
    info = json.loads((summary / "summary.json").read_bytes())
    ledger = checked(summary / "stations-669.tsv", info["files"]["stations-669.tsv"])
    rows = list(csv.DictReader(ledger.decode().splitlines(), delimiter="\t"))
    with np.load(io.BytesIO(checked(batch / "review/grid-1961.npz", GRID)), allow_pickle=False) as g:
        land = (g["contfrac"] > 0) & (g["contfrac"] <= 1)
        ys, xs = np.mgrid[89:-91:-2, -179:181:2]
        np.testing.assert_array_equal(xs, g["nav_lon"])
        np.testing.assert_array_equal(ys, g["nav_lat"])
    x, y = np.array([(int(r["longitude"]), int(r["latitude"])) for r in rows]).T
    if (
        len(set(zip(x, y, strict=True))) != len(rows)
        or len(rows) != 669
        or not land[(89 - y) // 2, (x + 179) // 2].all()
    ):
        raise ValueError("physical coordinates")
    category = np.array([groups(row) for row in rows]).T
    a, b, c = [Counter(v.tolist()) for v in category]
    stats = info["decisions"]
    if (
        a["ran"] != stats["paper_compared"]
        or a["soil"] != stats["counts"]["stop_soil"]
        or a["ice"] != stats["counts"]["stop_year_ice"]
        or a["water"] != stats["exits"].get("soil_balance", 0)
        or b["pass"] != stats["paper_pass"]
        or c["strict"] != stats["counts"]["strict"]
        or c["input"] != stats["counts"]["mismatched_input"]
        or (c["strict"] + c["D7"] + c["miss"] + c["input"] != stats["full_strict_compared"])
    ):
        raise ValueError("gate values")
    return info, land, x, y, category


def plot(batch, summary, destination, audit_scripts):
    sys.path.insert(0, str(audit_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    info, land, x, y, cat = load(batch, summary)
    destination.mkdir(exist_ok=False)
    font = "Microsoft YaHei"
    font_manager.findfont(font, fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font, "Arial", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "text.color": INK,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "axes.labelcolor": GREY,
            "axes.edgecolor": "#9DADB8",
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.unicode_minus": False,
            "svg.hashsalt": "paper-669",
        }
    )
    size_in = np.array([183.0, 182.0]) / 25.4
    fig, axes = plt.subplots(3, 1, figsize=size_in)
    np.testing.assert_allclose(fig.get_size_inches() * 25.4, [183, 182], atol=1.0e-7, rtol=0)
    fig.subplots_adjust(left=0.064, right=0.984, top=0.862, bottom=0.081, hspace=0.397)
    count = info["decisions"]
    hero = "统一 Compact 的验证范围" if info["final"] else "统一 Compact 的验证进度"
    fig.text(0.026, 0.954, hero, fontsize=12, weight="bold", ha="left", va="center")
    fig.text(
        0.982,
        0.954,
        "669 个红树林格点    /    1961–2010    /    原校准参数",
        fontsize=7.4,
        color=GREY,
        ha="right",
        va="center",
    )
    combined = (count["paper_compared"], count["paper_pass"], count["counts"]["strict"])
    denominators = (669, count["paper_compared"], count["counts"]["n_same_input"])
    if denominators[2] + count["counts"]["mismatched_input"] != count["full_strict_compared"]:
        raise ValueError("input and reference denominators")
    captions = ("物理适用范围", "论文 Fortran 年均序列", "完整 JAX 配对")
    boundaries = []
    for i, ax in enumerate(axes):
        ax.imshow(
            land.astype(float),
            extent=(-180, 180, -90, 90),
            origin="upper",
            interpolation="nearest",
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap=ListedColormap(["#FFFFFF", "#E7ECEF"]),
            rasterized=True,
            zorder=0,
        )
        ax.set_xlim(-180.5, 180.5)
        ax.set_ylim(-42, 38)
        ax.set_yticks([-30, 0, 30], ["30°S", "0°", "30°N"])
        ax.set_xticks([-150, -90, -30, 30, 90, 150], ["150°W", "90°W", "30°W", "30°E", "90°E", "150°E"])
        ax.tick_params(axis="both", length=2.1, width=0.55, pad=2.8, labelsize=6.4)
        ax.axhline(0, color="#BCCBD3", lw=0.5, zorder=1, dashes=(2, 2))
        ax.text(
            -0.048,
            1.143,
            "abc"[i],
            transform=ax.transAxes,
            fontfamily="Arial",
            weight="bold",
            fontsize=9,
            ha="left",
            va="center",
        )
        header = captions[i] + "    " + str(combined[i]) + " / " + str(denominators[i])
        title = ax.text(0, 1.143, header, transform=ax.transAxes, fontsize=7.7, weight="bold", ha="left", va="center")
        handles = []
        total = 0
        for tag, name, color, marker in MARKS[i]:
            sel = cat[i] == tag
            n = int(sel.sum())
            if not n:
                continue
            total += n
            quiet = color == NEUTRAL
            ax.scatter(
                x[sel],
                y[sel],
                marker=marker,
                color=color,
                edgecolors="none",
                linewidths=0,
                s=2.22 if quiet else (4.35 if color == BLUE else (5.3 if marker == "^" else 4.0)),
                zorder=2 if quiet else 3,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    color=color,
                    marker=marker,
                    linestyle="none",
                    markeredgewidth=0,
                    markersize=4.4,
                    label=f"{name} {n}",
                )
            )
        if total != 669:
            raise ValueError("missing station")
        legend = ax.legend(
            handles=handles,
            loc="center right",
            bbox_to_anchor=(1, 1.143),
            ncol=len(handles),
            fontsize=6.5,
            handlelength=0.9,
            handletextpad=0.34,
            columnspacing=1.1,
            borderpad=0,
            borderaxespad=0,
        )
        boundaries.append((title, legend))
    fig.text(
        0.026,
        0.016,
        f"配对分母限历年首日驱动相符的十列站，另 {count['counts']['mismatched_input']} 站驱动待核。"
        "灰点缺少该项结论。按站计数，未作面积加权。",
        fontsize=6.7,
        color=GREY,
        ha="left",
        va="center",
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for title, legend in boundaries:
        if title.get_window_extent(renderer).x1 + 6 * fig.dpi / 72 >= legend.get_window_extent(renderer).x0:
            raise ValueError("legend margin")
    qa = require_matplotlib_panel_alignment(
        fig,
        json_out=destination / "alignment.json",
        overlay_svg=destination / "geometry.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(destination / "coverage.pdf", dpi=600, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(destination / "coverage.svg", dpi=600, metadata={"Date": None})
    fig.savefig(destination / "coverage.png", dpi=600)
    plt.close(fig)
    stats = dict(
        source=info["files"]["stations-669.tsv"],
        grid=GRID,
        final=info["final"],
        sites=669,
        resolution_deg=2,
        area_weighting=False,
        panels=[dict(Counter(v.tolist())) for v in cat],
        matplotlib=mpl.__version__,
        printed_mm=[183, 182],
        totals=list(zip(combined, denominators, strict=True)),
        alignment=qa["verdict"],
    )
    (destination / "figure.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("batch", "summary", "destination", "audit_scripts"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    plot(a.batch, a.summary, a.destination, a.audit_scripts)
