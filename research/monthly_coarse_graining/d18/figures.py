"""D18 validation summaries. Only reads derived TSV, no model or validation shard access."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from audit_panel_alignment import require_matplotlib_panel_alignment
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..d17.split import require

INK = "#202D38"
SLATE = "#455968"
BLUE = "#17699C"
OCHRE = "#B95116"
PALE = "#D9E1E6"
EPOCH = 6
FONT = "Microsoft YaHei"


def setup():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT, "Arial", "DejaVu Sans"],
            "svg.fonttype": "none",
            "svg.hashsalt": "d18-diagnostic",
            "pdf.fonttype": 42,
            "font.size": 7.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": SLATE,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.unicode_minus": False,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.solid_capstyle": "round",
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
        }
    )


def table(root, name):
    d = pd.read_csv(root / (name + ".tsv"), sep="\t", float_precision="round_trip")
    return d[d.epoch == EPOCH].copy()


def title(fig, heading, note):
    fig.text(0.035, 0.961, heading, weight="bold", fontsize=11, ha="left", va="top")
    fig.text(0.035, 0.904, note, fontsize=7.7, color=SLATE, ha="left", va="top")


def key(fig, teacher=False):
    handles = []
    if teacher:
        handles.append(Line2D([], [], color=INK, lw=1.7, label="Compact 参照"))
    handles.extend(
        (
            Line2D([], [], color=BLUE, lw=1.55, ls="--" if teacher else "-", label="连续运行 50 年"),
            Line2D(
                [],
                [],
                color=OCHRE,
                marker="o",
                lw=0,
                markerfacecolor="white",
                mew=1.15,
                ms=4,
                label="每五年恢复初态（仅标窗末）",
            ),
        )
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        ncols=len(handles),
        bbox_to_anchor=(0.029, 0.865),
        handletextpad=0.65,
        columnspacing=1.6,
        borderaxespad=0,
    )


def panel(ax, letter, caption, x=-0.117):
    ax.text(x, 1.074, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.2, va="bottom")
    ax.text(0, 1.074, caption, transform=ax.transAxes, weight="bold", fontsize=8.4, va="bottom")
    ax.tick_params(length=2.5, width=0.6, pad=3)
    ax.grid(axis="y", color=PALE, lw=0.5)


def save(fig, out, name):
    qa = out / "qa"
    qa.mkdir(exist_ok=True)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=qa / (name + ".layout.json"),
        overlay_svg=qa / (name + ".layout.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
        require_panel_labels=True,
    )
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / (name + ".svg"), metadata={"Date": None})
    fig.savefig(out / (name + ".png"), dpi=600)
    fig.savefig(out / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def trend(path, out):
    part = table(path, "partition")
    years = table(path, "by_year")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.35))
    fig.subplots_adjust(left=0.091, right=0.964, wspace=0.236, top=0.737, bottom=0.134, hspace=0.55)
    title(
        fig,
        "早期误差逐渐放大，后期五年内的增长也受影响",
        "D17-C 第 6 轮   /   67 个验证站   /   相对 Compact 的平均绝对误差，单位为吨干物质每公顷",
    )
    key(fig)
    for j, (k, zh) in enumerate((("AGB", "地上"), ("BGB", "地下"))):
        tab = part[part.pool == k].sort_values("window")
        t = years[(years.pool == k) & (years.arm == "A")].sort_values("year")
        require(len(t) == 50 and len(tab) == 10 and (tab.n == 67).all(), "missing points")
        for i, ax in enumerate(axes[:, j]):
            caption = zh + ("生物量，年末存量" if not i else "生物量，五年净增")
            panel(ax, "abcd"[i * 2 + j], caption)
            tx = tab.window + 4
            if i == 0:
                ax.plot(t.year, t.mae, color=BLUE, lw=1.5)
                b = tab.end_abs_B
            else:
                ax.plot(tx, tab.abs_change_error_A, color=BLUE, marker=".", ms=4.4, lw=1.45)
                b = tab.abs_change_error_B
            ax.plot(tx, b, ls="none", marker="o", ms=4, mew=1.1, mfc="white", color=OCHRE, zorder=4)
            ax.set_xlim(1960, 2012)
            ax.set_xticks([1961, 1970, 1980, 1990, 2000, 2010] if i == 0 else [1965, 1980, 1995, 2010])
            ax.set_ylim(0, [(22, 8.6), (7.3, 2.6)][i][j])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.text(
        0.035,
        0.041,
        "五年净增用各段末值减各自段初值。首段起点相同，其余九段恢复全部可用教师状态。",
        fontsize=7.4,
        color=SLATE,
    )
    save(fig, out, "paired")


def cases(path, out):
    data = table(path, "annual")
    examples = (
        ("097.0-101.0", "增长偏低"),
        ("117.0-107.0", "增长偏低"),
        ("115.0-109.0", "增长偏低"),
        ("261.0-097.0", "增长过早"),
        ("325.0-103.0", "后期接近"),
        ("309.0-089.0", "后期接近"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.25))
    fig.subplots_adjust(left=0.084, right=0.969, wspace=0.333, top=0.735, bottom=0.137, hspace=0.54)
    title(
        fig,
        "五年内接近参照的站点，连续推演时仍可能错过快速增长期",
        "D17-C 第 6 轮   /   六个事先指定的验证站   /   年末地上生物量，单位为吨干物质每公顷",
    )
    key(fig, teacher=True)
    for i, (ax, (site, caption)) in enumerate(zip(axes.flat, examples, strict=True)):
        d = data[data.site == site]
        a = d[d.arm == "A"].sort_values("year")
        b = d[(d.arm == "B") & (d.year == d.window + 4)].sort_values("year")
        require(len(a) == 50 and len(b) == 10, "wrong case membership")
        panel(ax, "abcdef"[i], site.replace(".0", "") + "   " + caption, -0.183)
        ax.plot(a.year, a.teacher_AGB, color=INK, lw=1.65)
        ax.plot(a.year, a.model_AGB, color=BLUE, lw=1.45, ls="--")
        ax.plot(b.year, b.model_AGB, color=OCHRE, marker="o", ls="none", ms=3.5, mew=0.95, mfc="white", zorder=4)
        ax.set_xlim(1960, 2012)
        ax.set_xticks([1961, 1980, 2000, 2010])
        ax.set_ylim(0, [90, 90, 90, 220, 55, 220][i])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    fig.text(
        0.035,
        0.039,
        "橙圈各自独立，不能跨窗相减。各图纵轴范围有别。115 站在部分后续轮次恢复增长。",
        fontsize=7.4,
        color=SLATE,
    )
    save(fig, out, "stations")


def skill(path, out):
    names = {
        "qsurf": "地表比湿",
        "root_temp": "根区土温",
        "temperature_pooled": "土温剖面",
        "moisture_pooled": "土壤含水量",
        "roots_pooled": "分层根权",
        "uptake_pooled": "分层供水权重",
        "supply": "光合供水系数",
        "transpiration": "蒸腾",
        "bare": "裸土蒸发",
        "wet": "冠层截留蒸发",
        "drainage": "排水",
        "runoff": "径流",
        "LAI": "叶面积指数",
        "GPP": "总初级生产力",
        "NPP": "净初级生产力",
        "maint": "维持呼吸",
        "resp_growth": "生长呼吸",
    }
    d = table(path, "dynamics").set_index(["arm", "variable"])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 5.86))
    fig.subplots_adjust(left=0.153, right=0.966, top=0.746, bottom=0.167, wspace=0.505)
    title(
        fig,
        "土壤含水量的整体拟合较好，站内的逐日变化仍难预测",
        "D17-C 第 6 轮   /   67 个验证站   /   同一预测误差改用两种参照均值衡量，分数越高越好",
    )
    handles = [
        Line2D([], [], ls="none", marker=m, color=c, mew=1.1, ms=4, mfc=f, label=s)
        for m, c, f, s in (("s", BLUE, BLUE, "连续运行 50 年"), ("o", OCHRE, "white", "每五年恢复初态"))
    ]
    fig.legend(
        handles=handles, loc="upper left", ncols=2, bbox_to_anchor=(0.029, 0.865), borderaxespad=0, columnspacing=1.5
    )
    for i, (field, caption) in enumerate(
        (("pooled_R2", "全体验证站共用均值"), ("within_skill", "各站、各土层分别取均值"))
    ):
        ax = axes[i]
        panel(ax, "ab"[i], caption, -0.285)
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        y = np.arange(len(names))
        ax.set_yticks(y, list(names.values()))
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_ylim(len(y) - 0.35, -0.65)
        ax.set_xlim(-0.65, 1.065)
        ax.set_xticks([-0.5, 0, 0.5, 1])
        ax.axvline(0, lw=0.8, color=SLATE, zorder=1)
        ax.grid(axis="x", color=PALE, lw=0.5)
        for k in (3.5, 6.5, 11.5):
            ax.axhline(k, lw=0.5, color=PALE, zorder=0)
        a, b = [d.loc[h].loc[list(names), field].to_numpy() for h in "AB"]
        require(np.isfinite([a, b]).all() and min(*a, *b) > -0.65 and max(*a, *b) < 1.065, "off-scale data")
        # Keep the two symbols separately legible even when their scores coincide.
        for row, x1, x2 in zip(y, a, b, strict=True):
            ax.plot([x1, x2], [row - 0.18, row + 0.18], lw=1.0, color="#A9B8C1")
        ax.scatter(a, y - 0.18, marker="s", s=16, color=BLUE, linewidths=0, zorder=3)
        ax.scatter(b, y + 0.18, marker="o", s=19, facecolors="white", edgecolors=OCHRE, lw=0.95, zorder=4)
    fig.text(
        0.035,
        0.072,
        "分数为 1 减去预测平方误差与均值基准平方误差之比。负值表示误差大于直接使用相应均值。",
        fontsize=7.4,
        color=SLATE,
    )
    fig.text(
        0.035,
        0.036,
        "两图使用相同的逐日预测，均未扣除模型偏差。剖面各层等权，分层供水权重为日末状态。",
        fontsize=7.4,
        color=SLATE,
    )
    save(fig, out, "process")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("tables", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    setup()
    args.output.mkdir(parents=True, exist_ok=False)
    for plot in (trend, cases, skill):
        plot(args.tables, args.output)


if __name__ == "__main__":
    main()
