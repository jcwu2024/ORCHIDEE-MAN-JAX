"""D12 quantitative figures from sealed, already-scored tables. All fixed stages, one seed.

Test whether successive long epochs lower same-station biomass error without
losing development coverage. Two paired controls separate training decisions,
and leave-one-station-out ranges show sensitivity, not statistical uncertainty.
"""

import argparse
import json
import math
from pathlib import Path

from . import forge_pool as pool
from . import succession_release as release
from .delivery_capture import verify

STYLES = {"m96": ("#12658B", "o", "M96"), "intraday": ("#B24F18", "D", "日内注意力")}
GATES = {"strict": "严格入口", "signed": "允许微负日 GPP"}
STAGES = ("J", "F1", "F2", "F3")
REFS = {"compact": "Compact", "native": "完整 JAX"}
METRICS = {
    "mae_AGB": "地上存量",
    "mae_BGB": "地下存量",
    "late_net_abs_AGB": "地上后期净增",
    "late_net_abs_BGB": "地下后期净增",
}
PAIRS = (("F1", "F3", "多训两轮"), ("S", "F1", "延长窗口"), ("B", "F1", "加入短训"))
DARK = "#173348"
QUIET = "#475F70"


def points(score, records, gate):
    rows = [r for r in records["metrics"] if r["mode"] == gate and r["scope"] == "curve"]
    fit = {r["model"]: r for r in records["training"]}
    curve = {}
    for ref in REFS:
        panel = score["panels"][f"curve/{ref}/{gate}"]
        v = {r["model"]: r for r in rows if r["reference"] == ref}
        n = len(panel["common"])
        verify(
            n > 0
            and len(v) == 8
            and set(v) == set(panel["names"])
            and all(int(r["total"]) == 68 and int(r["common"]) == n for r in v.values()),
            "fixed panel",
        )
        values = {}
        for arm in STYLES:
            line = [arm + "-" + stage for stage in STAGES]
            values[arm] = dict(
                loss=[float(fit[x]["loss"]) for x in line[1:]],
                effective=[int(fit[x]["stations"]) for x in line[1:]],
                success=[int(v[x]["success"]) for x in line],
                **{key: [float(v[x][key]) for x in line] for key in METRICS},
            )
        curve[ref] = dict(n=n, values=values)
    contrasts = {}
    index = {
        (r["reference"], r["before"], r["after"], r["metric"]): r
        for r in records["changes"]
        if r["mode"] == gate and r["scope"] == "pair"
    }
    for ref in REFS:
        comparisons = []
        for old, new, _ in PAIRS:
            for metric in METRICS:
                pair = {}
                for arm in STYLES:
                    k = ref, arm + "-" + old, arm + "-" + new, metric
                    r = index[k]
                    verify(
                        int(r["common"]) == len(score["panels"][f"pair/{k[1]}_to_{k[2]}/{ref}/{gate}"]["common"]) > 1,
                        "paired sensitivity",
                    )
                    x, lo, hi = map(float, (r["delta"], r["drop_min_delta"], r["drop_max_delta"]))
                    verify(math.isfinite(x) and lo - 1e-9 <= x <= hi + 1e-9, "leave-one-out range")
                    pair[arm] = dict(delta=x, low=lo, high=hi, improved=int(r["improved"]), n=int(r["common"]))
                comparisons.append(pair)
        contrasts[ref] = comparisons
    return dict(curve=curve, contrasts=contrasts)


def style():
    import matplotlib as mpl
    from matplotlib import font_manager

    font_manager.findfont("Microsoft YaHei", fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
            "font.size": 7.4,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": DARK,
            "axes.labelcolor": QUIET,
            "axes.edgecolor": "#95A8B3",
            "axes.linewidth": 0.55,
            "axes.spines.left": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": QUIET,
            "ytick.color": QUIET,
            "xtick.major.size": 2,
            "ytick.major.size": 0,
            "axes.unicode_minus": True,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )


def save(fig, base):
    import matplotlib.pyplot as plt
    from audit_panel_alignment import require_matplotlib_panel_alignment

    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)


def heading(fig, gate, title, subtitle, *, trend=False):
    from matplotlib.lines import Line2D

    fig.text(0.029, 0.954, title, fontsize=11, weight="bold", va="center")
    fig.text(0.971, 0.954, GATES[gate], ha="right", va="center", fontsize=8, color=QUIET)
    fig.text(0.029, 0.902, subtitle, fontsize=7.5, color=QUIET, va="center")
    handles = [
        Line2D(
            [],
            [],
            label=label,
            color=color,
            marker=marker,
            markersize=4.2,
            lw=1.1,
            markeredgewidth=0,
            linestyle="--" if trend and marker == "D" else "-",
        )
        for color, marker, label in STYLES.values()
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.978, 0.902),
        ncol=2,
        handlelength=1.4,
        handletextpad=0.6,
        columnspacing=1.3,
        fontsize=7.5,
    )


def curves(out, gate, ref, curve):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter

    fig, axes = plt.subplots(3, 2, figsize=(183 / 25.4, 170 / 25.4))
    fig.subplots_adjust(left=0.1, right=0.96, bottom=0.17, top=0.80, wspace=0.27, hspace=0.68)
    heading(
        fig,
        gate,
        "继续训练，开发站的生物量误差还会下降吗？",
        f"{REFS[ref]} 参照    |    两个网络、四个阶段均可比的 {curve['n']} 站    |    1961–2010 年",
        trend=True,
    )
    labels = (
        "联合训练损失",
        "开发站运行成功率",
        "地上存量误差",
        "地下存量误差",
        "地上后 15 年净增误差",
        "地下后 15 年净增误差",
    )
    for i, (ax, key, title) in enumerate(zip(axes.flat, ("loss", "success", *METRICS), labels, strict=True)):
        ax.text(-0.14, 1.15, chr(97 + i), transform=ax.transAxes, va="center", weight="bold", fontsize=9.5)
        ax.text(0, 1.15, title, transform=ax.transAxes, va="center", weight="bold", fontsize=8.3)
        phase = STAGES[1:] if key == "loss" else STAGES
        xx = list(range(len(phase)))
        ax.set_xticks(xx, phase)
        ax.set_xlim(-0.18, len(xx) - 0.82)
        for arm, (color, marker, _) in STYLES.items():
            seq = curve["values"][arm][key]
            if key == "success":
                seq = [v / 68 for v in seq]
            ax.plot(
                xx,
                seq,
                marker=marker,
                lw=1.28,
                linestyle="-" if arm == "m96" else "--",
                markersize=4.7 if arm == "m96" else 3.9,
                markeredgewidth=0.45,
                markeredgecolor="white",
                color=color,
            )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(axis="y", lw=0.45, color="#DDE5EA")
        ax.margins(y=0.18)
        if key == "success":
            # Keep both gates on the same scale. Integer labels require whole percentage steps.
            rates = [v / 68 for r in curve["values"].values() for v in r["success"]]
            ax.set_ylim(min(0.868, min(rates) - 0.01), max(0.972, max(rates) + 0.01))
            ax.yaxis.set_major_locator(MultipleLocator(0.02))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    use = [" / ".join(map(str, curve["values"][a]["effective"])) for a in STYLES]
    fig.text(
        0.029,
        0.103,
        "J 为两年联合训练末步，F1–F3 为随后三轮 50 年训练。每轮洗牌，363 个站各有一次更新机会。",
        color=QUIET,
        fontsize=7.2,
    )
    fig.text(
        0.029,
        0.065,
        f"a 仅计成功更新站，M96 各轮 {use[0]} 站，注意力 {use[1]} 站。b 始终按 68 个开发站计。",
        color=QUIET,
        fontsize=7.2,
    )
    fig.text(
        0.029,
        0.027,
        "c–f 为同站平均绝对误差（吨干物质/公顷）。存量取 50 个年末，后期净增取 2010 与 1995 年末之差。单种子。",
        color=QUIET,
        fontsize=7.2,
    )
    save(fig, out / f"{gate}-{ref}")


def contrasts(out, gate, points_by_ref, limits):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 161 / 25.4))
    fig.subplots_adjust(left=0.226, right=0.88, top=0.799, bottom=0.217, wspace=0.54)
    heading(
        fig,
        gate,
        "训练方案的收益是否依赖个别开发站？",
        "点为同站平均绝对误差的变化，横线为每次去掉一站后的范围。负值表示改善。",
    )
    for j, (ax, (ref, rows)) in enumerate(zip(axes, points_by_ref.items(), strict=True)):
        ax.set_ylim(12.12, -0.96)
        ax.set_xlim(limits)
        ax.axvline(0, color="#8B9FA9", lw=0.8, ls=(0, (2, 2)))
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.text(-0.05, 1.095, "ab"[j], transform=ax.transAxes, va="center", fontsize=9.5, weight="bold")
        ax.text(0.06, 1.095, REFS[ref], transform=ax.transAxes, va="center", fontsize=8.4, weight="bold")
        ax.text(
            1.217, 1.095, "改善站 / 配对站", transform=ax.transAxes, va="center", fontsize=7, color=QUIET, ha="center"
        )
        trans = ax.get_yaxis_transform()
        for b, (old, new, title) in enumerate(PAIRS):
            if j == 0:
                ax.text(-0.79, b * 4 + 1.26, title, transform=trans, fontsize=7.6, weight="bold", va="center")
                ax.text(-0.79, b * 4 + 1.83, old + " → " + new, transform=trans, color=QUIET, fontsize=7, va="center")
            if b:
                ax.plot(
                    [-0.8 if j == 0 else -0.04, 1.39],
                    [b * 4 - 0.5] * 2,
                    color="#D2DDE4",
                    transform=trans,
                    clip_on=False,
                    lw=0.5,
                )
        for i, row in enumerate(rows):
            if j == 0:
                ax.text(
                    -0.053, i, list(METRICS.values())[i % 4], transform=trans, ha="right", va="center", fontsize=7.1
                )
            for offset, (arm, (color, marker, _)) in zip((-0.17, 0.17), STYLES.items(), strict=True):
                r = row[arm]
                y = i + offset
                ax.plot([r["low"], r["high"]], [y, y], color=color, lw=1.15, solid_capstyle="round")
                ax.plot(r["delta"], y, color=color, marker=marker, markersize=4, markeredgewidth=0)
                ax.text(
                    1.217,
                    y,
                    f"{r['improved']} / {r['n']}",
                    transform=trans,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=6.35,
                )
    fig.text(0.54, 0.154, "后者减前者的平均绝对误差（吨干物质/公顷）", ha="center", fontsize=7.6)
    fig.text(
        0.029,
        0.106,
        "S 与 F1 从同一两年联合训练末步出发，各再训练 91 批，窗口分别为 2 年、50 年。F3 续训两轮。",
        color=QUIET,
        fontsize=7.1,
    )
    fig.text(
        0.029,
        0.07,
        "B 从水热预训练直接转入 50 年训练。相比 B，F1 多了 91 批两年联合训练。后期净增取 2010 减 1995 年末。",
        color=QUIET,
        fontsize=7.1,
    )
    fig.text(
        0.029,
        0.034,
        "每对端点按共同成功站计算。两组物理参照有重叠。横线只表示单站影响，未估计跨种子不确定性。",
        color=QUIET,
        fontsize=7.1,
    )
    save(fig, out / f"{gate}-contrasts")


def render(box, out):
    score, rows = release.read(box)
    data = {gate: points(score, rows, gate) for gate in GATES}
    edge = [
        x[k]
        for p in data.values()
        for ref in p["contrasts"].values()
        for pair in ref
        for x in pair.values()
        for k in ("low", "high", "delta")
    ]
    span = max(edge + [0]) - min(edge + [0])
    verify(span > 0, "no change")
    bounds = (min(edge + [0]) - 0.055 * span, max(edge + [0]) + 0.055 * span)
    style()
    out.mkdir(parents=True)
    for gate, r in data.items():
        for ref, c in r["curve"].items():
            curves(out, gate, ref, c)
        contrasts(out, gate, r["contrasts"], bounds)
    with (out / "source.json").open("x", encoding="utf8") as stream:
        json.dump(
            dict(score=pool.digest(box / "run.json"), sources=score["tables"], comparison_bounds=bounds, values=data),
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    render(args.scores, args.out)
