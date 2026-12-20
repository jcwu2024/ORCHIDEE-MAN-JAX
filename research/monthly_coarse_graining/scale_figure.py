"""Compare station coverage and training exposure in the six-year cohorts."""

import argparse
from pathlib import Path

import numpy as np

from .window_figure import finish, require, save_source, sealed

LABELS = {
    "10A_short": "10 站 A",
    "10B_short": "10 站 B",
    "dense_A_short": "14 站 7 块 A",
    "dense_B_short": "14 站 7 块 B",
    "different_blocks_short": "14 站 14 块",
    "core29_short": "29 站",
    "matched_short": "58 站等步数",
    "expanded_short": "58 站等轮数",
}
PAIRS = {
    "density": ("core29_short", "expanded_short"),
    "equal_updates": ("core29_short", "matched_short"),
    "blocks_A": ("dense_A_short", "different_blocks_short"),
    "blocks_B": ("dense_B_short", "different_blocks_short"),
}


def values(record):
    require(record["scope"] == "all", "full station comparison required")
    budget = record["controls"]["equal_budget"]
    require(budget["pre"]["steps"] == 1460 and budget["short"]["steps"] == 730, "matched exposure")
    sites = list(record["models"]["core29_short"]["strict"]["by_site"])
    require(len(sites) == len({s[:3] for s in sites}) == 7, "seven distinct development stations")
    rows = []
    for name in LABELS:
        r = record["models"][name]["strict"]
        require(
            r["planned"] == 8 and set(sites) == set(r["by_site"]),
            "incomplete site coverage must be displayed separately",
        )
        for k in ("D", "A", "B"):
            data = [r["by_site"][s][k] for s in sites]
            require(np.isfinite(data).all() and min(data) >= 0, "invalid errors")
            np.testing.assert_allclose(np.mean(data), r[k]["mean"], atol=0.0, rtol=1e-12)
        for s in sites:
            entry = r["by_site"][s]
            rows.append((name, s, entry["D"], entry["A"], entry["B"]))
    for contrast, (left, right) in PAIRS.items():
        pair = record["comparisons"][contrast]
        require((pair["reference"], pair["candidate"]) == (left, right), "reversed comparison")
        scores = pair["strict"]["dev"]["metrics"]["D"]
        for s in sites:
            x, y = (record["models"][name]["strict"]["by_site"][s]["D"] for name in (left, right))
            np.testing.assert_allclose(scores["by_site"][s]["delta"], y - x, atol=1e-14, rtol=1e-12)
    return rows


def draw(rows, output, audit):
    from matplotlib.ticker import MaxNLocator

    from .scaling_figures import BLUE, MUTED, ORANGE, TEAL, VIOLET, canvas, panel

    sites = [s for key, s, *_ in rows if key == "core29_short"]
    items = {key: np.array([val for name, _, *val in rows if name == key]) for key in LABELS}

    def effects(key):
        ref, candidate = PAIRS[key]
        return items[candidate][:, 0] - items[ref][:, 0]

    def outcome(key, label):
        delta = effects(key)
        size = 100 * delta.mean() / items[PAIRS[key][0]][:, 0].mean()
        return f"{label}{'下降' if size < 0 else '上升'} {abs(size):.1f}%"

    fig = canvas(173)
    grid = fig.add_gridspec(2, 2, left=0.150, right=0.969, bottom=0.166, top=0.792, wspace=0.465, hspace=0.729)
    a, b, c, d = [fig.add_subplot(cell) for cell in grid]
    fig.text(0.038, 0.943, "增加训练站、增加更新次数和扩大空间覆盖，各有多大作用？", fontsize=11.2, weight="bold")
    fig.text(
        0.038,
        0.894,
        f"29 站加密到 58 站后，开发站调参响应误差在{outcome('equal_updates', '等步数下')}，在{outcome('density', '等轮数下')}。",
        fontsize=8.25,
    )
    fig.text(
        0.038,
        0.850,
        "同一网络，统一训练 6 年。图 a、b 每个浅色圆点代表一个开发站，菱形代表 7 站均值。",
        fontsize=7.5,
        color=MUTED,
    )
    idx = np.arange(len(items))[::-1]
    for i, (ax, title, color) in enumerate(((a, "调参响应误差", BLUE), (b, "三个参数情景的轨迹误差", TEAL))):
        panel(ax, "ab"[i], title)
        ax.grid(False)
        ax.grid(axis="x", color="#DCE4EA", linewidth=0.4)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.set(yticks=idx, yticklabels=list(LABELS.values()), ylim=(-0.6, len(items) - 0.4))
        for y in (2.5, 5.5):
            ax.axhline(y, color="#C9D4DD", lw=0.43, zorder=0)
        for y, vals in zip(idx, items.values(), strict=True):
            x = vals[:, i]
            ax.scatter(x, np.full(len(x), y), s=10.0, color="#95AABA", edgecolors="none", zorder=2)
            ax.scatter([x.mean()], [y], s=21.0, marker="D", edgecolors="white", linewidths=0.44, color=color, zorder=3)
        ax.set_xlim(0, max(v[:, i].max() for v in items.values()) * 1.065)
        ax.xaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        ax.set_xlabel("归一化误差，越小越好", labelpad=5)

    for ax, tag, title, choices in (
        (c, "c", "从 29 站增加到 58 站", (("equal_updates", "等步数"), ("density", "等轮数"))),
        (d, "d", "14 站从 7 块扩大到 14 块", (("blocks_A", "对照 A"), ("blocks_B", "对照 B"))),
    ):
        panel(ax, tag, title)
        ax.grid(False)
        ax.tick_params(axis="y", length=0, pad=4)
        idx = np.arange(7)[::-1]
        ax.set(yticks=idx, yticklabels=[s[:3] for s in sites], ylim=(-0.6, 7.65))
        ax.axvline(0, ymax=0.863, color=MUTED, lw=0.65, zorder=0)
        for (key, label), color, marker, offset in zip(
            choices, (VIOLET, ORANGE), ("o", "s"), (0.145, -0.145), strict=True
        ):
            delta = effects(key)
            ax.hlines(idx + offset, 0, delta, color=color, lw=1.0)
            ax.scatter(delta, idx + offset, color=color, marker=marker, s=11.0, linewidths=0, label=label)
        ax.margins(x=0.08)
        ax.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
        ax.legend(loc="upper center", ncols=2, borderaxespad=0, handlelength=1.1, columnspacing=1.0, fontsize=7.0)
        ax.set_xlabel("响应误差之差，负值为改善", labelpad=5)
    fig.text(
        0.038,
        0.065,
        "图 c、d 行首为开发站号。c 的两组仍在原 29 个空间块内，等步数组从预训练开始就与 29 站组处理相同数量的样本。",
        color=MUTED,
        fontsize=7.0,
    )
    fig.text(
        0.038,
        0.029,
        "d 比较 14 块各取 1 站与 7 块各取 2 站的结果。A、B 分别取不同的 7 块。单个随机种子，未做全球独立检验。",
        color=MUTED,
        fontsize=7.0,
    )
    finish(fig, output, "scale_effect", audit)


def run(args):
    report, digest = sealed(args.summary)
    rows = values(report)
    save_source(args.output, [("model", "site", "D", "A", "B"), *rows], digest)
    draw(rows, args.output, args.audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())
