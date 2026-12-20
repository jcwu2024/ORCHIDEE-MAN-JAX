"""Station-paired effects of extending eight windows, with a 48-year error profile."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

CHANNELS = {
    "GPP": "GPP",
    "NPP": "NPP",
    "resp_maint": "维持呼吸",
    "resp_growth": "生长呼吸",
    "AGB": "AGB",
    "BGB": "BGB",
}
KEYS = {29: "core29", 58: "expanded"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sealed(folder):
    seals = json.loads((folder / "complete.json").read_bytes())
    raw = (folder / "run.json").read_bytes()
    require(sha256(raw).hexdigest() == seals["run"], "changed analysis")
    for k in ("scores", "sites", "annual", "paired", "weak", "resources"):
        require(sha256((folder / (k + ".tsv")).read_bytes()).hexdigest() == seals[k], f"changed {k}")
    return json.loads(raw), seals["run"]


def extract(record, n):
    comparison = record["comparisons"][f"length{n}"]
    require(
        comparison["reference"] == KEYS[n] + "_short"
        and comparison["candidate"] == KEYS[n] + "_extended"
        and comparison["requires_time"]
        and record["controls"][f"length{n}"]["extended"] == 400,
        "unpaired time windows",
    )
    r = comparison["strict"]
    data = []
    for tag, score, size in (("a", r["long"]["periods"]["future24"], 8), ("b", r["dev"]["metrics"]["D"], 7)):
        items = score["by_site"]
        require(len(items) == score["n"] == size, "incomplete pairs need an explicit missing-site display")
        require(len({s[:3] for s in items}) == size, "ambiguous abbreviated station IDs")
        keys = sorted(items, key=lambda s: items[s]["before"], reverse=True)
        for s in keys:
            data.append((tag, s, items[s]["before"], items[s]["after"]))
        for field in ("before", "after"):
            np.testing.assert_allclose(
                np.mean([e[field] for e in items.values()]), score[field]["mean"], atol=0, rtol=1e-12
            )
    for year in range(1963, 2011):
        item = r["long"]["annual"][str(year)]
        require(item["n"] == 8, "incomplete annual pairs")
        data.append(("c", str(year), item["before"]["mean"], item["after"]["mean"]))
    for tag, channel, count in (("dT", r["long"]["channels"], 8), ("dD", r["dev"]["channels"]["D"], 7)):
        for k in CHANNELS:
            item = channel[k]
            x, y = item["before"]["mean"], item["after"]["mean"]
            require(item["n"] == count and x > 0, "invalid percentage denominator")
            np.testing.assert_allclose(100.0 * (y - x) / x, item["relative_pct"], rtol=1e-10, atol=1e-12)
            data.append((tag, k, x, y))
    require(all(np.isfinite([x, y]).all() and min(x, y) >= 0 for _, _, x, y in data), "invalid error")
    return data


def save_source(output, rows, digest):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "source.csv").open("x", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    (output / "analysis.sha256").write_text(digest + "\n", encoding="ascii")


def finish(fig, output, name, audit):
    from .scaling_figures import export

    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        fig.canvas.draw()
        require_matplotlib_panel_alignment(
            fig,
            json_out=output / "alignment.json",
            overlay_svg=output / "alignment-overlay.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )
    export(fig, output / name, audit=False)


def draw(data, n, output, audit):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    from .scaling_figures import BLUE, MUTED, ORANGE, TEAL, VIOLET, canvas, panel

    def series(tag):
        rows = [(key, before, after) for p, key, before, after in data if p == tag]
        labels, x, y = zip(*rows, strict=True)
        return labels, np.array(x), np.array(y)

    def headline(tag, name):
        _, x, y = series(tag)
        change = 100 * (y.mean() / x.mean() - 1)
        return f"{name}{'下降' if change < 0 else '上升'} {abs(change):.1f}%"

    fig = canvas(172)
    grid = fig.add_gridspec(2, 2, left=0.092, right=0.967, bottom=0.158, top=0.758, wspace=0.345, hspace=0.676)
    a, b, c, d = [fig.add_subplot(cell) for cell in grid]
    fig.text(
        0.037, 0.937, f"{n} 站训练，延长其中 8 站的记录后，预测和调参响应有什么变化？", fontsize=11.1, weight="bold"
    )
    fig.text(
        0.037,
        0.889,
        f"与全用 6 年训练相比，{headline('a', '后 24 年预测误差')}，{headline('b', '开发站响应误差')}。",
        fontsize=8.5,
    )
    fig.legend(
        handles=[
            Line2D(
                [], [], color=BLUE, marker="o", markersize=4.3, markerfacecolor="white", label="全部站用 6 年", lw=1.2
            ),
            Line2D([], [], color=ORANGE, marker="D", markersize=3.5, label="8 站用 24 年，其余用 6 年", lw=1.2),
        ],
        loc="center",
        bbox_to_anchor=(0.50, 0.842),
        ncols=2,
        columnspacing=3.0,
        fontsize=7.8,
    )
    for ax, tag, title in ((a, "a", "后 24 年预测"), (b, "b", "开发站调参响应")):
        labels, x, y = series(tag)
        panel(ax, tag, f"{title}，{int((y < x).sum())} / {len(x)} 站改善")
        idx = np.arange(len(x))[::-1]
        ax.set(yticks=idx, yticklabels=[s[:3] for s in labels], ylim=(-0.6, len(x) - 0.4))
        ax.set_xlim(0, max(*x, *y) * 1.07)
        ax.xaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        ax.tick_params(axis="y", pad=4, length=0)
        ax.grid(False)
        ax.grid(axis="x", color="#DFE6EB", linewidth=0.5)
        ax.hlines(idx, x, y, color="#8FA1AF", lw=1.0)
        ax.scatter(x, idx, s=26, edgecolors=BLUE, facecolors="white", linewidths=1.0, zorder=3)
        ax.scatter(y, idx, marker="D", s=10, color=ORANGE, linewidths=0, zorder=4)
        ax.set_xlabel("站点归一化误差，越小越好", labelpad=5)

    panel(c, "c", "从同一初态连续预报 48 年")
    labels, x, y = series("c")
    years = np.array(labels, int)
    c.axvspan(1986.5, 2010.5, facecolor="#E8F3F1", zorder=0)
    c.axvline(1968.5, lw=0.7, ls="--", color=MUTED)
    c.axvline(1986.5, lw=0.7, ls="--", color=TEAL)
    c.plot(years, x, color=BLUE, lw=1.05)
    c.plot(years, y, color=ORANGE, lw=1.05, ls=(0, (4, 1.3)))
    c.set(xticks=[1963, 1975, 1987, 1999, 2010], xlim=(1962.5, 2010.5), ylim=(0, max(*x, *y) * 1.24))
    c.text(
        1998.5, 0.91, "后 24 年", ha="center", va="center", color=TEAL, fontsize=7.2, transform=c.get_xaxis_transform()
    )
    c.set_ylabel("8 站年均误差", labelpad=4)
    c.set_xlabel("年份", labelpad=5)
    c.yaxis.set_major_locator(MaxNLocator(4))

    panel(d, "d", "六个碳量的误差变化")
    d.grid(False)
    d.axvline(0, ymax=0.865, color=MUTED, lw=0.65, zorder=0)
    idx = np.arange(len(CHANNELS))[::-1]
    for tag, color, mark, offset, title in (
        ("dT", TEAL, "o", 0.14, "后期预测"),
        ("dD", VIOLET, "s", -0.14, "调参响应"),
    ):
        _, x, y = series(tag)
        change = 100.0 * (y / x - 1)
        d.hlines(idx + offset, 0, change, lw=1.0, color=color)
        d.scatter(change, idx + offset, color=color, marker=mark, s=12, linewidths=0, label=title)
    d.set(yticks=idx, yticklabels=list(CHANNELS.values()), ylim=(-0.65, 6.55))
    d.xaxis.set_major_locator(MaxNLocator(5))
    d.tick_params(axis="y", length=0, pad=3.5)
    d.margins(x=0.09)
    d.legend(loc="upper center", ncols=2, borderaxespad=0.0, handlelength=1.1, columnspacing=1.1, fontsize=6.9)
    d.set_xlabel("相对 6 年组的变化（%），负值为改善", labelpad=5)
    fig.text(
        0.037,
        0.058,
        "a 和 c 比较训练区 8 站的原参数预测。b 比较 7 个开发站前 6 年的参数变化效果。两组均从 1962 年末自主运行。",
        color=MUTED,
        fontsize=7.0,
    )
    fig.text(
        0.037,
        0.024,
        "每站六项等权。a、b 行首为站号，c 虚线标记两组训练结束时间，d 比较各项站均误差。单个随机种子，未检验长期调参。",
        color=MUTED,
        fontsize=7.0,
    )
    finish(fig, output, "window_effect", audit)


def run(args):
    source, digest = sealed(args.summary)
    data = extract(source, args.sites)
    save_source(args.output, [("panel", "item", "short", "extended"), *data], digest)
    draw(data, args.sites, args.output, args.audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--sites", type=int, choices=tuple(KEYS), required=True)
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())
