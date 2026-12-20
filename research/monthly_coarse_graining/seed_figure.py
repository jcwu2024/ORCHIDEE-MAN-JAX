"""Draw matched six-year repeats and omit incomplete aggregate denominators explicitly."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .network_figure import MODELS as NETWORKS
from .window_figure import finish, require, save_source

MODELS = dict(NETWORKS, m48="原混合网络")
SEEDS = (17, 43, 71)
TASKS = ("core29", "expanded")
PANELS = dict(
    D="改变参数时的响应误差，7 个开发站",
    B="原参数的预测误差，7 个开发站",
    T="后 24 年外推误差，8 个训练站",
    moved="原参数正确时误调的站数，共 7 站",
)


def extract(rows, backend):
    require(backend in ("strict", "signed"), "unknown forecast path")
    given = [r for r in rows if r["backend"] == backend]
    values = {(r["family"], r["task"], int(r["seed"])): r for r in given}
    require(
        len(given) == len(values) == 24 and set(values) == {(f, t, s) for f in MODELS for t in TASKS for s in SEEDS},
        "incomplete or duplicate repeat grid",
    )
    cells = []
    for (family, task, seed), r in values.items():
        n, m = int(r["development_n"]), int(r["long_n"])
        moved, ties, correct = (int(r[k]) for k in ("moved_at_base", "base_ties", "correct_at_base"))
        require(
            0 <= n <= 7 and 0 <= m <= 8 and min(moved, ties, correct) >= 0 and moved + ties + correct == n,
            "unmatched choice or extrapolation denominators",
        )
        for k in PANELS:
            complete = m == 8 if k == "T" else n == 7 and (k != "moved" or not ties)
            value = (moved if k == "moved" else float(r[k])) if complete else None
            require(value is None or (np.isfinite(value) and value >= 0), "nonfinite error")
            cells.append((family, task, seed, k, value, m if k == "T" else n, ties if k == "moved" else ""))
    return cells


def read(folder, backend):
    seal = json.loads((folder / "complete.json").read_bytes())
    raw = (folder / "run.json").read_bytes()
    require(sha256(raw).hexdigest() == seal["run"] and json.loads(raw)["scope"] == "all", "changed repeat summary")
    path = folder / "overview.tsv"
    require(sha256(path.read_bytes()).hexdigest() == seal["overview"], "changed repeat table")
    with path.open(encoding="utf-8", newline="") as stream:
        return extract(list(csv.DictReader(stream, delimiter="\t")), backend), seal["run"]


def draw(rows, backend, output, audit):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    from .scaling_figures import BLUE, MUTED, ORANGE, canvas, panel

    values = {(f, t, s, k): v for f, t, s, k, v, *_ in rows}
    fig = canvas(186)
    grid = fig.add_gridspec(2, 2, left=0.127, right=0.966, top=0.778, bottom=0.149, hspace=0.522, wspace=0.392)
    fig.text(0.037, 0.944, "训练站从 29 个增加到 58 个，换个随机种子还能得到相同结论吗？", fontsize=11.1, weight="bold")
    tag = "严格" if backend == "strict" else "有符号日碳"
    fig.text(
        0.037,
        0.895,
        f"每种网络从上到下为种子 17、43 和 71。横线连接同一种子的两次训练。{tag}入口，数值越小越好。",
        fontsize=7.9,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=BLUE,
                markersize=6.1,
                lw=0,
                label="29 个训练站",
            ),
            Line2D([], [], marker="D", color=ORANGE, markersize=3.8, lw=0, label="58 个训练站"),
        ],
        loc="center",
        bbox_to_anchor=(0.50, 0.851),
        ncols=2,
        columnspacing=3.4,
        fontsize=8,
    )
    for i, (cell, (metric, title)) in enumerate(zip(grid, PANELS.items(), strict=True)):
        ax = fig.add_subplot(cell)
        panel(ax, "abcd"[i], title)
        ax.grid(False)
        ax.grid(axis="x", color="#DFE7EA", linewidth=0.48)
        ax.spines["left"].set_visible(False)
        ax.set(yticks=np.arange(4), yticklabels=list(MODELS.values()), ylim=(3.47, -0.47))
        ax.tick_params(axis="y", length=0, pad=5, labelsize=7.3)
        for y in (0.5, 1.5, 2.5):
            ax.axhline(y, color="#DFE7EA", lw=0.45, zorder=0)
        x = [v for *_, k, v, n, ties in rows if k == metric and v is not None]
        if metric == "moved":
            ax.set(xticks=np.arange(8), xlim=(-0.26, 7.26))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            lo, hi = min(x, default=0.0), max(x, default=1.0)
            pad = max(hi - lo, hi * 0.4, 1e-4) * 0.10
            ax.set_xlim(max(-pad, lo - pad), hi + pad)
        for j, model in enumerate(MODELS):
            for idx, seed in enumerate(SEEDS):
                y = j + (idx - 1) * 0.243
                a, b = [values[model, t, seed, metric] for t in TASKS]
                if a is not None and b is not None:
                    ax.plot([a, b], [y, y], lw=1.15, color="#A8B9C5", zorder=1)
                if a is not None:
                    ax.plot(a, y, marker="o", mfc="white", mec=BLUE, mew=1.1, ms=5.9, zorder=2)
                if b is not None:
                    ax.plot(b, y, marker="D", mfc=ORANGE, mec=ORANGE, mew=0.6, ms=3.3, zorder=3)
    notes = (
        "两种规模都用 6 年记录，覆盖相同的 29 个空间块。训练轮数相同，58 站组的样本处理量是 29 站组的两倍。",
        "前三图为归一化误差。末图只在三种固定参数配置间选择。圆圈内有菱形表示两组相同或很接近。",
        "站数不足时省略该点，末图有平局时也省略。三个种子改变初始权重和样本顺序，使用同一批评价站。",
    )
    for j, note in enumerate(notes):
        fig.text(0.037, 0.085 - 0.028 * j, note, fontsize=7, color=MUTED)
    finish(fig, output, "repeat_comparison", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("summary", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--backend", choices=("strict", "signed"), required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    cells, digest = read(args.summary, args.backend)
    save_source(args.output, [("family", "task", "seed", "metric", "value", "sites", "ties"), *cells], digest)
    draw(cells, args.backend, args.output, args.audit)
