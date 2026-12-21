"""Paired B8 and B9 late-period supply errors under a prescribed canopy.

Each marker is one seed mean on the same 58 sites. No confidence intervals
are inferred from these two training runs. The vertical dashed reference
denotes a model that always predicts no parameter effect.
"""

import argparse
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from .bridge_figure import SEEDS, frame, notes, one, read
from .window_figure import finish, require, save_source

B8 = "d21d1110ff1884e80455e9cb074f343e1205466009030a250c96eef704618167"
B9 = "d9e6ce89a25ca6f05ca8b2e13f26075b223c5f46e8bd59a29d8ec39468d058e9"
TREATMENTS = (
    ("carry", "day", "两项都给定"),
    ("carry", "water", "只给水量"),
    ("carry", "root", "只给根和供水"),
    ("carry", "free", "自行推演"),
    ("daily", "free", "逐日续训"),
    ("roll", "free", "连续多日续训"),
    ("paired", "free", "多日加响应约束"),
    ("old", "free", "原网络 M48"),
)
COLUMNS = ("metric", "mode", "condition", "seed", "sites", "mae", "zero_response_mae")


def load_pairs():
    return read("BRIDGE_SOIL_EVAL_PAIRS", B8), read("BRIDGE_SOIL_ROLL_EVAL_PAIRS", B9)


def score(rows, **where):
    r = one(rows, window="late", **where)
    require(all(r[k] == "58" for k in ("planned", "available", "reference_available", "common")), "incomplete coverage")
    result = (float(r["estimate"]), float(r["baseline"]))
    require(all(isfinite(n) and n >= 0 for n in result), "invalid supply error")
    return result


def observations(before, after):
    out = []
    zero = None
    for metric in ("level", "response"):
        for seed in SEEDS:
            key = dict(metric=metric, seed=seed)
            for mode, condition, _ in TREATMENTS:
                table = before if mode in ("carry", "old") else after
                if mode == "old":
                    value = score(before, mode="carry", condition="free", reference="old", ref_condition="free", **key)[
                        1
                    ]
                    for new in ("daily", "roll", "paired"):
                        v = score(after, mode=new, condition="free", reference="old", ref_condition="free", **key)[1]
                        require(isclose(value, v, rel_tol=1e-10), "changed M48 reference")
                else:
                    value = score(
                        table,
                        mode=mode,
                        condition=condition,
                        reference="masked" if mode == "carry" else "carry",
                        ref_condition=condition,
                        **key,
                    )[0]
                if metric == "response":
                    check, base = score(
                        table, mode=mode, condition=condition, reference="zero_response", ref_condition="none", **key
                    )
                    if zero is None:
                        zero = base
                    require(
                        isclose(check, value, rel_tol=1e-10) and isclose(zero, base, rel_tol=1e-10),
                        "inconsistent response",
                    )
                out.append((metric, mode, condition, seed, 58, value, zero))
    return out


def panel(ax, rows, metric):
    from .scaling_figures import INK, MUTED, ORANGE, TEAL

    response = metric == "response"
    end = 0.055 if response else 0.090
    ticks = [i / 100 for i in (range(0, 6) if response else range(0, 9, 2))]
    n = len(TREATMENTS)
    ax.set(xlim=(0, end), ylim=(n - 0.5, -0.5), xticks=ticks, yticks=range(n), yticklabels=[x[2] for x in TREATMENTS])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE4E8", linewidth=0.46)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.45, labelcolor=INK)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlabel("平均绝对误差（无量纲）", labelpad=5, fontsize=7.5)
    ax.spines["left"].set_visible(False)
    if response:
        line = rows[0][-1]
        require(0 < line < end, "zero-response reference")
        ax.axvline(line, color=MUTED, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
    for i, (mode, condition, _) in enumerate(TREATMENTS):
        sample = [r for r in rows if r[1:3] == (mode, condition)]
        require([r[3] for r in sample] == list(SEEDS), "seed pairing")
        if i in (4, 7):
            ax.axhline(i - 0.5, color="#CCD5DC", lw=0.6, zorder=0)
        for row, off, color, mark in zip(sample, (-0.11, 0.11), (TEAL, ORANGE), ("o", "D"), strict=True):
            v = row[5]
            require(0 < v < end, "value outside plot")
            ax.plot([0, v], [i + off, i + off], color=color, lw=0.85, solid_capstyle="butt", zorder=2)
            ax.plot(
                v,
                i + off,
                marker=mark,
                color=color,
                ms=4 if mark == "o" else 3.7,
                mec="white",
                mew=0.4,
                ls="none",
                zorder=3,
            )
        ax.text(
            1.047,
            i,
            f"{fmean(r[5] for r in sample):.4f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color=INK,
            fontsize=7.5,
        )


def draw(output, audit):
    rows = observations(*load_pairs())
    save_source(output, [COLUMNS, *rows], sha256((B8 + B9).encode()).hexdigest())
    fig, axes = frame(
        "连续多日训练改善了供水，改参响应仍难预测",
        ("光合作用可用的水分", "改变生态参数后的供水变化"),
        "58 个训练站连续推演六年，评价后两年。误差越小越好。右图虚线代表始终预测参数调整没有影响。",
        height=126,
    )
    for ax, metric in zip(axes, ("level", "response"), strict=True):
        panel(ax, [r for r in rows if r[0] == metric], metric)
    notes(
        fig,
        (
            "上四行用同一套分层水量网络，分别在日初给定物理土壤水量、根权和上一步供水这两组信息，或全部自行推演。",
            "后三种续训均从该网络出发，评价时水分自行推演。所有组每天读取物理冠层。原网络已用这六年训练过。",
            "按下一半小时有光的时段计算误差。每站的五组参数或四个改变量等权，58 站等权。合并列取两个种子的均值。",
        ),
    )
    finish(fig, output, "soil", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    draw(args.output, args.audit)
