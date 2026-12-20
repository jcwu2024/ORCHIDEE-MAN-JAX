"""Verify and plot persistent response errors in the original 29 training sites.

Cumulative occurrence always uses the full 29-by-4 denominator. The separate
three-site view plots each model's own vc110-minus-base cumulative GPP.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import response_timing as timing
from .delivery_capture import sha, verify

TIMING_REPORT = "377f3086393d4f9a88a6cfcc21610de1c73986fbdc3eaa7c7c1ec36a55efe482"
FEATURES = ("NPP", "GPP", "lai", "AGB", "qsurf", "humrel")


def first_hits(error):
    """Independent direct window means, no cumulative subtraction near the threshold."""
    a = np.asarray(error)
    verify(a.ndim == 2 and a.shape[1] >= 59 and np.isfinite(a).all(), "finite daily errors")
    windows = np.lib.stride_tricks.sliding_window_view(a**2, 30, axis=1).mean(axis=-1)
    exceed = np.lib.stride_tricks.sliding_window_view(windows > 0.01**2, 30, axis=1).all(axis=-1)
    return np.where(exceed.any(axis=1), exceed.argmax(axis=1) + 30, 0)


def occurrence(days, total):
    """Day zero is right-censored, and stays in the denominator throughout."""
    days = np.asarray(days)
    verify(days.ndim == 1 and days.size > 0 and np.all((days >= 0) & (days <= total)), "onset day")
    return np.r_[0.0, np.cumsum(np.bincount(days[days > 0], minlength=total + 1)[1:]) * (100.0 / days.size)]


def read(folder):
    receipt = json.loads((folder / "complete.json").read_bytes())
    verify(sha((folder / "run.json").read_bytes()) == receipt["run"] == TIMING_REPORT, "timing receipt")
    for name, digest in receipt.items():
        if name != "run":
            verify(sha((folder / name).read_bytes()) == digest, "timing artifact " + name)
    with (folder / "onsets.csv").open(encoding="utf-8", newline="") as stream:
        records = {
            (row["site"], row["arm"], row["metric"]): int(row["error_onset"] or 0)
            for row in csv.DictReader(stream)
            if float(row["threshold"]) == 0.01
        }
    with np.load(folder / "daily.npz", allow_pickle=False) as f:
        phys, hybrid = f["physical"], f["hybrid"]
        scales, sites, arms, metrics = f["scale"], list(f["sites"]), list(f["arms"]), list(f["metrics"])
        verify(phys.shape == hybrid.shape == (29, 5, 2190, 14) and len(set(sites)) == 29, "original cohort")
        verify(tuple(arms) == timing.FIT_ARMS and metrics == list(timing.METRICS), "column order")
        np.testing.assert_allclose(scales, np.array([timing.scale(b) for b in phys[:, 0]]), rtol=1e-12, atol=1e-14)
        pairs = [(s, a) for s in sites for a in arms[1:]]
        error = ((hybrid[:, 1:] - hybrid[:, :1]) - (phys[:, 1:] - phys[:, :1])) / scales[:, None, None, :]
        dates = {}
        for metric in FEATURES:
            e = error[..., metrics.index(metric)].reshape(116, 2190)
            dates[metric] = first_hits(e)
            np.testing.assert_array_equal(dates[metric], [records[s, a, metric] for s, a in pairs])
        for i, metric in enumerate(f["fast_metrics"]):
            rms = (f["fast_error_rms"][..., i] / scales[:, None, None, metrics.index(metric)]).reshape(116, 2190)
            dates[metric + "_48"] = first_hits(rms)
            # RMS cannot be smaller than the absolute mean of the same 48 errors.
            first, second = dates[metric], dates[metric + "_48"]
            verify(np.all((first == 0) | ((second > 0) & (second <= first))), "half-hour vs daily mean")
    with np.load(folder / "same_day_c3.npz", allow_pickle=False) as f:
        verify(tuple(f["sites"]) == timing.EXAMPLES and list(f["arms"]) == ["base", "vc110"], "example order")
        lines = {}
        for i, s in enumerate(timing.EXAMPLES):
            j = sites.index(s)
            a = [arr[j, [0, arms.index("vc110")], :, 0] for arr in (phys, hybrid)]
            for key, tr in zip(("physical", "original"), a, strict=True):
                np.testing.assert_allclose(f["gpp"][i, :, list(f["substitutions"]).index(key)], tr, atol=1e-8, rtol=0)
            lines[s] = np.stack([np.r_[0, (x[1] - x[0]).cumsum()] for x in a])
    return pairs, dates, lines


def render(folder, dates, lines, *, audit):
    from .scaling_figures import BLUE, INK, MUTED, ORANGE, TEAL, VIOLET, canvas, export, panel

    fig = canvas(149)
    grid = fig.add_gridspec(
        2, 6, left=0.099, right=0.978, top=0.816, bottom=0.148, hspace=0.88, wspace=1.25, height_ratios=[1.08, 1]
    )
    axes = [fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:])]
    examples = [fig.add_subplot(grid[1, i : i + 2]) for i in (0, 2, 4)]
    for ax in (*axes, *examples):
        ax.set(xlim=(0, 6.06), xticks=[0, 1, 2, 3, 4, 5, 6])
    years = np.arange(2191) / 365
    fig.text(0.039, 0.951, "调参后，混合模型从何时开始偏离原模型？", fontsize=11.2, weight="bold")
    fig.text(
        0.039,
        0.904,
        "同站同气象，比较两种模型给出的调参效果。上图统计已出现持续误差的比例，分母始终为 116 对。",
        fontsize=7.8,
        color=MUTED,
    )
    panel(axes[0], "a", "碳通量的误差通常早于生物量显现")
    panel(axes[1], "b", "日均比湿会掩盖日内响应误差")
    for ax in axes:
        ax.set(ylim=(-1, 104), yticks=[0, 25, 50, 75, 100], xlabel="模拟年数")
    axes[0].set_ylabel("出现持续误差的比例 (%)")
    for metric, title, color, style in [
        ("NPP", "NPP", ORANGE, "solid"),
        ("GPP", "GPP", BLUE, (0, (4, 1.6))),
        ("lai", "叶面积指数", TEAL, (0, (2, 1.3))),
        ("AGB", "地上生物量", VIOLET, "solid"),
    ]:
        axes[0].step(years, occurrence(dates[metric], 2190), where="post", color=color, ls=style, lw=1.35, label=title)
    for metric, title, color, style in [
        ("qsurf_48", "逐时段计算", ORANGE, "solid"),
        ("qsurf", "先取日均", BLUE, (0, (4, 1.6))),
    ]:
        axes[1].step(years, occurrence(dates[metric], 2190), where="post", color=color, ls=style, lw=1.45, label=title)
    for ax in axes:
        ax.legend(loc="lower right", ncols=2, fontsize=7.1, borderaxespad=0.4)
    fig.text(0.039, 0.448, "光合参数 VCMAX25 提高 10% 后，累计 GPP 改变了多少？", fontsize=8.6, weight="bold")
    for ax, (s, vals), tag, desc in zip(examples, lines.items(), "cde", ("接近", "高估", "方向相反"), strict=True):
        panel(ax, tag, f"{s[:3]} 站   {desc}")
        ax.axhline(0, color=MUTED, lw=0.55, zorder=1)
        ax.plot(years, vals[0], color=INK, lw=1.5, label="ORCHIDEE-MAN")
        ax.plot(years, vals[1], color=ORANGE, lw=1.3, ls=(0, (3, 1.4)), label="混合模型")
        ax.set_xlabel("模拟年数")
    examples[0].set_ylabel("累计 GPP 变化 (g C/m²)")
    fig.legend(
        *examples[0].get_legend_handles_labels(),
        loc="center right",
        ncols=2,
        bbox_to_anchor=(0.988, 0.455),
        fontsize=7.3,
    )
    fig.text(
        0.039,
        0.052,
        "上图为 29 个训练站各 4 种扰动。持续误差指连续 30 个窗口的 30 日均方根误差都超过本站基准尺度的 1%。",
        fontsize=7.1,
        color=MUTED,
    )
    fig.text(
        0.039,
        0.018,
        "发生日取首个窗口的末日。比湿每天有 48 个时段。下图为预先指定的三个训练站，各图纵轴范围不同。",
        fontsize=7.1,
        color=MUTED,
    )
    export(fig, folder / "response_timing", audit=audit)


def run(args):
    pairs, dates, lines = read(args.timing)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    result = {}
    for k, hits in dates.items():
        obs = hits[hits > 0]
        curve = occurrence(hits, 2190)
        med = np.flatnonzero(curve >= 50)
        result[k] = dict(
            observed=len(obs),
            denominator=len(hits),
            observed_median=float(np.median(obs)),
            day_half_all=int(med[0]) if len(med) else None,
            year_end_pct=curve[365::365].tolist(),
        )
    print({key: v["day_half_all"] for key, v in result.items()}, flush=True)
    with (dest / "onsets.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["site", "shift", *dates])
        for i, pair in enumerate(pairs):
            writer.writerow([*pair, *(v[i] or "" for v in dates.values())])
    with (dest / "cumulative_gpp.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["site", "day", "physical", "hybrid"])
        for s, arr in lines.items():
            writer.writerows((s, j, *x) for j, x in enumerate(arr.T))
    (dest / "frequencies.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    render(dest, dates, lines, audit=args.audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--timing", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--audit", action="store_true")
    run(cli.parse_args())
