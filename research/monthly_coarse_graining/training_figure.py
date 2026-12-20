"""Resource trade-off of three ways to differentiate one continuous trajectory."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .delivery_capture import sha, verify

YEARS = (6, 24, 48)
METHODS = (
    ("serial{}b1", "serial", 0, "整段计算"),
    ("block{}b1", "serial", 365, "按年重算"),
    ("stream{}core10", "stream", 365, "逐年传输与重算"),
)


def select(rows):
    by_name = {r["run"]: r for r in rows}
    verify(len(by_name) == len(rows), "duplicate timing record")
    selected = []
    for year in YEARS:
        ref = "legacy6b1" if year == 6 else f"serial{year}b1"
        for pattern, mode, block, title in METHODS:
            r = by_name.get(pattern.format(year))
            verify(
                r is not None
                and r["status"] == "passed"
                and r["system"] == "Windows"
                and r["platform"] == "cpu"
                and r["cpus"] == "10"
                and int(r["batch"]) == 1
                and int(r["years"]) == year
                and int(r["repeat"]) == (5 if year == 6 else 3)
                and r["mode"] == mode
                and int(r["block"]) == block
                and r["reference"] == ref
                and 0 <= float(r["max_diff"]) <= 1e-8,
                "unmatched timing record",
            )
            lo, med, hi, peak = [float(r[k]) for k in ("step_min_s", "step_s", "step_max_s", "process_peak_mib")]
            verify(np.isfinite([lo, med, hi, peak]).all() and 0 < lo <= med <= hi and peak > 0, "duration or memory")
            selected.append(
                dict(
                    years=year,
                    method=title,
                    run=r["run"],
                    n=int(r["repeat"]),
                    min_s=lo,
                    median_s=med,
                    max_s=hi,
                    peak_gib=peak / 1024,
                    run_sha=r["run_sha"],
                )
            )
    return selected


def draw(data, output, check):
    from matplotlib.patches import Patch

    from .scaling_figures import BLUE, INK, MUTED, ORANGE, TEAL, canvas, export, panel

    colors = (BLUE, TEAL, ORANGE)
    fig = canvas(111)
    grid = fig.add_gridspec(1, 2, left=0.080, right=0.975, bottom=0.238, top=0.645, wspace=0.206)
    axes = [fig.add_subplot(g) for g in grid]
    old, new = data[-3], data[-1]
    fig.text(
        0.039,
        0.930,
        f"单站 48 年完整反传，峰值内存从 {old['peak_gib']:.2f} 降到 {new['peak_gib']:.2f} GiB",
        fontsize=11.3,
        weight="bold",
    )
    fig.text(
        0.039,
        0.864,
        f"逐年传输和重算把每步中位耗时从 {old['median_s']:.1f} 秒增加到 {new['median_s']:.1f} 秒。三种方法都把梯度传回第一天。",
        fontsize=8.0,
        color=MUTED,
    )
    fig.legend(
        handles=[Patch(facecolor=c, label=m[3]) for c, m in zip(colors, METHODS, strict=True)],
        loc="center",
        bbox_to_anchor=(0.5, 0.790),
        ncols=3,
        handlelength=1.45,
        columnspacing=2.6,
        fontsize=7.8,
    )
    panel(axes[0], "a", "进程峰值内存（GiB）")
    panel(axes[1], "b", "一次完整训练更新（秒）")
    ticks = np.arange(len(YEARS))
    for ax, maximum, step in zip(axes, [5, 30], [1, 5], strict=True):
        ax.set(
            xlim=(-0.51, len(ticks) - 0.49),
            ylim=(0, maximum),
            xticks=ticks,
            xticklabels=[f"{y} 年" for y in YEARS],
            yticks=np.arange(0, maximum + 0.01, step),
        )
        ax.grid(False)
        ax.tick_params(axis="x", length=0, pad=5, labelsize=7.8)
        ax.set_xlabel("连续模拟时长", labelpad=6)
    for i, c in enumerate(colors):
        x = ticks + 0.263 * (i - 1)
        rows = data[i::3]
        memory = [v["peak_gib"] for v in rows]
        times = np.array([v["median_s"] for v in rows])
        lo = np.array([v["min_s"] for v in rows])
        hi = np.array([v["max_s"] for v in rows])
        axes[0].bar(x, memory, width=0.221, color=c, zorder=2)
        axes[1].bar(x, times, width=0.221, color=c, zorder=2)
        axes[1].errorbar(
            x,
            times,
            yerr=[times - lo, hi - times],
            fmt="none",
            capsize=2.4,
            elinewidth=0.65,
            capthick=0.65,
            ecolor=INK,
            zorder=3,
        )
        for pos, m, t, top in zip(x, memory, times, hi, strict=True):
            for ax, value, label in ((axes[0], m, f"{m:.2f}"), (axes[1], top, f"{t:.1f}")):
                ax.annotate(
                    label,
                    (pos, value),
                    xytext=(0, 2.6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=INK,
                )
    fig.text(
        0.039,
        0.083,
        "021 站，Windows 单个逻辑核，双精度，34,512 个网络参数。图 a 记录从进程启动到预热后计时结束的内存峰值。",
        fontsize=7.0,
        color=MUTED,
    )
    fig.text(
        0.039,
        0.035,
        "图 b 为预热后的中位数，短线标出实测最小值和最大值。6 年重复 5 次，24 年和 48 年各重复 3 次。未保存更新后的权重。",
        fontsize=7.0,
        color=MUTED,
    )
    if check:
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
    export(fig, output / "long_training", audit=False)


def run(args):
    with args.ledger.open("r", encoding="utf-8", newline="") as f:
        data = select(list(csv.DictReader(f, delimiter="\t")))
    for row in data:
        folder = args.timings / row["run"]
        blob = (folder / "run.json").read_bytes()
        verify(
            sha(blob) == row["run_sha"] and json.loads((folder / "complete.json").read_bytes()) == {"run": sha(blob)},
            "changed timing evidence",
        )
        result = json.loads(blob)
        measurements = [t["wall_s"] for t in result["timing"]["step"]["warm"]]
        verify(
            len(measurements) == row["n"]
            and result["inputs"]["sites"] == ["021.0-111.0"]
            and result["cpus"] == [10]
            and result["parity"]["passed"]
            and result["x64"],
            "wrong trajectory",
        )
        np.testing.assert_allclose(
            [row["min_s"], row["median_s"], row["max_s"], row["peak_gib"]],
            [
                min(measurements),
                np.median(measurements),
                max(measurements),
                result["mem"]["warm_step"]["peak_mib"] / 1024,
            ],
            rtol=1e-10,
            atol=0,
        )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "source.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    draw(data, args.output, args.audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("timings", "ledger", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())
