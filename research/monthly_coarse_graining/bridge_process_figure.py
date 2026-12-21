"""Compare B4c diagnostics to independently simulated B5 and B7b forecasts.

All three analyses share two M48 runs, the 58 training sites, five parameter
arms, signed daily carbon, the six carbon variables and years 1963 to 1968.
Percentages compare equal-site means for the same seed. The side numbers use
a ratio of pooled means. The teacher substitutions never enter deployment.
"""

import argparse
from hashlib import sha256
from pathlib import Path

from . import bridge_figure as plot
from .window_figure import finish, require, save_source

WIDE = "7dba7ad6cdde804ae446b14ad2a9ba53ea4b9d4dd53303c3fed9c5d18e64f4ca"
FIT = "bb07fb2fe11ae0eded642e5a9a81bc1e988bac1ffb21becef3b38e40b71a554a"
LABELS = {
    "E1": "给定土壤湿度",
    "E2": "给定地表比湿",
    "E3": "同时给定两者",
    "water": "加强根系供水",
    "humidity": "加强比湿训练",
    "both": "同时加强两项",
    "coupled": "增设比湿网络",
}


def paired_rows(wide, fit, humidity):
    rows = []
    for seed in plot.SEEDS:
        for panel, metric in zip("ab", ("A", "D"), strict=True):
            diagnostic = plot.one(wide, group=f"all58/seed{seed}", metric=metric)
            control, network = (plot.one(table, cohort="all58", seed=seed, metric=metric) for table in (fit, humidity))
            require(diagnostic["n"] == "58", "B4c denominator")
            ref = float(diagnostic["E0"])
            for r, key in ((control, "extended"), (network, "old")):
                require(r["n"] == r["expected"] == "58" and not r["missing"], "incomplete forecast coverage")
                require(abs(float(r[key]) - ref) <= 1e-11, "different baseline or evaluation")
            for name in LABELS:
                if name.startswith("E"):
                    source, entry = diagnostic, "prescribed"
                else:
                    source = network if name == "coupled" else control
                    entry = "autonomous"
                rows.append(plot.pair(panel, entry, 58, seed, name, ref, source[name]))
    return rows


def draw(output, audit):
    rows = paired_rows(
        plot.read("BRIDGE_WIDE_EFFECTS", WIDE),
        plot.read("BRIDGE_PROCESS_PAIRS", FIT),
        plot.read("BRIDGE_EXCESS_B_PAIRS", plot.B7B),
    )
    save_source(output, [plot.COLUMNS, *rows], sha256((WIDE + FIT + plot.B7B).encode()).hexdigest())
    fig, axes = plot.frame(
        "供水和比湿给准时，碳预测还有多大改善空间？",
        ("五组参数下的碳轨迹误差", "改变参数后的碳响应误差"),
        "58 个训练站，1963–1968 年。向左表示误差减少。横线以上给定原模型的水分条件，以下由网络自主预测。",
        height=123,
    )
    for panel, ax in zip("ab", axes, strict=True):
        plot.dots(ax, LABELS, [r for r in rows if r[0] == panel], (-100, 20), [-100, -80, -60, -40, -20, 0, 20])
    plot.notes(
        fig,
        (
            "前三行用于定位偏差。原模型提供逐半小时的土壤湿度剖面、地表比湿或两者，混合模型继续计算根系取水和碳循环。",
            "下四行只给一次初态。前三种加强训练监督，最后一种增设比湿网络。所有方案沿用同一碳循环和有符号日碳入口。",
            "碳响应是四组参数扰动各自相对原参数的变化。每站等权，两面板右侧先合并两次训练的平均误差，再算相对变化。",
        ),
    )
    finish(fig, output, "process", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    draw(args.output, args.audit)
