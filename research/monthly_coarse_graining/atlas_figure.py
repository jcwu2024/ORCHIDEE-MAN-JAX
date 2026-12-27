"""D9 internal evidence figure, Python quantitative panels, 180 mm wide.

Question: which training stations actually supplied updates and how accurately
do the frozen models reproduce stocks and late gains on common development sites?
One reference and one entry mode per figure. Map = static coordinates only.
Curves show unweighted site means. Every matched site appears once in each
series of the paired dot plot. No fit selection, smoothing or test outcomes.
Reproduce with ORCJAX, the audited score / ledger pins and the nature-figure
scripts on PYTHONPATH. Keep axes and text editable in the vector exports.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import atlas_score as score
from . import teacher50_store as store
from .delivery_capture import sha, verify


def summarize(reference, forecasts):
    """N sites x 50 year ends x 2 live pools, in Mg dry matter / ha."""
    target = np.asarray(reference, dtype=float)
    estimates = np.asarray(forecasts, dtype=float)
    verify(
        target.ndim == 3
        and target.shape[0] > 0
        and target.shape[1:] == (50, 2)
        and estimates.shape == (3, *target.shape)
        and np.isfinite(target).all()
        and np.isfinite(estimates).all(),
        "paired stock data",
    )
    err = estimates - target
    # 1961 is entry 0, so 1995 is entry 34. Preserve each station, including ties.
    gain_abs = abs(err[:, :, -1] - err[:, :, 34])
    return abs(err).mean(axis=1), gain_abs, gain_abs[2] - gain_abs[1]


def load(a):
    data.active(a.root)
    home = a.root / data.OUT
    verify(a.label.isalnum() and a.label.isascii() and a.epoch > 0, "ledger and epoch")
    latest = score.roll.name(a.epoch)
    train_path, score_path = home / "ledger" / a.label, home / "scores" / f"{latest}-{a.run:02}"
    book, _ = store.sealed(train_path, a.ledger)
    r, _ = store.sealed(score_path, a.score)
    for obj, path in ((book, train_path / "training.tsv"), (r, score_path / "sites.tsv")):
        verify(
            obj["split"] == plan.SPLIT_SHA
            and obj["physics"] == plan.meta.TREE
            and obj["protocol"] == plan.PROTOCOL
            and sha(path.read_bytes()) == obj["table"],
            "stale evidence",
        )
    verify(
        book["endpoint"] == r["models"][-1]["release"]
        and book["closed"]
        and not book["withdrawn"]
        and not book["late_added"]
        and not book["summary"]["outside_last"]
        and r["columns"][:2] == ["AGB", "BGB"]
        and set(r["rows"]) == set(plan.DEV)
        and [m["name"] for m in r["models"]] == ["D4", "D7C", latest],
        "scope or endpoint",
    )
    with (train_path / "training.tsv").open(encoding="utf8") as f:
        stations = list(csv.DictReader(f, delimiter="\t"))
    seen = {p["site"] for p in stations if int(p["updates"]) > 0}
    verify(
        len(stations) == len(plan.TRAIN)
        and {p["site"] for p in stations} == set(plan.TRAIN)
        and len(seen) == book["summary"]["updated_unique"],
        "training membership",
    )
    return r, seen


def arrays(r, ref, mode):
    model = [m["name"] for m in r["models"]]
    cohort = r["report"][ref][mode]
    rows = r["rows"]
    sites = sorted(cohort["common"], key=lambda s: (float(plan.ROWS[s]["longitude"]), s))
    verify(len(set(sites)) == len(sites) and set(sites) <= set(plan.DEV), "development only")
    x = np.array([rows[s][ref]["annual"] for s in sites])
    y = np.array([[rows[s]["models"][key][mode]["annual"] for s in sites] for key in model])
    curves, gain, delta = summarize(x[:, :, :2], y[:, :, :, :2])
    for j, key in enumerate(model):
        v = cohort["models"][key]["joint"]
        for k, col in enumerate(("AGB", "BGB")):
            stats = [v["mae_" + col], v["late_net_abs_" + col]]
            np.testing.assert_allclose([curves[j, :, k].mean(), gain[j, :, k].mean()], stats, rtol=0, atol=1e-10)
    return sites, curves, delta


def table(path, header, lines):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(lines)


def panels(fig, ref, mode, seen, sites, curves, delta):
    import matplotlib.ticker as mt

    ink = "#1A2E3B"
    blue, orange, gray, ink2 = "#006B81", "#BD5319", "#8B96A5", "#586777"
    colors = [ink2, orange, blue]
    grid = fig.add_gridspec(3, 2, left=0.12, right=0.967, bottom=0.086, top=0.865, hspace=0.74, wspace=0.34)
    a, b, c, d = [fig.add_subplot(k) for k in (grid[0, :], grid[1, 0], grid[1, 1], grid[2, :])]
    model_label = ("D4", "D7 C", "D9")
    title = "完整 JAX 物理参照" if ref == "native" else "紧凑物理参照"
    gate = "允许带符号日 GPP" if mode == "signed" else "严格入口"
    fig.text(0.055, 0.96, "跨站开发检验    " + title, fontsize=12, weight="bold", color=ink, va="center")
    fig.text(
        0.055,
        0.92,
        f"{gate}    |    共同可比 {len(sites)} / 68 站    |    1961–2010 年连续推演    |    生物量单位为 Mg 干物质 / ha",
        color=ink2,
        fontsize=8,
        va="center",
    )
    for ax, letter, name in zip(
        (a, b, c, d),
        "abcd",
        ("站点分布", "地上生物量 AGB", "地下生物量 BGB", "末 15 年净增长绝对误差的变化    D9 − D7 C"),
        strict=True,
    ):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E6E8", linewidth=0.48)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set(color=gray, linewidth=0.55)
        ax.tick_params(length=2, width=0.55, pad=3, colors=ink)
        ax.text(
            -0.067 if ax in (a, d) else -0.157,
            1.11,
            letter,
            transform=ax.transAxes,
            fontsize=10,
            weight="bold",
            va="baseline",
        )
        ax.text(0, 1.11, name, transform=ax.transAxes, fontsize=8, weight="bold", va="baseline")
        ax.yaxis.set_major_locator(mt.MaxNLocator(4, min_n_ticks=3))
    test = set(plan.ROWS) - set(plan.SITES)
    groups = (
        (seen, "已更新", blue, "o", 7),
        (set(plan.TRAIN) - seen, "未更新", gray, "x", 12),
        (set(sites), "共同开发", orange, "D", 13),
        (set(plan.DEV) - set(sites), "其余开发", "#8D6A44", "+", 16),
        (test, "封存", "#8F83AE", "s", 9),
    )
    verify(sum(len(g[0]) for g in groups) == 669 and len(test) == 150, "static denominator")
    for ids, group, color, marker, size in groups:
        coords = np.asarray([[float(plan.ROWS[s][k]) for k in ("longitude", "latitude")] for s in sorted(ids)]).reshape(
            -1, 2
        )
        a.scatter(
            *coords.T,
            color=color,
            s=size,
            marker=marker,
            linewidths=0.6 if marker in ("+", "x") else 0,
            label=f"{group} {len(ids)}",
            zorder=4 if group == "共同开发" else 2,
        )
    a.set(
        xlim=(-185, 185),
        xticks=np.arange(-180, 181, 60),
        xlabel="经度 (°)",
        ylim=(-44, 40),
        yticks=(-30, 0, 30),
        ylabel="纬度 (°)",
    )
    a.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.063),
        ncol=5,
        columnspacing=0.96,
        handletextpad=0.24,
        handlelength=1.1,
        markerscale=1.32,
    )
    for k, ax in enumerate((b, c)):
        for idx, name in enumerate(model_label):
            ax.plot(
                range(1961, 2011),
                curves[idx, :, k],
                lw=[1.05, 1.12, 1.55][idx],
                ls=["--", "-.", "-"][idx],
                color=colors[idx],
                label=name,
            )
        ax.set(xlim=(1961, 2010), xticks=[1961, 1975, 1990, 2010], xlabel="年份", ylabel="年末平均绝对误差")
        ax.set_ylim(bottom=0)
        # Keep the key beside the panel heading, clear of both data and grid lines.
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.063),
            ncol=3,
            columnspacing=0.85,
            handletextpad=0.35,
            handlelength=1.85,
        )
    sequence = np.arange(1, len(sites) + 1)
    d.axhline(0, color=ink, lw=0.8)
    for i, name in enumerate(("AGB", "BGB")):
        d.scatter(
            sequence + (i - 0.5) * 0.26,
            delta[:, i],
            color=[blue, orange][i],
            marker=["o", "^"][i],
            s=12,
            linewidth=0,
            label=name,
            zorder=3,
        )
    d.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.063), ncol=2, columnspacing=0.9, handletextpad=0.2, handlelength=1.2
    )
    d.set(
        xlim=(0.25, len(sites) + 0.75), ylabel="绝对误差之差", xlabel="按经度由西向东排序的开发站序号   (负值表示改善)"
    )
    step = max(1, int(np.ceil(len(sites) / 9)))
    d.set_xticks(
        sorted({1, *range(step if step >= 3 else step + 1, len(sites) - max(0, step // 2) + 1, step), len(sites)})
    )
    return a, b, c, d


def render(a, r, seen, dest, ref, mode):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from audit_panel_alignment import require_matplotlib_panel_alignment

    sites, curves, delta = arrays(r, ref, mode)
    name = ref + "-" + mode
    table(
        dest / (name + "-curves.tsv"),
        ["year", *[m + "_" + k for m in ("D4", "D7C", "D9") for k in ("AGB", "BGB")]],
        ([1961 + i, *curves[:, i, :].flat] for i in range(50)),
    )
    table(
        dest / (name + "-gain.tsv"),
        ["rank", "site", "AGB_delta", "BGB_delta"],
        ([i + 1, s, *delta[i]] for i, s in enumerate(sites)),
    )
    style = {
        "font.family": ["Microsoft YaHei", "Arial"],
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "legend.borderaxespad": 0,
        "legend.borderpad": 0,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "text.color": "#1A2E3B",
        "axes.labelcolor": "#1A2E3B",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "atlas-d9",
        "savefig.facecolor": "white",
    }
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(180 / 25.4, 176 / 25.4))
        axes = panels(fig, ref, mode, seen, sites, curves, delta)
        fig.canvas.draw()
        require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=list("abcd"),
            json_out=dest / (name + "-alignment.json"),
            overlay_svg=dest / (name + "-overlay.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )
        fig.savefig(dest / (name + ".pdf"))
        fig.savefig(dest / (name + ".svg"))
        fig.savefig(dest / (name + ".png"), dpi=300)
        fig.savefig(dest / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig)
    print(name, len(sites), flush=True)
    return sites


def run(a):
    report, seen = load(a)
    folder = a.root / data.OUT / "figures" / f"{score.roll.name(a.epoch)}-{a.version:02}"
    folder.mkdir(exist_ok=False, parents=True)
    groups = {}
    for ref in score.REFERENCES:
        for mode in score.MODES:
            groups[ref + "-" + mode] = (
                render(a, report, seen, folder, ref, mode) if report["report"][ref][mode]["common"] else []
            )
    pin = store.seal(
        folder,
        dict(
            protocol=plan.PROTOCOL,
            physics=plan.meta.TREE,
            split=plan.SPLIT_SHA,
            ledger=a.ledger,
            score=a.score,
            groups=groups,
            source=sha(Path(__file__).read_bytes()),
            files={p.name: sha(p.read_bytes()) for p in sorted(folder.iterdir()) if p.is_file()},
        ),
    )
    print(folder, pin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--label", default="final")
    p.add_argument("--ledger", required=True)
    p.add_argument("--score", required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--version", type=int, default=1)
    run(p.parse_args())
