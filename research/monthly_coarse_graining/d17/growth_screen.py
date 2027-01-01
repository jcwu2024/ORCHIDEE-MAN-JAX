"""Describe D17-C validation growth using only archived annual predictions and their paired targets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import trajectory_audit as audit
from .split import require

FOCUS = ("289.0-091.0", "301.0-105.0", "325.0-103.0", "097.0-101.0", "115.0-109.0", "117.0-107.0", "335.0-083.0")
POOLS = ("AGB", "BGB")
HISTORICAL_COUNTS = (6, 7, 4, 6, 7)


def low_growth(teacher, hybrid):
    """Only AGB enters this descriptive screen. Never used for optimization or scoring."""
    require(np.isfinite([teacher, hybrid]).all(), "nonfinite growth")
    return bool(teacher >= 10 and abs(hybrid) <= 1)


def gains(site, row, epoch):
    """Site outputs only, including the 1995 starting-stock difference."""
    base = dict(epoch=epoch, site=site, focus=site in FOCUS, passed=row["passed"], strict=row["strict"])
    if not row["passed"]:
        return dict(base, low=None)
    for name, source in (("reference", "reference"), ("prediction", "predicted")):
        x = np.asarray(row[source], float)
        require(x.shape == (50, 2) and np.isfinite(x).all(), "annual coverage")
        for j, pool in enumerate(POOLS):
            for y in (1965, 1970, 1980, 1995, 2000, 2005, 2010):
                base[f"{name}_{pool}_{y}"] = float(x[y - 1961, j])
            base[f"{name}_{pool}"] = float(x[49, j] - x[34, j])
    base["low"] = low_growth(base["reference_AGB"], base["prediction_AGB"])
    for pool in POOLS:
        err = base[f"prediction_{pool}"] - base[f"reference_{pool}"]
        require(abs(err - row["metrics"]["late_net_bias_" + pool]) < 1e-10, "net change endpoints")
        base["bias_" + pool] = err
    return base


def panel(rows, epoch):
    require(len(rows) == 67 and set(FOCUS) <= set(rows), "all 67 validation stations required")
    values = [gains(site, rows[site], epoch) for site in sorted(rows)]
    flagged = [r["site"] for r in values if r["low"]]
    counts = dict(
        epoch=epoch,
        passed=sum(r["passed"] for r in values),
        strict=sum(r["strict"] for r in values),
        eligible=sum(r["passed"] and r["reference_AGB"] >= 10 for r in values),
        low=len(flagged),
        sites=" ".join(flagged),
        new_sites=" ".join(s for s in flagged if s not in FOCUS),
    )
    return counts, values


def write_tsv(path, rows):
    keys = dict.fromkeys(key for record in rows for key in record)
    with path.open("x", encoding="utf-8", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(keys), delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def growth_component(mae_agb, mae_bgb):
    """Use the same scales as plan.station_score, reporting only its late-growth term."""
    return 0.5 * (mae_agb / 15 + mae_bgb / 7.5)


def describe(summary, batches, panels):
    common = summary["common"]
    require(len(panels) == len(summary["epochs"]) >= 5, "at least five evaluated epochs")
    epochs, details = [], []
    for e, rows in zip(summary["epochs"], panels, strict=True):
        n = e["epoch"]
        screen, values = panel(rows, n)
        require((screen["passed"], screen["strict"]) == (e["signed"], e["strict"]), "denominators")
        if n <= 5:
            require(screen["low"] == HISTORICAL_COUNTS[n - 1] and not screen["new_sites"], "changed original screen")
        details.extend(values)
        metrics = e["common"]["metrics"]
        steps = [b for b in batches if b["epoch"] == n]
        require(len(steps) == 168, "incomplete epoch")
        late = growth_component(*(metrics["late_net_abs_" + k] for k in POOLS))
        epochs.append(
            dict(
                **screen,
                common=len(common),
                score=e["score"],
                best=e["best"],
                late_score=late,
                lr_start=steps[0]["lr"],
                lr_end=steps[-1]["lr"],
                clip=len(e["clip_batches"]),
                isolated=e["isolated"],
                accepted=e["updates"],
                windows=e["losses"]["windows"],
                train_loss=e["losses"]["total"],
                **metrics,
                **{m + "_r2": r["r2"] for m, r in e["common"]["cross"].items()},
            )
        )
    fixed = [v for n in range(1, len(panels) + 1) for s in FOCUS for v in details if v["epoch"] == n and v["site"] == s]
    require(len(fixed) == len(panels) * len(FOCUS), "fixed series")
    return epochs, details, fixed


def export(folder, summary, batches, panels):
    epochs, details, fixed = describe(summary, batches, panels)
    write_tsv(folder / "overview.tsv", epochs)
    write_tsv(folder / "growth.tsv", details)
    write_tsv(folder / "seven.tsv", fixed)
    full = [r for r in epochs if r["passed"] == max(x["passed"] for x in epochs)]
    best = summary["schedule"]["best"]["epoch"] + 1
    late = min(full, key=lambda r: r["late_score"])["epoch"]
    comparison = {
        "selected": best,
        "growth": late,
        "last": len(epochs),
        "common": len(summary["common"]),
        "growth_each": {p: min(full, key=lambda r: r["late_net_abs_" + p])["epoch"] for p in POOLS},
    }
    # Keep both anchor epochs, with exactly the same sites as every other checkpoint.
    comparison["paired"] = {
        f"{n}_vs_{anchor}": audit.paired_changes(panels[anchor - 1], panels[n - 1], summary["common"])
        for n in sorted({best, late, len(epochs)})
        for anchor in (3, 5)
        if n != anchor
    }
    with (folder / "comparisons.json").open("x", encoding="utf-8") as fp:
        json.dump(comparison, fp, indent=2, allow_nan=False)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("--through", type=int, choices=range(6, 16), default=11, help="Last complete validation")
    parser.add_argument("--export", type=Path, required=True, help="New, separate directory for verified tables")
    args = parser.parse_args()
    summary, batches, members, panels = audit.analyze(args.home, args.through)
    summary["budget"] = audit.close_job(args.home, summary, batches)
    audit.export(args.export, summary, batches, members, panels)
    compare = export(args.export, summary, batches, panels)
    print({k: v for k, v in compare.items() if k != "paired"})
    print({k: v for k, v in summary["budget"].items() if k != "interruption"})


if __name__ == "__main__":
    main()
