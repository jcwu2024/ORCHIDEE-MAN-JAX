"""Descriptive loss-scale audit from already admitted targets, without a network forward pass."""

import argparse
import csv
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import training_catalog as catalog
from . import window_fit
from .compact_audit import sha
from .compact_run import OBS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FLUX = (0, 1, 4, 5)
FLOOR = np.array([0.25, 0.20, 0.10, 0.05])
PREFIX = 6 * 365
SOURCES = window_fit.SOURCES + ("window_weights",)


def weight_diagnostic(obs, wet):
    """Relative coefficient for the same small flux residual in the common prefix.

    In the quadratic part of Huber loss the per-period coefficient is
    proportional to 1/(period_count * target_rms**2). Only the coefficient
    is compared, without holding forecasts or network Jacobians fixed.
    """
    verify(
        obs.shape == (4 * PREFIX, 6) and wet.shape[0] == len(obs) and np.isfinite(obs).all(), "24-year training data"
    )

    def norm(a):
        return np.maximum(np.sqrt(np.mean(a[:, FLUX] ** 2, axis=0)), FLOOR)

    short, long = norm(obs[:PREFIX]), norm(obs)
    wet6 = int(np.count_nonzero(wet[:PREFIX] > 0))
    wet24 = int(np.count_nonzero(wet > 0))
    rows = {}
    for j, k in enumerate(FLUX):
        rows[OBS[k]] = dict(
            rms6=short[j], rms24=long[j], ratio=long[j] / short[j], quadratic=0.25 * (short[j] / long[j]) ** 2
        )
    return rows, dict(positive6=wet6, positive24=wet24, positive_weight=max(1, wet6) / max(1, wet24))


def distribution(x):
    verify(np.isfinite(x).all(), "finite coefficients")
    return dict(n=len(x), min=float(np.min(x)), median=float(np.median(x)), max=float(np.max(x)))


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    meta, _, inputs, _ = window_fit.checked_inputs(args.root, "extended")
    reader = catalog.TrainingWindows("core29", inputs, ident)
    rows = []
    for site in reader.extended:
        for arm in catalog.ARMS:
            _, sample, obs = reader.read(site, arm, 24)
            values, mask = weight_diagnostic(obs, sample.target.shumdiag)
            for name, v in values.items():
                rows.append(dict(site=site, arm=arm, variable=name, **v, **mask))
    verify(len(rows) == 160 and scripts(SOURCES) == source, "all eight sites, five arms and four fluxes")
    args.output.mkdir(parents=True, exist_ok=False)
    table = args.output / "coefficients.tsv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats = {
        OBS[j]: {
            field: distribution([r[field] for r in rows if r["variable"] == OBS[j]]) for field in ("ratio", "quadratic")
        }
        for j in FLUX
    }
    stats["positive_profile"] = distribution([r["positive_weight"] for r in rows if r["variable"] == "GPP"])
    record = dict(
        **identity(args),
        runtime=ident,
        source=source,
        catalog=meta["contract"]["catalog"],
        teacher=reader.evidence,
        stats=stats,
        table=sha(table),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), table=sha(table)))
    print(record["stats"], record["cpu_s"], record["wall_s"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())
