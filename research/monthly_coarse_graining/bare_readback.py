"""Independently verify the dry/bare forecasts without changing the producing module."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bare_generalize as producer
from . import compact_package as package
from . import long_panel, long_shared, shared_data, shared_score
from .compact_score import metrics
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts


def final_cursor(final, clock):
    """The dry model has an enclosing ledger state whose clock belongs to its canopy."""
    verify(int(final["column.canopy.clock"]) == clock[-1], "final canopy cursor")


def audit_water(values, final, audit):
    """Recompute the strict daily mineral/combined/interception and NPP closure."""
    final_cursor(final, values["clock"])
    np.testing.assert_array_equal(final["column.soil_mm"], values["soil_mm"][-1])
    np.testing.assert_array_equal(final["column.canopy.store"], values["store"][-1])
    mineral, canopy = audit["mineral"], audit["interception"]
    ds = np.diff(np.r_[mineral["initial_mm"], values["soil_mm"]])
    dc = np.diff(np.r_[canopy["initial_store_mm"], values["store"]])
    release = values["soil_ae"] + values["uptake"] + values["runoff"] + values["drainage"]
    obs = values["obs"]
    gaps = dict(
        soil_mm=ds - values["ground"] + release,
        water_mm=ds + dc + values["wet"] + release - values["rain"],
        canopy_mm=dc + values["wet"] + values["ground"] - values["rain"],
        water_model_mm=values["water_residual"],
        npp_gC=obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1],
    )
    for k, v in gaps.items():
        verify(float(np.max(np.abs(v))) == audit["closure"][k], "strict reproduced closure " + k)
    for k in ("dry_steps", "blocked_steps"):
        verify(int(values[k].sum()) == mineral[k], "strict reproduced step count " + k)
    verify(
        float(values["min_step_mm"].min()) == mineral["min_step_mm"]
        and int(values["negative_steps"].sum()) == 0
        and int((values["soil_mm"] < mineral["uniform_mcr_mm"]).sum()) == mineral["below_mcr_days"],
        "strict mineral domain",
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    raw = (args.output / "run.json").read_bytes()
    report = json.loads(raw)
    verify(
        json.loads((args.output / "complete.json").read_bytes()) == dict(run=sha(raw), group="train"), "completed run"
    )
    verify(report["source"] == scripts(tuple(report["source"])), "exact generating source")
    prefix = shared_data.roster(args.panel, "train", producer.PREFIX)
    full = shared_data.roster(args.panel, "train")
    verify(
        prefix == report["training_prefix"] and producer.tail_roster(full, prefix) == report["six_year"]["roster"],
        "same training rows",
    )
    for name, backend in producer.backends().items():
        candidate, _ = producer.bind_candidate(args.pilot, name, backend, prefix, report["physics"])
        verify(candidate == report["candidates"][name], "unchanged frozen candidate")
    counts = dict(six_daily=0, six_final=0, six_score=0, long_daily=0, long_final=0, long_prefix=0)
    sites = report["six_year"]["sites"]
    for row in report["six_year"]["roster"]["rows"]:
        if row["status"] != "admitted":
            continue
        site = row["site"]
        physical, clocks = {}, {}
        for arm in producer.FIT_ARMS:
            path = args.panel / "labels" / site / (arm + ".npz")
            verify(long_panel.file_sha(path) == row["arms"][arm], "training physical label digest")
            with np.load(path, allow_pickle=False) as data:
                physical[arm] = data["obs"]
                clocks[arm] = data["clock"]
                verify(
                    clocks[arm].shape == (producer.DAYS,) and np.all(np.diff(clocks[arm]) == 48),
                    "six-year source clock",
                )
        for name in producer.MODELS:
            entry = sites[name][site]
            predicted = {}
            folder = args.output / "six_year" / name / site
            for arm, a in entry["arms"].items():
                if a["status"] != "ok":
                    continue
                values = package.read_npz(folder / (arm + ".npz"), a["daily"])
                final = package.read_npz(folder / (arm + "-end.npz"), a["final"])
                np.testing.assert_array_equal(values["clock"], clocks[arm])
                audit_water(values, final, a)
                verify(
                    metrics(physical[arm], values["obs"]) == a["diagnostics"]["periods"]["all"],
                    "recomputed daily metrics",
                )
                predicted[arm] = values["obs"]
                counts["six_daily"] += 1
                counts["six_final"] += 1
            if entry["status"] == "ok":
                verify(shared_score.score(physical, predicted) == entry["score"], "recomputed six-year A/D")
                counts["six_score"] += 1
    for site, entry in report["long"]["sites"].items():
        if entry["physical"]["primary_status"] != "pass":
            continue
        _, _, control, _ = long_panel.output_paths(args.physical, site, long_panel.PRIMARY_YEARS)
        physical = long_panel.read_checked(control / "daily.npz", entry["physical_daily"])
        for name, row in entry["models"].items():
            if row["status"] not in ("ok", "prefix_failed"):
                continue
            folder = args.output / "long" / site / name
            daily = package.read_npz(folder / "daily.npz", row["daily"])
            final = package.read_npz(folder / "final.npz", row["final"])
            np.testing.assert_array_equal(daily["clock"], physical["clock"])
            audit_water(daily, final, row["audit"])
            verify(long_shared.summaries(physical["obs"], daily["obs"]) == row["periods"], "long base period metrics")
            prefix_fields = long_panel.read_checked(
                args.pilot / ("eval_" + name) / site / "base.npz", row["training_daily"]
            )
            verify(long_shared.prefix_compare(prefix_fields, daily) == row["prefix"], "long prefix proof")
            for half, (a, b) in producer.period_bounds(len(daily["obs"])).items():
                period = long_shared.period_summary(
                    physical["obs"][a:b], daily["obs"][a:b], 1963 + a // 365, 1963 + b // 365 - 1
                )
                verify(producer.percent_period(period) == row["halves"][half]["carbon"], "long half metrics")
                verify(
                    producer.compare_supply(physical["ledger.water_available"][a:b], daily["supplied"][a:b])
                    == row["halves"][half]["supply"],
                    "long supply score",
                )
            counts["long_daily"] += 1
            counts["long_final"] += 1
            counts["long_prefix"] += 1
    result = dict(
        run=sha(raw),
        producing_source=report["source"]["bare_generalize"],
        verifier=scripts(("bare_readback",)),
        counts=counts,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
    )
    write(args.output / "archive_verification.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "physical", "pilot", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    run(args)
