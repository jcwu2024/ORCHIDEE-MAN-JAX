"""Verify live horizon artifacts and tabulate the matched 3-seed x 3-phase trials.

Run with ORCJAX: python -B -m research.monthly_coarse_graining.live_summary
--live <live root> --output <new directory>. CSV and JSON rows share one schema.
The 109 rewet window is a slice of the continuous trajectory through day 101.
All signed gaps are candidate minus control; units are in column suffixes.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .delivery_capture import verify
from .paired_cost import pin

SITES = {
    "109": ("109.0-103.0", 2002, 718320, 101),
    "359": ("359.0-071.0", 1963, 35040, 7),
}
SEEDS = (17, 41, 83)
PHASES = "ABC"
MODES = ("feedback", "direct")
PAIR_KEYS = (
    "physics",
    "site",
    "year",
    "initial_clock",
    "days",
    "parameters",
    "arjv",
    "deck_sha256",
    "checkpoint_sha256",
    "forcing_sha256",
    "vcmax_scale",
    "rain",
    "restart",
    "forcing",
    "receipt",
    "runtime",
)


def read_json(path):
    return json.loads(path.read_bytes())


def absolute(value):
    path = Path(value)
    verify(path.is_absolute(), f"expected absolute path: {value}")
    return path.resolve()


def hash_file(path, cache=None):
    path = path.resolve()
    if cache is not None and path in cache:
        return cache[path]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if cache is not None:
        cache[path] = digest
    return digest


def verify_control_source(site, info, rows, cache):
    """Recheck the trusted receipt, external files, and recorded zero control."""
    receipt = absolute(info["receipt"])
    if site == "109":
        saved = read_json(receipt / "run.json")
        keys = {"checkpoint_sha256": "checkpoint", "forcing_sha256": "forcing", "parameters": "parameters"}
    else:
        saved = read_json(receipt / "result.json")
        keys = {
            "checkpoint_sha256": "checkpoint_sha256",
            "forcing_sha256": "forcing_sha256",
            "parameters": "parameter_readback",
            "initial_clock": "initial_clock",
        }
    keys.update(site="site", year="year", deck_sha256="deck_sha256")
    for key, other in keys.items():
        verify(info[key] == saved[other], f"{site} trusted receipt: {key}")
    verify(info["runtime"]["source_sha256"] == saved["runtime"]["source_sha256"], "trusted source SHA")
    verify(hash_file(receipt / "used_run.def", cache) == info["deck_sha256"], "trusted deck")
    for path, key in (("restart", "checkpoint_sha256"), ("forcing", "forcing_sha256")):
        verify(hash_file(absolute(info[path]), cache) == info[key], f"{site} {path}")

    zero = info["zero_change"]
    archive = absolute(zero["archive"])
    archive_meta = read_json(archive / "run.json")
    raw = (archive / ("days.jsonl" if site == "109" else "daily.jsonl")).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = archive_meta["ledger" if site == "109" else "daily_sha256"]
    verify(digest == expected == zero["daily_sha256"], "zero-change ledger")
    archived = [json.loads(line) for line in raw.splitlines()]
    n = min(len(archived), len(rows))
    verify(n == zero["days"] == len(rows) and rows == archived[:n], "zero-change control prefix")


def verify_run(path, site, mode, expected_manifest=None):
    """Use the driver reader to check every saved run artifact before analysis."""
    import numpy as np

    from .coupled_horizon import read_run, validate
    from .decoder_weather import weather

    manifest = hash_file(path / "run.json")
    if expected_manifest is not None:
        verify(manifest == expected_manifest, f"{path} manifest")
    info, frames, rows = read_run(path)
    sid, year, clock, days = SITES[site]
    verify(
        (info["site"], info["year"], info["initial_clock"], info["days"]) == (sid, year, clock, days),
        f"{path} site/clock/horizon",
    )
    verify(
        info["mode"] == mode and not info["fresh"] and info["vcmax_scale"] == 1 and info["rain"][0] == 1,
        f"{path} baseline trial",
    )
    verify(info["runtime"]["backend"] == "cpu" and info["runtime"]["x64"], f"{path} runtime")
    verify(len(rows) == days and [row["day"] for row in rows] == list(range(1, days + 1)), f"{path} day ledger")
    verify(all(np.isfinite(v).all() for v in frames.values()), f"{path} finite frames")
    np.testing.assert_array_equal(frames["istp"], np.arange(clock + 1, clock + days * 48 + 1).reshape(days, 48))
    np.testing.assert_array_equal(frames["weather"], weather(frames))
    verify(("proposal" in frames) == (mode != "control"), f"{path} network proposals")
    checks = validate(frames, rows)
    verify(checks.keys() == info["closure"].keys(), f"{path} closure fields")
    verify(
        np.isfinite(list(info["closure"].values())).all() and max(info["closure"].values()) < 1e-8,
        f"{path} recorded closure",
    )
    return info, frames, rows, manifest, checks


def verify_pair(control, candidate, site, trial, weight):
    import numpy as np

    ref, x, _, _, _ = control
    alt, y, _, _, _ = candidate
    for key in PAIR_KEYS:
        verify(ref[key] == alt[key], f"{site}/{trial['name']} pair: {key}")
    verify(
        alt["seed"] == trial["seed"]
        and alt["weights_sha"] == trial["weights_sha"]
        and absolute(alt["weights"]) == weight,
        f"{site}/{trial['name']} weights",
    )
    np.testing.assert_array_equal(x["weather"], y["weather"])
    # The two trajectories share the native dawn packet. Only post-intervention
    # fields may depart; these inputs enter the first native half-hour.
    for key in ("inlet_mc", "inlet_roots", "inlet_us", "limit", "humrel", "store_in"):
        np.testing.assert_allclose(x[key][0, 0], y[key][0, 0], rtol=0, atol=1e-12, err_msg=key)


def verify_batch(path, site, mode, ref, cache):
    batch_path = path / "batch.json"
    batch = read_json(batch_path)
    contract = batch["contract"]
    expected = dict(
        site=site,
        days=ref["days"],
        mode=mode,
        vcmax_scale=ref["vcmax_scale"],
        rain=ref["rain"],
        checkpoint_sha256=ref["checkpoint_sha256"],
        forcing_sha256=ref["forcing_sha256"],
        deck_sha256=ref["deck_sha256"],
        source_sha256=ref["runtime"]["source_sha256"],
    )
    verify({k: contract[k] for k in expected} == expected, f"{path} batch contract")
    verify(hash_file(path / "used_run.def", cache) == contract["deck_sha256"], f"{path} batch deck")
    plan_path = absolute(batch["plan"])
    verify(hash_file(plan_path, cache) == contract["plan_sha256"], f"{path} plan SHA")
    plan = read_json(plan_path)
    if isinstance(plan, dict) and "fit_sha256" in plan:
        fit_dir = absolute(plan["fit"])
        verify(hash_file(fit_dir / "run.json", cache) == plan["fit_sha256"], "fit manifest")
        training = read_json(fit_dir / "run.json")
        verify(training["physics"] == ref["physics"] and training["arm"] == mode, "fit identity")
        for trial in plan["trials"]:
            trained = training["trials"][trial["name"]]
            verify(
                trial["weights_sha"] == trained["final"]
                and trial["seed"] == trained["seed"]
                and trained["updates"] == training["updates"]
                and not trained["failed_at"],
                "fit checkpoint",
            )
    plan = plan["trials"] if isinstance(plan, dict) else plan
    expected_names = {f"{mode}_{seed}_{phase}" for seed in SEEDS for phase in PHASES}
    verify(len(plan) == len(expected_names) and {t["name"] for t in plan} == expected_names, f"{path} plan grid")
    verify(set(batch["trials"]) <= expected_names, f"{path} unexpected trial")
    items = []
    for trial in sorted(plan, key=lambda t: (t["seed"], t["name"])):
        name = trial["name"]
        weight = absolute(trial["weights"])
        verify(
            name == f"{mode}_{trial['seed']}_{name[-1]}"
            and trial["seed"] in SEEDS
            and weight.stem == name
            and not trial.get("fresh", False),
            f"{name} planned identity",
        )
        verify(hash_file(weight, cache) == trial["weights_sha"], f"{name} checkpoint file")
        entry = batch["trials"].get(name, {"status": "unrecorded"})
        verify(entry["status"] in ("complete", "failed", "unrecorded"), f"{path}/{name} trial status")
        if "directory" in entry:
            verify(
                Path(entry["directory"]).name == entry["directory"]
                and (entry["directory"] == name or entry["directory"].startswith(name + "-retry-")),
                f"{path}/{name} directory",
            )
        items.append((trial, weight, entry))
    return items, dict(
        path=str(batch_path.resolve()),
        sha256=hash_file(batch_path),
        plan=str(plan_path),
        plan_sha256=contract["plan_sha256"],
        contract=contract,
    )


def windows(site):
    days = SITES[site][-1]
    yield "full", slice(0, days)
    if site == "109":
        yield "fit", slice(0, 84)
        yield "rewet", slice(84, days)


def summarize_window(control, candidate, interval):
    """Recompute paired diagnostics within one observed, continuous window."""
    import numpy as np

    from .coupled_horizon import validate
    from .coupled_metrics import summarize

    _, x, xr, _, _ = control
    _, y, yr, _, _ = candidate
    x, y = ({k: v[interval] for k, v in f.items()} for f in (x, y))
    xr, yr = xr[interval], yr[interval]
    m = summarize(x, y)
    out = dict(first_day=xr[0]["day"], last_day=xr[-1]["day"], days=len(xr))
    for k in ("GPP", "NPP", "resp_maint", "resp_growth"):
        r, a = (np.array([row[k] for row in rows]) for rows in (xr, yr))
        gap = a - r
        out.update(
            {
                f"{k}_ref_gC_m2": float(r.sum()),
                f"{k}_alt_gC_m2": float(a.sum()),
                f"{k}_gap_gC_m2": float(gap.sum()),
                f"{k}_abs_daily_gap_gC_m2": float(abs(gap).sum()),
                f"{k}_daily_mae_gC_m2": float(abs(gap).mean()),
            }
        )
        if k in ("GPP", "NPP"):
            out.update(
                {
                    f"{k}_ref_zero_days": int((r == 0).sum()),
                    f"{k}_alt_zero_days": int((a == 0).sum()),
                    f"{k}_new_positive_days": int(((r <= 0) & (a > 0)).sum()),
                    f"{k}_lost_positive_days": int(((r > 0) & (a <= 0)).sum()),
                }
            )
    for k in ("AGB", "BGB"):
        r, a = xr[-1][k], yr[-1][k]
        out.update({f"{k}_ref_end_MgDM_ha": r, f"{k}_alt_end_MgDM_ha": a, f"{k}_end_gap_MgDM_ha": a - r})
    for name in ("latent", "sensible"):
        f = m["energy"][name]
        for key in ("mae", "rmse", "bias", "max_abs"):
            out[f"{name}_{key}_W_m2"] = f[key]
        for key in ("total_gap", "absolute_daily_gap", "absolute_step_gap"):
            out[f"{name}_{key}_MJ_m2"] = f[key]
    for name, f in m["water_mm"].items():
        for key in (
            "ref_total",
            "alt_total",
            "total_gap",
            "absolute_daily_gap",
            "absolute_step_gap",
            "peak_abs_cumulative_gap",
        ):
            out[f"{name}_{key}_mm"] = f[key]
        out[f"{name}_cancellation_fraction"] = f["cancellation_fraction"]

    supply, roots, limit = (m[k] for k in ("supply", "roots", "limit"))
    ptn = y["ptn"] - x["ptn"]
    out.update(
        supply_error_steps=supply["gate"]["steps"],
        supply_light_error_steps=supply["light_gate_steps"],
        missed_light_supply_steps=supply["missed_light_supply_steps"],
        false_light_supply_steps=supply["false_light_supply_steps"],
        humrel_mae=supply["mae"],
        root_support_error_steps=roots["support_error_steps"],
        root_support_error_day_ends=roots["support_error_day_ends"],
        root_support_missed_layer_steps=int(sum(roots["missed_layer_steps"])),
        root_support_false_layer_steps=int(sum(roots["false_layer_steps"])),
        limit_mae=limit["mae"],
        limit_positive_flip_steps=limit["positive_limit_flip"]["steps"],
        limit_positive_demand_flip_steps=limit["positive_limit_flip"]["positive_weight_error_steps"],
        limit_positive_flip_demand_fraction=limit["positive_limit_flip"]["fraction_of_weight"],
        limit_potential_weighted_mae=limit["potential_weighted_mae"],
        limit_potential_weighted_abs_gap_mm=limit["potential_weighted_abs_gap_mm"],
        surface_temp_rmse_K=m["energy"]["surface_temp_K"]["rmse"],
        soil_temp_rmse_K=float(np.sqrt(np.mean(ptn**2))),
        soil_temp_max_abs_K=float(abs(ptn).max()),
        final_mc_rmse_m3_m3=m["final_mc"]["rmse"],
        final_mc_max_abs_m3_m3=m["final_mc"]["max_abs"],
        final_mc_min_alt_m3_m3=float(y["final_mc"].min()),
        soil_storage_end_gap_mm=float(y["tmcint"][-1, -1] - x["tmcint"][-1, -1]),
        low_water_ref_steps=int(x["under"].sum()),
        low_water_alt_steps=int(y["under"].sum()),
    )
    for name, f, rows in (("ref", x, xr), ("alt", y, yr)):
        for key, value in validate(f, rows).items():
            out[f"closure_{name}_{key}"] = value
    return out


def collect(live):
    """Read and verify all planned trials. Failed/unrecorded entries stay visible."""
    cache, records, sources = {}, [], {}
    control_sources, weights = {}, {}
    for site in SITES:
        control_path = live / f"{site}-control"
        control = verify_run(control_path, site, "control")
        ref = control[0]
        verify(ref["weights"] is None and ref["weights_sha"] is None, f"{site} control weights")
        verify_control_source(site, ref, control[2], cache)
        control_sources[site] = dict(
            path=str(control_path.resolve()),
            manifest=control[3],
            daily=ref["daily"],
            frames=ref["frames"],
            identity={k: ref[k] for k in PAIR_KEYS},
            scripts=ref["scripts"],
        )
        for mode in MODES:
            batch_path = live / f"{site}-{mode}"
            items, source = verify_batch(batch_path, site, mode, ref, cache)
            source["trials"] = {}
            sources[f"{site}-{mode}"] = source
            script_identity = None
            for trial, weight, entry in items:
                name = trial["name"]
                identity = (str(weight), trial["weights_sha"])
                verify(weights.setdefault(name, identity) == identity, f"{name} cross-site weight")
                row = dict(
                    site=site,
                    mode=mode,
                    trial=name,
                    seed=trial["seed"],
                    phase=name[-1],
                    status=entry["status"],
                    weights_sha=trial["weights_sha"],
                )
                trial_source = dict(weights=str(weight), weights_sha=trial["weights_sha"], **entry)
                source["trials"][name] = trial_source
                if entry["status"] == "complete":
                    candidate = verify_run(batch_path / entry["directory"], site, mode, entry["manifest"])
                    verify_pair(control, candidate, site, trial, weight)
                    info = candidate[0]
                    if script_identity is None:
                        script_identity = info["scripts"]
                    verify(info["scripts"] == script_identity, f"{name} batch scripts")
                    trial_source.update(
                        daily=info["daily"], frames=info["frames"], scripts=info["scripts"], head=info["head"]
                    )
                    for scope, interval in windows(site):
                        records.append(
                            row
                            | dict(scope=scope, manifest=candidate[3])
                            | summarize_window(control, candidate, interval)
                        )
                else:
                    for scope, interval in windows(site):
                        records.append(
                            row
                            | dict(
                                scope=scope,
                                first_day=interval.start + 1,
                                last_day=interval.stop,
                                days=interval.stop - interval.start,
                                error=entry.get("error"),
                            )
                        )
    return dict(
        live=str(live.resolve()),
        units=(
            "All gaps are alt minus ref. Daily carbon flux sum and daily absolute gap are g C/m²; "
            "daily MAE is g C/m²/day. AGB/BGB use final day stocks (Mg dry matter/ha). "
            "Water is signed mm (dew may be negative); measured loss is bare + wet + transpiration + drain + runoff. "
            "Energy step errors are W/m², integrated gaps MJ/m². Soil temp is K, final_mc m³/m³. "
            "Closure suffix mm or gC denotes max absolute control-volume/identity error; lag fields use their native units. "
            "For 109 rewet, initial state inherits days 1–84. Zero days count exactly zero. "
            "Undefined fractions are null (empty CSV); failed/unrecorded trials have no metric values."
        ),
        controls=control_sources,
        batches=sources,
        rows=records,
        script_sha256=hash_file(Path(__file__)),
    )


def run(live, output):
    report = collect(live)
    output.mkdir(exist_ok=False, parents=True)
    (output / "live_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    records = report["rows"]
    fields = list(dict.fromkeys(key for row in records for key in row))
    with (output / "live_summary.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=10)
    args = parser.parse_args()
    pin(args.cpu)
    run(args.live, args.output)
