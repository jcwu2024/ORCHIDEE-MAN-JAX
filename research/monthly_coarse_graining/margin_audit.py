"""Audit margin training, conditional forecasts and paired live trajectories.

All differences are candidate minus live control. Fluxes are mm/step, GPP and
carbon are gC/m2, temperatures K, energy fluxes W/m2. This is an evidence audit,
not another model run. The live comparison contains only seed 17.
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .coupled_horizon import compare, read_run, validate, zero_check
from .delivery_capture import sha, verify
from .margin_check import profile_comparison, validate_fit

SITES = {"109": 101, "359": 7}
GROUPS = "CPR"
REPORT_SCRIPT_SHA = "fc997304b45f92d73998f9d791511df4e5848a5eea2b4453899d4106b2c19da1"


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    data = path.read_bytes()
    return json.loads(data, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))), sha(data)


def check_conditional_csv(folder, trials):
    """Recompute every flat row and paired median from the recorded JSON."""
    with (folder / "trials.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {
        (name, site, period): values
        for name, run in trials.items()
        for site, periods in run.items()
        for period, values in periods.items()
    }
    verify(
        len(rows) == len(expected) and len({(r["trial"], r["site"], r["period"]) for r in rows}) == len(expected),
        "conditional CSV rows",
    )
    for row in rows:
        key = (row["trial"], row["site"], row["period"])
        verify(key in expected and row["status"] == "scored", "conditional CSV key or status")
        for field, value in expected[key].items():
            verify(
                (value is None and row[field] == "")
                or (value is not None and np.isclose(float(row[field]), value, rtol=1e-13, atol=1e-13)),
                "conditional CSV " + field,
            )
    with (folder / "paired.csv").open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    verify(
        len(pairs) == 40 and len({(r["group"], r["site"], r["period"], r["seed"]) for r in pairs}) == 40,
        "conditional paired rows",
    )
    for row in pairs:
        verify(row["group"] in ("P-C", "R-C") and row["status"] == "scored", "conditional pair status")
        group = row["group"][0]
        site, period = row["site"], row["period"]
        for field in expected["feedback_17_C", site, period]:
            if field == "days":
                continue
            diffs = []
            for seed in (17, 41, 83):
                a = expected[f"feedback_{seed}_C", site, period][field]
                b = expected[f"feedback_{seed}_{group}", site, period][field]
                diffs.append(None if a is None or b is None else b - a)
            if row["seed"] == "median":
                value = statistics.median(diffs) if all(v is not None for v in diffs) else None
            else:
                verify(row["seed"] in ("17", "41", "83"), "conditional seed")
                value = diffs[(17, 41, 83).index(int(row["seed"]))]
            verify(
                (value is None and row[field] == "")
                or (value is not None and np.isclose(float(row[field]), value, rtol=1e-13, atol=1e-13)),
                "conditional pair " + field,
            )


def training(base, source, physics):
    """Check frozen inputs, all traces and weights, and independent C control."""
    folder = base / "fit"
    info, digest = _read(folder / "run.json")
    for site, item in zip(SITES, info["inputs"], strict=True):
        verify(file_sha(source / f"{site}-boundary" / "run.json") == item["capture"], "capture identity " + site)
        verify(file_sha(source / "verified" / f"{site}.npz") == item["labels"], "labels identity " + site)
    info, checked = validate_fit(folder, info["inputs"], physics)
    verify(checked == digest and info["environment"]["PJRT_NPROC"] == "1", "fit identity or PJRT")
    profile = profile_comparison(folder, info, base.parent / "active_profile_20261219/matched-full-long")
    # The earlier multi-threaded C shares an initial state, not a final trajectory.
    schedule = json.loads((folder / "schedule.json").read_bytes())
    previous = schedule["trials"]["feedback_17_C"]
    previous_dir = Path(info["fit"])
    old_trace_path = previous_dir / "feedback_17_C_trace.npy"
    old_weight_path = previous_dir / "feedback_17_C.npz"
    verify(
        file_sha(old_trace_path) == previous["trace"] and file_sha(old_weight_path) == previous["final"],
        "older multi-thread C fingerprints",
    )
    old_trace = np.load(old_trace_path, allow_pickle=False)[:, :7]
    new_trace = np.load(folder / "feedback_17_C_trace.npy", allow_pickle=False)[:, [0, 1, 3, 4, 5, 6, 7]]
    verify(old_trace.shape == new_trace.shape == (360, 7), "older C trace shape")
    mismatch = np.argwhere(old_trace != new_trace)
    from .active_profile import compare_arrays

    with (
        np.load(old_weight_path, allow_pickle=False) as old,
        np.load(folder / "feedback_17_C.npz", allow_pickle=False) as new,
    ):
        weight_difference = compare_arrays([old[f"arr_{i}"] for i in range(13)], [new[f"arr_{i}"] for i in range(13)])
    older_c = dict(
        old_trace_sha256=previous["trace"],
        old_final_sha256=previous["final"],
        new_trace_sha256=info["trials"]["feedback_17_C"]["trace"],
        new_final_sha256=info["trials"]["feedback_17_C"]["final"],
        trace=compare_arrays([old_trace], [new_trace]),
        weight=weight_difference,
        first_different_update=int(mismatch[0, 0] + 1) if len(mismatch) else None,
    )
    receipt, receipt_hash = _read(base / "report/run.json")
    verify(
        receipt["fit_sha256"] == digest
        and receipt["schedule_sha256"] == info["schedule_snapshot"]
        and receipt["identity"]["physics"] == physics
        and not receipt["failures"],
        "conditional report identity",
    )
    verify(receipt["profile_comparison"] == profile, "independent profile reproduction")
    verify(file_sha(Path(__file__).with_name("margin_check.py")) == REPORT_SCRIPT_SHA, "conditional scoring source")
    verify(
        set(receipt["trials"]) == {f"feedback_{s}_{g}" for s in (17, 41, 83) for g in GROUPS},
        "conditional report completeness",
    )
    for name, trial in receipt["trials"].items():
        verify(set(trial) == set(SITES), f"conditional site {name}")
        for site, periods in trial.items():
            expected = {"fit": 84, "rewet": 17, "later": 264, "full": 365} if site == "109" else {"full": 7}
            verify(set(periods) == set(expected), f"conditional periods {name} {site}")
            for k, n in expected.items():
                value = periods[k]
                verify(
                    value["days"] == n and value["infeasible_steps"] == 0 and value["max_balance_mm"] < 1e-8,
                    f"conditional failure {name} {site} {k}",
                )
    check_conditional_csv(base / "report", receipt["trials"])
    annual, annual_hash = _read(base.parent / "annual_horizon_20261219/109-boundary/run.json")
    annual_dir = base.parent / "annual_horizon_20261219/109-boundary"
    verify(
        receipt["annual"]["capture"] == annual_hash
        and annual["frames"] == receipt["annual"]["frames"]
        and file_sha(annual_dir / "stages.npz") == annual["frames"]
        and file_sha(annual_dir / "days.jsonl") == annual["daily"]
        and file_sha(annual_dir / "used_run.def") == annual["deck_sha256"],
        "annual data fingerprint",
    )
    return (
        info,
        receipt,
        dict(
            fit_sha256=digest,
            report_sha256=receipt_hash,
            schedule_sha256=info["schedule_snapshot"],
            annual_sha256=annual_hash,
            profile=profile,
            earlier_multithread_c=older_c,
            report_script_sha256=REPORT_SCRIPT_SHA,
        ),
    )


def _daily(ref, alt, ref_rows, alt_rows, site, group):
    rows = []
    for day in range(len(ref_rows)):
        row = dict(site=site, group=group, day=day + 1, clock=int(ref["istp"][day, -1]))
        for key in ("bare", "wet", "transpir", "gpp", "drain", "runoff"):
            row[f"{key}_ref"] = float(ref[key][day].sum())
            row[f"{key}_alt"] = float(alt[key][day].sum())
            row[f"{key}_gap"] = row[f"{key}_alt"] - row[f"{key}_ref"]
        for key in ("GPP", "NPP", "resp_maint", "resp_growth", "AGB", "BGB", "biomass"):
            row[key + "_gap"] = float(alt_rows[day][key] - ref_rows[day][key])
        light = ref["swdown"][day] > 1e-8
        supply_ref, supply_alt = (f["humrel"][day] > 1e-8 for f in (ref, alt))
        mismatch = (ref["roots"][day] > 0) != (alt["roots"][day] > 0)
        row.update(
            light_gate_steps=int(((supply_ref != supply_alt) & light).sum()),
            missed_light_steps=int((supply_ref & ~supply_alt & light).sum()),
            false_light_steps=int((~supply_ref & supply_alt & light).sum()),
            wrong_root_steps=int(mismatch.any(axis=-1).sum()),
            wrong_root_end=int(mismatch[-1].any()),
            under_steps=int(alt["under"][day].sum()),
            end_storage_gap_mm=float(alt["tmcint"][day, -1] - ref["tmcint"][day, -1]),
            mc_rmse=float(np.sqrt(np.mean((alt["final_mc"][day] - ref["final_mc"][day]) ** 2))),
        )
        rows.append(row)
    for key in ("bare", "wet", "transpir", "gpp", "drain", "runoff"):
        cumulative = np.cumsum([row[key + "_gap"] for row in rows])
        for row, value in zip(rows, cumulative, strict=True):
            row[key + "_cumulative_gap"] = float(value)
    return rows


def audit_site(base, source, site, fit, plan):
    """Validate paired input identity and independently recompute closure and error."""
    from .fit_water import scripts

    live = base / "live"
    ref_path = live / f"{site}-control"
    ref, reference, rows = read_run(ref_path)
    n = SITES[site]
    verify(
        ref["days"] == n
        and ref["mode"] == "control"
        and ref["seed"] == 17
        and not ref["fresh"]
        and ref["vcmax_scale"] == 1.0
        and ref["rain"] == [1.0, 1, 1],
        "control mode",
    )
    verify(ref["scripts"] == scripts(list(ref["scripts"])), "control source hashes")
    verify(
        file_sha(ref["restart"]) == ref["checkpoint_sha256"] and file_sha(ref["forcing"]) == ref["forcing_sha256"],
        "forcing and restart fingerprint",
    )
    expected = fit["inputs"][list(SITES).index(site)]
    for a, b in (
        ("checkpoint_sha256", "restart"),
        ("forcing_sha256", "forcing"),
        ("initial_clock", "clock"),
        ("deck_sha256", "deck"),
    ):
        verify(ref[a] == expected[b], f"fit and live {site} {a}")
    verify(
        ref["physics"] == fit["physics"] and ref["runtime"]["backend"] == "cpu" and ref["runtime"]["x64"],
        "live physical environment",
    )
    np.testing.assert_array_equal(reference["istp"].ravel(), ref["initial_clock"] + np.arange(1, n * 48 + 1))
    control_closure = validate(reference, rows)
    verify(control_closure == ref["closure"], "control closure receipt")
    zero = zero_check(base.parents[3], site, rows)
    verify(zero == ref["zero_change"] and zero["days"] == n, "control zero-change receipt")
    batch_path = live / f"{site}-feedback" / "batch.json"
    batch, batch_hash = _read(batch_path)
    contract = batch["contract"]
    verify(
        contract["plan_sha256"] == file_sha(base / "cpr17.json")
        and contract["site"] == site
        and contract["days"] == n
        and contract["mode"] == "feedback"
        and contract["rain"] == ref["rain"]
        and contract["vcmax_scale"] == 1.0,
        "batch contract",
    )
    for key in ("checkpoint_sha256", "forcing_sha256", "deck_sha256"):
        verify(contract[key] == ref[key], "batch identity " + key)
    verify(contract["source_sha256"] == ref["runtime"]["source_sha256"], "batch physical source")
    verify(set(batch["trials"]) == {f"feedback_17_{g}" for g in GROUPS}, "batch trials")
    outcomes, daily, summary = {}, [], []
    plan_entries = {row["name"]: row for row in plan["trials"]}
    for group in GROUPS:
        key = f"feedback_17_{group}"
        entry = batch["trials"][key]
        path = batch_path.parent / key
        verify(
            entry["status"] == "complete"
            and entry["directory"] == key
            and file_sha(path / "run.json") == entry["manifest"],
            f"batch manifest {key}",
        )
        alt, model, model_rows = read_run(path)
        weight = fit["trials"][key]["final"]
        verify(
            not fit["trials"][key]["failed_at"]
            and alt["weights_sha"] == weight == plan_entries[key]["weights_sha"]
            and file_sha(base / "fit" / f"{key}.npz") == weight
            and alt["seed"] == 17
            and alt["mode"] == "feedback"
            and not alt["fresh"],
            f"checkpoint identity {key}",
        )
        verify(
            Path(alt["weights"]).resolve()
            == (base / "fit" / f"{key}.npz").resolve()
            == Path(plan_entries[key]["weights"]).resolve(),
            f"checkpoint path {key}",
        )
        verify(
            alt["scripts"] == ref["scripts"]
            and alt["runtime"] == ref["runtime"]
            and alt["vcmax_scale"] == ref["vcmax_scale"]
            and alt["rain"] == ref["rain"],
            "paired runtime",
        )
        for field in (
            "physics",
            "site",
            "year",
            "checkpoint_sha256",
            "forcing_sha256",
            "deck_sha256",
            "parameters",
            "arjv",
            "initial_clock",
            "days",
        ):
            verify(ref[field] == alt[field], f"pair {key} {field}")
        np.testing.assert_array_equal(model["istp"].ravel(), ref["initial_clock"] + np.arange(1, n * 48 + 1))
        for name in ("inlet_mc", "inlet_roots", "inlet_us", "limit", "humrel", "store_in", "gpp", "bare", "transpir"):
            np.testing.assert_allclose(reference[name][0, 0], model[name][0, 0], atol=1e-12, rtol=0, err_msg=name)
        verify(int(model["under"].sum()) == alt["under_steps"], "low-water count")
        result = compare(ref_path, path)
        verify(
            result["closure"]["reference"] == ref["closure"] and result["closure"]["alternative"] == alt["closure"],
            "recorded closure",
        )
        result["manifest_sha256"] = entry["manifest"]
        result["weight_sha256"] = weight
        result["wall_s"] = alt["wall_s"]
        result["cpu_s"] = alt["cpu_s"]
        result["peak_mib"] = alt["peak_mib"]
        result["low_water_days"] = int(model["under"].any(axis=1).sum())
        wrong = np.any((reference["roots"] > 0) != (model["roots"] > 0), axis=-1)
        index = np.argwhere(wrong)
        result["first_root_mismatch"] = (
            dict(day=int(index[0, 0] + 1), half_hour=int(index[0, 1] + 1)) if len(index) else None
        )
        series = _daily(reference, model, rows, model_rows, site, group)
        for field in ("bare", "wet", "transpir", "drain", "runoff"):
            np.testing.assert_allclose(
                series[-1][field + "_cumulative_gap"], result["water_mm"][field]["total_gap"], rtol=1e-11, atol=1e-11
            )
        np.testing.assert_allclose(
            series[-1]["gpp_cumulative_gap"], result["gpp_gC_m2"]["total_gap"], rtol=1e-11, atol=1e-11
        )
        daily.extend(series)
        summary.append(
            dict(
                site=site,
                group=group,
                days=n,
                weight_sha256=weight,
                mc_rmse=result["final_mc"]["rmse"],
                root_days=result["roots"]["support_error_day_ends"],
                first_root_day=result["first_root_mismatch"]["day"] if result["first_root_mismatch"] else None,
                light_gate_steps=result["supply"]["light_gate_steps"],
                missed_light_steps=result["supply"]["missed_light_supply_steps"],
                false_light_steps=result["supply"]["false_light_supply_steps"],
                low_water_steps=result["low_water_steps"][1],
                low_water_days=result["low_water_days"],
                **{
                    k + "_gap_mm": result["water_mm"][k]["total_gap"]
                    for k in ("bare", "wet", "transpir", "drain", "runoff")
                },
                gpp_gap=result["gpp_gC_m2"]["total_gap"],
                npp_gap=result["alternative"]["NPP"] - result["reference"]["NPP"],
                end_storage_gap_mm=series[-1]["end_storage_gap_mm"],
                soil_temperature_rmse=result["soil_temperature_rmse"],
                cpu_s=alt["cpu_s"],
                wall_s=alt["wall_s"],
                peak_mib=alt["peak_mib"],
            )
        )
        outcomes[key] = result
    return (
        dict(
            control_manifest_sha256=file_sha(ref_path / "run.json"),
            batch_sha256=batch_hash,
            zero_change=zero,
            control_closure=control_closure,
            trials=outcomes,
            control_cost={k: ref[k] for k in ("cpu", "cpu_s", "wall_s", "peak_mib")},
        ),
        daily,
        summary,
    )


def csv_write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    from .paired_cost import pin

    proc = pin(20)
    import jax

    verify(
        os.getenv("PJRT_NPROC") == "1"
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and proc.cpu_affinity() == [20],
        "audit environment",
    )
    start = time.perf_counter()
    physics = subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip()
    fit, conditional, provenance = training(args.base, args.source, physics)
    plan, plan_sha = _read(args.base / "cpr17.json")
    verify(
        plan["fit_sha256"] == provenance["fit_sha256"]
        and {x["name"] for x in plan["trials"]} == {f"feedback_17_{g}" for g in GROUPS},
        "plan identity",
    )
    results, daily, summary = {}, [], []
    for site in SITES:
        results[site], d, s = audit_site(args.base, args.source, site, fit, plan)
        daily.extend(d)
        summary.extend(s)
    report = dict(
        command=sys.argv,
        python=sys.executable,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=physics,
        audit_script_sha256=file_sha(__file__),
        cpu=20,
        backend=jax.default_backend(),
        x64=jax.config.x64_enabled,
        environment={
            k: os.getenv(k) for k in ("PJRT_NPROC", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        },
        provenance=provenance,
        plan_sha256=plan_sha,
        conditional=conditional["trials"],
        conditional_note="prescribed exchange, 3 paired seeds; not independent coupled prediction",
        live_note="independent live control vs CPR seed 17 only; signed candidate minus control",
        sites=results,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=time.perf_counter() - start,
    )
    verify(report["peak_mib"] < 1536, "audit memory cap")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    csv_write(args.output / "daily.csv", daily)
    csv_write(args.output / "summary.csv", summary)
    (args.output / "artifacts.json").write_text(
        json.dumps(
            {name: file_sha(args.output / name) for name in ("run.json", "daily.csv", "summary.csv")},
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps(dict(summary=summary, peak_mib=report["peak_mib"], wall_s=report["wall_s"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "source", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
