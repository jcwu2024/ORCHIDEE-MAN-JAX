"""Read matched +/-10% VCMAX25 trajectories and compare finite responses.

Each response is relative to the corresponding model's own 100% run. The
109 fit/rewet rows slice a continuous 101-day trajectory. 359 perturbed
controls are the verified daily-only delivery records. Missing/failed trials
remain in the table; undefined relative gaps are JSON null.
"""

import argparse
import csv
import json
import re
from pathlib import Path

from .delivery_capture import sha, verify
from .live_summary import (
    MODES,
    PAIR_KEYS,
    PHASES,
    SITES,
    absolute,
    hash_file,
    read_json,
    verify_batch,
    verify_control_source,
    verify_pair,
    verify_run,
    windows,
)
from .paired_cost import pin

PCTS = (90, 100, 110)
METRICS = {
    "GPP": "gC_m2",
    "NPP": "gC_m2",
    "resp_maint": "gC_m2",
    "resp_growth": "gC_m2",
    "AGB": "MgDM_ha",
    "BGB": "MgDM_ha",
}
COMMON = tuple(k for k in PAIR_KEYS if k not in ("parameters", "deck_sha256", "vcmax_scale"))


def scaled_deck(deck, params, pct):
    """Reproduce delivery_capture.prepare's only permitted parameter edit."""
    expected = list(params)
    expected[0] *= pct / 100
    text, n = re.subn(
        r"(?mi)^[ \t]*VCMAX25__00014[ \t]*=[^\r\n]*", f"VCMAX25__00014 = {expected[0]:.17g}", deck.decode()
    )
    verify(n == 1, "VCMAX25 deck occurrence")
    return text.encode(), expected


def verify_scaled_metadata(info, ref, deck, pct, path, *, legacy=False):
    generated, params = scaled_deck(deck, ref["parameters"], pct)
    verify(info["parameters"] == params and info["arjv"] == ref["arjv"], f"{path} scaled parameters")
    verify(
        (path / "used_run.def").read_bytes() == generated and info["deck_sha256"] == sha(generated),
        f"{path} VCMAX25-only deck",
    )
    keys = (
        ("site", "year", "initial_clock", "days", "checkpoint_sha256", "forcing_sha256", "runtime")
        if legacy
        else COMMON
    )
    for key in keys:
        verify(info[key] == ref[key], f"{path} identity: {key}")
    if not legacy:
        verify(info["vcmax_scale"] == pct / 100 and not info["fresh"], f"{path} scale")


def verify_days(rows, info):
    import numpy as np

    n = info["days"]
    verify(len(rows) == n and [r["day"] for r in rows] == list(range(1, n + 1)), "daily indices")
    verify([r["clock"] for r in rows] == [info["initial_clock"] + 48 * d for d in range(1, n + 1)], "daily clock")
    verify(all(np.isfinite([r[k] for k in METRICS]).all() for r in rows), "finite daily metrics")


def read_scaled(path, pct, baseline, mode, deck, expected_manifest=None):
    """Recompute live closure, verify original forcing, compare scaled deck."""
    import numpy as np

    from .coupled_horizon import read_run, validate
    from .decoder_weather import weather

    manifest = hash_file(path / "run.json")
    if expected_manifest is not None:
        verify(manifest == expected_manifest, f"{path} manifest")
    info, f, rows = read_run(path)
    ref, x, _, _, _ = baseline
    verify_scaled_metadata(info, ref, deck, pct, path)
    verify(info["mode"] == mode and info["scripts"] == ref["scripts"], f"{path} mode/scripts")
    verify_days(rows, info)
    verify(all(np.isfinite(v).all() for v in f.values()), f"{path} finite frames")
    np.testing.assert_array_equal(f["istp"], x["istp"])
    np.testing.assert_array_equal(f["weather"], weather(f))
    np.testing.assert_array_equal(f["weather"], x["weather"])
    for key in ("inlet_mc", "inlet_roots", "inlet_us", "limit", "humrel", "store_in"):
        np.testing.assert_allclose(f[key][0, 0], x[key][0, 0], rtol=0, atol=1e-12, err_msg=key)
    verify(("proposal" in f) == (mode != "control"), f"{path} network proposals")
    checks = validate(f, rows)
    verify(
        checks.keys() == info["closure"].keys()
        and np.isfinite(list(info["closure"].values())).all()
        and max(info["closure"].values()) < 1e-8,
        f"{path} recorded closure",
    )
    return info, f, rows, manifest, checks


def read_delivery(path, pct, baseline, deck):
    """359's archived reference perturbations have daily data, without live frames."""
    import numpy as np

    info = read_json(path / "run.json")
    raw = (path / "daily.jsonl").read_bytes()
    verify(info["daily_sha256"] == sha(raw), f"{path} daily digest")
    verify_scaled_metadata(info, baseline[0], deck, pct, path, legacy=True)
    rows = [json.loads(line) for line in raw.splitlines()]
    verify_days(rows, info)
    # These two carbon checks need daily data only. The old artifact cannot
    # establish water/heat closure or stepwise weather readbacks.
    npp = [r["GPP"] - r["resp_maint"] - r["resp_growth"] - r["NPP"] for r in rows]
    live = [
        r["biomass"] - r["previous_carbon"] - r["co2_to_bm"] + r["bm_to_litter"] + r["turnover_daily"] - r["NPP"]
        for r in rows
    ]
    np.testing.assert_array_equal([r["previous_carbon"] for r in rows[1:]], [r["biomass"] for r in rows[:-1]])
    checks = dict(npp_gC=float(np.max(np.abs(npp))), live_gC=float(np.max(np.abs(live))))
    verify(max(checks.values()) < 1e-8, f"{path} daily carbon closure")
    return info, None, rows, hash_file(path / "run.json"), checks


def verify_response_batch(path, site, mode, ref, pct, deck, original_plan, baseline_items, cache):
    """Verify the prespecified first-seed snapshots against the finished nine-plan."""
    batch_path = path / "batch.json"
    batch = read_json(batch_path)
    contract = batch["contract"]
    generated, _ = scaled_deck(deck, ref["parameters"], pct)
    expected = dict(
        site=site,
        mode=mode,
        days=ref["days"],
        vcmax_scale=pct / 100,
        rain=ref["rain"],
        checkpoint_sha256=ref["checkpoint_sha256"],
        forcing_sha256=ref["forcing_sha256"],
        # coupled_horizon.run_batch signs the unmodified input, then
        # prepare writes the effective, scaled deck in the output folder.
        deck_sha256=sha(deck),
        source_sha256=ref["runtime"]["source_sha256"],
    )
    verify({k: contract[k] for k in expected} == expected, f"{path} batch contract")
    verify((path / "used_run.def").read_bytes() == generated, f"{path} batch deck")
    plan_path = absolute(batch["plan"])
    verify(hash_file(plan_path, cache) == contract["plan_sha256"], f"{path} plan digest")
    plan = read_json(plan_path)
    verify(absolute(plan["fit"]) == absolute(original_plan["fit"]), f"{path} training fit directory")
    snapshot = plan["fit_snapshot"].encode("utf8")
    verify(sha(snapshot) == plan["fit_snapshot_sha256"], f"{path} fit snapshot digest")
    fit = json.loads(snapshot)
    schedule = dict(
        arm=mode,
        physics=ref["physics"],
        seeds=[17, 41, 83],
        fit_days=[84, 7],
        block_days=7,
        daily=400,
        updates=360,
        budget_cpu_s=12,
    )
    verify({k: fit[k] for k in schedule} == schedule, f"{path} fit snapshot schedule")
    names = {f"{mode}_17_{phase}" for phase in PHASES}
    trials = plan["trials"]
    verify(len(trials) == len(names) and {t["name"] for t in trials} == names, f"{path} first seed plan")
    verify(set(batch["trials"]) <= names, f"{path} unexpected trial")
    items = {}
    for trial in trials:
        name = trial["name"]
        original, weight, _ = baseline_items[name]
        actual = absolute(trial["weights"])
        trained = fit["trials"][name]
        verify(
            trial["seed"] == original["seed"] == trained["seed"] == 17
            and trial["weights_sha"] == original["weights_sha"] == trained["final"] == hash_file(actual, cache)
            and actual == weight
            and trained["updates"] == fit["updates"]
            and not trained["failed_at"]
            and not trial.get("fresh", False),
            f"{path}/{name} snapshot checkpoint",
        )
        entry = batch["trials"].get(name, {"status": "unrecorded"})
        verify(entry["status"] in ("complete", "failed", "unrecorded"), f"{path}/{name} status")
        if "directory" in entry:
            verify(
                Path(entry["directory"]).name == entry["directory"]
                and (entry["directory"] == name or entry["directory"].startswith(name + "-retry-")),
                f"{path}/{name} directory",
            )
        items[name] = (trial, weight, entry)
    return items, dict(
        path=str(batch_path.resolve()),
        sha256=hash_file(batch_path),
        contract=contract,
        plan=str(plan_path),
        plan_sha256=contract["plan_sha256"],
        fit_snapshot_sha256=plan["fit_snapshot_sha256"],
    )


def run_source(path, run):
    info, _, _, manifest, checks = run
    return dict(
        path=str(path.resolve()),
        manifest=manifest,
        site=info["site"],
        year=info["year"],
        initial_clock=info["initial_clock"],
        days=info["days"],
        physics=info.get("physics"),
        daily=info.get("daily", info.get("daily_sha256")),
        frames=info.get("frames"),
        parameters=info["parameters"],
        arjv=info["arjv"],
        deck_sha256=info["deck_sha256"],
        checkpoint_sha256=info["checkpoint_sha256"],
        forcing_sha256=info["forcing_sha256"],
        scripts=info.get("scripts"),
        runtime=info["runtime"],
        closure=checks,
    )


def _relative(value, reference):
    return value / abs(reference) if reference else None


def summarize_metric(ref, alt, metric, interval):
    """One metric, own-baseline signed changes and the symmetric contrast."""
    import numpy as np

    def series(rows):
        return np.array([r[metric] for r in rows[interval]], dtype=float) if rows is not None else None

    def aggregate(values):
        return float(values[-1] if metric in ("AGB", "BGB") else values.sum())

    r, a = ({k: series(v) for k, v in runs.items()} for runs in (ref, alt))
    out = {}
    for prefix, data in (("ref", r), ("alt", a)):
        base = data[100]
        for pct, values in data.items():
            if values is None:
                continue
            out[f"{prefix}_{pct}"] = aggregate(values)
            if metric in ("GPP", "NPP"):
                out[f"{prefix}_{pct}_zero_days"] = int((values == 0).sum())
            if pct != 100 and base is not None:
                change = aggregate(values - base)
                out[f"{prefix}_change_{pct}"] = change
                out[f"{prefix}_change_{pct}_fraction_of_abs_base"] = _relative(change, aggregate(base))
                if metric in ("GPP", "NPP"):
                    out[f"{prefix}_{pct}_zero_to_nonzero_days"] = int(((base == 0) & (values != 0)).sum())
                    out[f"{prefix}_{pct}_nonzero_to_zero_days"] = int(((base != 0) & (values == 0)).sum())
                    out[f"{prefix}_{pct}_gained_positive_days"] = int(((base <= 0) & (values > 0)).sum())
                    out[f"{prefix}_{pct}_lost_positive_days"] = int(((base > 0) & (values <= 0)).sum())
        if data[90] is not None and data[110] is not None:
            out[f"{prefix}_amplitude_110_minus_90"] = aggregate(data[110] - data[90])

    # Compare daily perturbation effects and their aggregates. If a run fails,
    # the available absolute trajectory and other contrast still remain.
    for label, upper, lower in (("90", 90, 100), ("110", 110, 100), ("amplitude", 110, 90)):
        if any(v is None for v in (r[upper], r[lower], a[upper], a[lower])):
            continue
        reference, candidate = r[upper] - r[lower], a[upper] - a[lower]
        error = candidate - reference
        gap = aggregate(error)
        out[f"response_gap_{label}"] = gap
        out[f"relative_response_gap_{label}"] = _relative(gap, aggregate(reference))
        out[f"daily_response_mae_{label}"] = float(np.abs(error).mean())
        out[f"daily_response_abs_sum_{label}"] = float(np.abs(error).sum())
        if metric in ("GPP", "NPP"):
            r_switch = (r[upper] != 0).astype(int) - (r[lower] != 0).astype(int)
            a_switch = (a[upper] != 0).astype(int) - (a[lower] != 0).astype(int)
            out[f"zero_switch_mismatch_days_{label}"] = int((r_switch != a_switch).sum())
    return out


def collect(live, delivery):
    cache, sources, records = {}, {}, []
    canonical_weights, canonical_scripts = {}, None
    for site in SITES:
        controls = {}
        reference = {}
        control_path = live / f"{site}-control"
        control = verify_run(control_path, site, "control")
        verify_control_source(site, control[0], control[2], cache)
        if canonical_scripts is None:
            canonical_scripts = control[0]["scripts"]
        verify(control[0]["scripts"] == canonical_scripts, f"{site} cross-site control scripts")
        verify_days(control[2], control[0])
        verify(control[0]["weights"] is None and control[0]["weights_sha"] is None, f"{site} control weights")
        deck = (control_path / "used_run.def").read_bytes()
        controls[100] = run_source(control_path, control)
        reference[100] = control[2]
        for pct in (90, 110):
            path = (
                live / "response" / f"{site}-control-{pct}"
                if site == "109"
                else delivery / "control" / "359" / str(pct)
            )
            if (path / "run.json").is_file():
                candidate = (
                    read_scaled(path, pct, control, "control", deck)
                    if site == "109"
                    else read_delivery(path, pct, control, deck)
                )
                if site == "109":
                    verify(candidate[0]["weights"] is None and candidate[0]["weights_sha"] is None, "control weights")
                controls[pct] = run_source(path, candidate)
                reference[pct] = candidate[2]
            else:
                controls[pct] = dict(path=str(path.resolve()), status="unrecorded")
                reference[pct] = None
        sources[site] = dict(controls=controls, batches={})
        for mode in MODES:
            base_path = live / f"{site}-{mode}"
            items, provenance = verify_batch(base_path, site, mode, control[0], cache)
            baseline_items = {trial["name"]: (trial, weight, entry) for trial, weight, entry in items}
            for trial, weight, _ in items:
                identity = (weight, trial["weights_sha"])
                name = trial["name"]
                verify(canonical_weights.setdefault(name, identity) == identity, f"{name} cross-site weights")
            original_plan = read_json(absolute(provenance["plan"]))
            verify("fit" in original_plan and "fit_sha256" in original_plan, f"{base_path} finished fit plan")
            batches = {100: (baseline_items, base_path)}
            sources[site]["batches"][mode] = {100: provenance}
            for pct in (90, 110):
                path = live / "response" / f"{site}-{mode}-{pct}"
                selected, provenance = verify_response_batch(
                    path, site, mode, control[0], pct, deck, original_plan, baseline_items, cache
                )
                batches[pct] = selected, path
                sources[site]["batches"][mode][pct] = provenance
            for phase in PHASES:
                name = f"{mode}_17_{phase}"
                candidate_rows, trial_info = {}, {}
                base_run = None
                # Independent trajectories. If 100% failed, verify the two
                # successful perturbations against known baseline metadata.
                for pct in (100, 90, 110):
                    selected, path = batches[pct]
                    trial, weight, entry = selected[name]
                    trial_info[pct] = dict(
                        status=entry["status"],
                        directory=entry.get("directory"),
                        error=entry.get("error"),
                        weights=str(weight),
                        weights_sha=trial["weights_sha"],
                    )
                    candidate_rows[pct] = None
                    if entry["status"] != "complete":
                        continue
                    run_path = path / entry["directory"]
                    if pct == 100:
                        run = verify_run(run_path, site, mode, entry["manifest"])
                        verify_pair(control, run, site, trial, weight)
                        verify(run[0]["scripts"] == control[0]["scripts"], f"{run_path} control scripts")
                        verify_days(run[2], run[0])
                        base_run = run
                    else:
                        run = read_scaled(
                            run_path, pct, base_run if base_run is not None else control, mode, deck, entry["manifest"]
                        )
                        info = run[0]
                        verify(
                            info["seed"] == trial["seed"]
                            and info["weights_sha"] == trial["weights_sha"]
                            and absolute(info["weights"]) == weight,
                            f"{run_path} weights",
                        )
                    candidate_rows[pct] = run[2]
                    trial_info[pct].update(run_source(run_path, run))
                # All completed candidate scripts must agree, even when the
                # middle trajectory is missing.
                scripts = [v["scripts"] for v in trial_info.values() if v["status"] == "complete"]
                verify(all(s == scripts[0] for s in scripts), f"{site}/{name} scripts")
                for pct, info in trial_info.items():
                    group = sources[site]["batches"][mode][pct]
                    group.setdefault("trials", {})[name] = info
                for scope, interval in windows(site):
                    base_row = dict(
                        site=site,
                        mode=mode,
                        trial=name,
                        seed=17,
                        phase=phase,
                        scope=scope,
                        first_day=interval.start + 1,
                        last_day=interval.stop,
                    )
                    for pct in PCTS:
                        base_row.update(
                            {
                                f"ref_status_{pct}": "complete" if reference[pct] is not None else "unrecorded",
                                f"alt_status_{pct}": trial_info[pct]["status"],
                                f"alt_error_{pct}": trial_info[pct]["error"],
                            }
                        )
                    for metric, unit in METRICS.items():
                        records.append(
                            base_row
                            | dict(metric=metric, unit=unit)
                            | summarize_metric(reference, candidate_rows, metric, interval)
                        )
    return dict(
        live=str(live.resolve()),
        delivery=str(delivery.resolve()),
        sources=sources,
        rows=records,
        script_sha256=hash_file(Path(__file__)),
        definitions=(
            "Flux aggregates sum daily GPP, NPP and respiration in g C/m²; AGB/BGB are last-day stocks "
            "in Mg dry matter/ha. Signed changes are each run's 90 or 110 minus its own 100; amplitudes 110 minus 90. "
            "Relative own-baseline changes divide by the absolute baseline aggregate. "
            "Response gap = alternative change minus reference change; relative gaps divide by the absolute "
            "reference change, with null for zero denominators. Daily response MAE and absolute sum compare daywise "
            "changes including daily biomass stocks; zero switches count exact zero/nonzero transition disagreement. "
            "109 rewet inherits days 1–84. 359 reference 90/110 has daily carbon evidence and forcing receipts "
            "but no half-hour frames. These are finite perturbations, not infinitesimal gradients."
        ),
    )


def run(live, delivery, output):
    report = collect(live, delivery)
    output.mkdir(exist_ok=False, parents=True)
    (output / "live_response.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    fields = list(dict.fromkeys(k for row in report["rows"] for k in row))
    with (output / "live_response.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["rows"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("live", "delivery", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=8)
    args = parser.parse_args()
    pin(args.cpu)
    run(args.live, args.delivery, args.output)
