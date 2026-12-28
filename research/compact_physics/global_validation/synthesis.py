"""Summarize the paired and unpaired physical evidence with explicit denominators.

Rows are station counts, not area weights. Full JAX, historical C108 and paper
references are distinct series. A threshold for displaying a tail does not
authorize using the output as a teacher.
"""

import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import baseline, evidence, history, identity, ledger, oracle, platforms, references
from . import inventory as inv

HISTPIN = "4097b325d7e4028ddff253c3c14f64246630d3ad6a1f4abf03850f1bc680cdc3"
PRIOR = "3cbd8307f02139ecfb95d705caf953a4bb5ce1b9724897ca50a6ab9262d9d39e"
CHECK = "fd21bac1c0640cb7e8bc2bc2e685bb8bfa350fcd7ca3436d37930b26b7aa92de"
STOCK = ("AGB", "BGB")
FLUX = ("GPP", "NPP")
DAILY = (*FLUX, *STOCK, "resp_maint", "resp_growth", "biomass", "co2_to_bm", "bm_to_litter", "turnover_daily")
STAGES = (
    "completed",
    "physical_exit",
    "forcing_excluded",
    "task_error",
    "audit_failed",
    "sealed_awaiting_checks",
    "not_started",
    "started_no_terminal",
)
PERCENTILES = (0, 50, 90, 95, 99, 100)


def history_arrays(batch):
    d = batch / "review/history"
    h = json.loads(inv.pinned(d / "index.json", HISTPIN))
    verify(h["tree"] == history.TREE and h["training"] is False and not h["eligible_as_current"], "historical boundary")
    result = {}
    for role, r in h["roles"].items():
        x = baseline.array(inv.pinned(d / (role + ".npz"), r["pin"]))
        verify(len(x["site"]) == r["count"] and role in ("train", "dev"), "historical role")
        for i, s in enumerate(x["site"]):
            verify(s not in result, "duplicate history")
            result[str(s)] = (role, x["means"][i], x["ends"][i], str(x["platform"][i]))
    return result


def old_batches(root):
    text = inv.git("show", inv.BASE + ":" + inv.PKG.as_posix() + "/READINESS_SITES.tsv")
    verify(sha(text) == PRIOR, "historical eligibility")
    older = {x["site"]: x for x in csv.DictReader(text.decode().splitlines(), delimiter="\t")}
    verify(len(older) == 451 and sum(x["d9"] == "included" for x in older.values()) == 363, "training roster")
    old = json.loads(inv.pinned(root / inv.ROOT / "20261228-compact-eight/review/annual-01.json", inv.OCT))
    verify(old["candidate"] == inv.RC and not (old["release"] or old["training_ready"]), "eight uses")
    view = {}
    for s, r in older.items():
        if r["process_view"] == "1":
            verify(r["strict"] == "passed" and r["read_2_35_50"] == "1", "legacy read")
            view[s] = "readiness"
    verify(len(view) == 7, "prior")
    for s, r in old["sites"].items():
        c = r["control"]
        verify(
            s in older
            and s not in view
            and not (r["release"] or r["training_ready"])
            and c["targets"] == 22538750
            and c["changed"] == [0, 0]
            and c["cross"]["passed"],
            "reader proof",
        )
        view[s] = "eight"
    verify(len(view) == 15, "previous native readback")
    return older, view


def quantiles(values):
    if not values:
        return {"n": 0}
    x = np.asarray(values, dtype=np.float64)
    verify(x.ndim == 1 and np.isfinite(x).all(), "invalid sample")
    return dict(
        n=len(x),
        mean=float(x.mean()),
        **{f"p{p}": float(t) for p, t in zip(PERCENTILES, np.percentile(x, PERCENTILES), strict=True)},
    )


def delta_scan(trial, other):
    """Directional errors use the two separately computed increments, including the source's signs."""
    verify(trial.shape == other.shape == (50, 2) and np.isfinite(trial - other).all(), "endpoints")
    end = trial - other
    a = np.vstack([np.zeros(2), trial])
    b = np.vstack([np.zeros(2), other])
    inc, base = np.diff(a, axis=0), np.diff(b, axis=0)
    d = inc - base
    net = [x[-1] - x[35] for x in (a, b)]
    return dict(
        end=end[-1],
        inc2010=d[-1],
        peak_end=abs(end).max(0),
        peak_inc=abs(d).max(0),
        year_peak_end=1961 + abs(end).argmax(0),
        year_peak_inc=1961 + abs(d).argmax(0),
        net15=net[0] - net[1],
        net15_flipped=np.sign(net[0]) != np.sign(net[1]),
        annual_flips=(np.sign(inc[1:]) != np.sign(base[1:])).sum(0),
        net49=end[-1] - end[0],
        growth5_peak=abs((a[5:] - a[:-5]) - (b[5:] - b[:-5])).max(0),
    )


def by_series(record, tag, x):
    for k, v in x.items():
        for field, n in zip(STOCK, v.tolist(), strict=True):
            record[f"{tag}_{k}_{field}"] = n


def use(r):
    """Describe evidence, including disagreement between independent gates."""
    if r["status"] != "completed":
        return r["status"]
    match = r["pairs"]
    if r.get("needs_driver_resolution"):
        return "weather_mismatch"
    if not r["paper_annual"]:
        return "paper_disagrees"
    if match == "divergence":
        return "full_disagrees"
    if match == "partial_pair":
        return "paper_and_partial" if r["daily_ok"] and not (r["bad_dec"] or r["bad_phase"]) else "partial_disagrees"
    if match == "no_current_full":
        return "paper_only"
    verify(match in ("strict", "D7_only", "D7_biomass_only"), "unknown evidence")
    return match


def first_failure(m):
    """Distinguish a mask flip from the largest absolute residual that day."""
    first = m["first_daily"]
    verify(first["triggered"] and first["day"] == m["daily"]["first_failed_day"], "not a failed day")
    excess = [k for k, x in zip(DAILY, first["delta"]) if abs(x) > 1e-8]
    flip = m["first_zero"] == first["day"]
    verify(len(first["delta"]) in (6, 10) and (flip or excess), "daily gate mismatch")
    return dict(
        daily_first_largest_field=DAILY[first["column"]],
        daily_first_excess_fields=" ".join(excess),
        daily_first_zero_toggle=flip,
    )


def enrich(r, d, f, older, views, legacy, full):
    s = r["site"]
    valid = r["integrated"]
    m = d.get("match", {})
    r["use"] = use(r)
    r["old_train"] = None if s not in older else ("included" if older[s]["d9"] == "included" else "excluded")
    r["old_reason"] = older[s]["d9"] if s in older else None
    r["old_obstacle"] = older[s]["obstacle"] if s in older else None
    r["reader_evidence"] = views.get(s)
    r["origin_for_current"] = ("full_research" if r["paper_full_annual"] else "diagnostic_only") if full else "absent"
    r["strict_research_readback"] = bool(r["simultaneous_strict"] and s in views)
    r["has_current_pair"] = bool(m)
    r["pair_has_paper_qualified_reference"] = bool(m and r["paper_full_annual"])
    r["scope_50y"] = "current_10" if r["full_fields"] == 10 else "current_6" if r["full_fields"] == 6 else "missing"
    r["needs_daily_state_10"] = r["full_fields"] != 10
    r["needs_independent_half_hour"] = True
    r["platforms"] = (r["compact_host"] + " vs " + r["full_host"]) if m else None
    r["daily_first_largest_field"] = None
    r["daily_first_excess_fields"] = None
    r["daily_first_zero_toggle"] = None
    r["warm_or_transition"] = (
        ("hydro" if r["hydro_steps"] else ("thermal_band" if r["thermal_steps"] else "no_thermal_band"))
        if valid
        else None
    )
    if legacy:
        verify(legacy[0] == r["role"] != "test", "role")
    else:
        verify(r["role"] == "test" and not full, "physical only")
        r["paper_C108"] = None
    if valid:
        verify(r["switch_bitwise_values"] == 3275529 and r["clock"] == 876000, "not a complete control")
        if r["signed_record"]:
            verify(r["signed_negative_gpp"] == r["neg"] and r["signed_invalid"] == 0, "signed GPP")
        else:
            verify(r["site"] == "101.0-117.0" and not r["full_strict"], "missing signed record")
    if r["reader_evidence"]:
        verify(r["evidence_scope"] == r["reader_evidence"], "historical readback")
    if full:
        r["full_annual_passes"] = full["score"]["annual"]
        r["full_series_passes"] = full["score"]["series"]
        r["full_paper_first"] = full["score"]["first"]
        for j, k in enumerate(STOCK):
            r["native_paper_end_" + k] = float(full["end"][-1, j] - f[2][-1, j])
        if r.get("first_reason") and d.get("event_match"):
            v = d["event_match"]
            r["ref_event_gpp"] = v["reference"][0]
            for j, k in enumerate(STOCK):
                r["ref_event_" + k] = v["reference"][j + 2]
    if legacy:
        r["C108_host"] = legacy[3]
    if not valid:
        return
    trial = np.asarray(d["ends"])
    for j, k in enumerate(STOCK):
        r["net49_" + k] = float(trial[-1, j] - trial[0, j])
        r["start_end1961_" + k] = float(trial[0, j])
        r["end1995_" + k] = float(trial[34, j])
        r["end2009_" + k] = float(trial[-2, j])
        r["paper_end2010_" + k] = float(f[2][1, j])
        r["paper_end2009_" + k] = float(f[2][0, j])
        r["paper_increment2010_" + k] = float(f[2][1, j] - f[2][0, j])
        r["paper_growth_sign_flipped_" + k] = bool(
            np.sign(np.diff(trial[-2:, j])[0]) != np.sign(np.diff(f[2][:, j])[0])
        )
    for j, k in enumerate(oracle.FIELDS):
        score = d["paper"]
        for name in ("annual_by_field", "year", "peak", "peak_signed", "nrmse", "bias"):
            r[f"paper_{name}_{k}"] = score[name][j]
    if legacy:
        by_series(r, "old", delta_scan(trial, legacy[2]))
        for j, k in enumerate(STOCK):
            r["C108_paper_end_" + k] = float(legacy[2][-1, j] - f[2][-1, j])
    if full:
        verify(m and f[0] == r["role"], "missing independent pair")
        independent = full["end"]
        np.testing.assert_array_equal(independent, m["endpoints"])
        y = delta_scan(trial, independent)
        by_series(r, "current", y)
        for key, direct in (
            ("end", "end_delta"),
            ("net15", "net15"),
            ("peak_end", "end_peak"),
            ("peak_inc", "inc_peak"),
            ("growth5_peak", "growth5_peak"),
        ):
            np.testing.assert_allclose(y[key], m[direct], atol=1.0e-11, rtol=0)
        if r["daily_first"]:
            r.update(first_failure(m))
        for j, k in enumerate(DAILY[: r["full_fields"]]):
            r[f"daily_over_{k}"] = m["over_by_field"][j]
            r[f"daily_max_day_{k}"] = m["max_day"][j]
            r[f"daily_peak_{k}"] = m["daily"]["by_field"][k]
        for j, k in enumerate(FLUX):
            r["daily_mae_" + k] = m["flux_mae"][j]
            r["annual_flux_delta_peak_" + k] = float(abs(np.asarray(m["flux"])[:, j]).max())
        if m["research"]:
            v = m["research"]
            r["D7_max_scaled"] = v["scaled"]
            r["D7_max_daily"] = v["max_daily"]
            for k, x in v["boundary"].items():
                r["D7_" + k] = x
            for k, x in zip(("GPP", "NPP", "resp_maint", "resp_growth"), v["annual_abs_flux"], strict=True):
                r["annual_sum_of_abs_daily_delta_peak_" + k] = x
        r["bad_full_boundary"] = sum(m.get(k) or 0 for k in ("origin_bad", "jan_bad", "dec_bad", "phase_bad"))
        r["bad_strict_daily"] = not m["daily"]["passed"]
        r["bad_strict_state"] = r["bad_full_boundary"] > 0
        r["first_bad_boundary_group"] = " ".join(map(str, m["first_bad_boundary"])) if m["first_bad_boundary"] else None


def series(s, role, compact, paper, old, full):
    """All years are proper station-calendar keys. Missing comparisons are blank."""
    means = {"paper": paper[1]}
    ends = {}
    if compact:
        means["compact"] = np.asarray(compact["means"])
        ends["compact"] = np.asarray(compact["ends"])
    if old:
        means["C108"], ends["C108"] = old[1:3]
    if full:
        means["full"], ends["full"] = full["means"], full["end"]
    increments = {tag: np.diff(x, axis=0, prepend=np.zeros((1, 2))) for tag, x in ends.items()}
    for i, y in enumerate(oracle.YEARS):
        result = dict(site=s, role=role, year=y, clock=17520 * (i + 1))
        for tag, data in means.items():
            for j, k in enumerate(oracle.FIELDS):
                result[tag + "_mean_" + k] = data[i, j]
        for tag, data in ends.items():
            for j, k in enumerate(STOCK):
                result[tag + "_end_" + k] = data[i, j]
                result[tag + "_growth_" + k] = increments[tag][i, j]
                result[tag + "_rolling5_" + k] = data[i, j] - (data[i - 5, j] if i > 4 else 0.0) if i >= 4 else None
        for tag, flux in (("compact", compact.get("annual_flux")), ("full", full.get("flux"))):
            if flux is None:
                continue
            for j, k in enumerate((*FLUX, "resp_maint", "resp_growth")):
                result[tag + "_total_" + k] = flux[i][j]
        if y in (2009, 2010):
            for j, k in enumerate(STOCK):
                result["paper_end_" + k] = paper[2][y - 2009, j]
                if y == 2010:
                    result["paper_growth_" + k] = paper[2][1, j] - paper[2][0, j]
        yield result


def full_arrays(batch, pop):
    dest = batch / "review/oracles"
    h = json.loads(inv.pinned(dest / "verified.json", references.ORACLES))
    valid = json.loads(inv.pinned(dest / "current-full.json", h["current"]))
    marker = json.loads(inv.pinned(batch / "review/secondary.json", CHECK))
    records = {}
    for s, r in valid["sites"].items():
        meta, daily = baseline.native(batch, pop[s])
        pair = marker["primary"][s]
        verify(pair["daily"] == meta["daily"] and pair["gate"] == r["passed"], "main comparison")
        records[s] = dict(
            means=np.asarray(valid["annual"][s]),
            end=daily[364::365, 2:4].copy(),
            score=r,
            flux=daily[:, [0, 1, 4, 5]].reshape(50, 365, 4).sum(1),
        )
    return records


def describe(rows):
    n = len(rows)
    live = [x for x in rows if x["integrated"]]
    both = [x for x in rows if x["has_current_pair"]]
    eligible = [x for x in both if x["full_strict"] is not None]
    stats = ledger.stats(rows)
    return dict(
        n=n,
        **{stage: stats["status"].get(stage, 0) for stage in STAGES},
        raw_snow=sum(x["first_snow"] is not None for x in rows),
        air_le_273=sum(x["first_air"] is not None for x in rows),
        stop_leaf=stats["exits"].get("leaf_floor", 0),
        stop_soil=stats["exits"].get("soil_at_or_below_zero", 0),
        stop_year_ice=stats["exits"].get("icy_year_boundary", 0),
        negative_days=sum(x["neg"] for x in live),
        negative_sites=stats["negative_day_sites"],
        hydro_sites=stats["hydro_sites"],
        thermal_sites=stats["thermal_sites"],
        full_10=sum(x["full_fields"] == 10 for x in rows),
        full_6=sum(x["full_fields"] == 6 for x in rows),
        n_strict=len(eligible),
        strict_output_only=stats["full_strict_pass"],
        n_same_input=sum(x["same_input_pair"] for x in eligible),
        mismatched_input=sum(x["needs_driver_resolution"] for x in eligible),
        strict=sum(x["simultaneous_strict"] for x in eligible),
        same_input_D7=sum(x["simultaneous_d7"] for x in eligible),
        daily_10=sum(x["daily_ok"] for x in eligible),
        zero_flip_stations=sum(x["zero_flips"] > 0 for x in both),
        state_10=sum(x["bad_full_boundary"] == 0 for x in eligible),
        n_D7=sum(x["d7_processes"] and x["d7_biomass"] for x in eligible),
        n_biomass=sum(x["d7_biomass"] for x in eligible),
        n_process=sum(x["d7_processes"] for x in eligible),
        paper_ok=stats["paper_pass"],
        paper_fail=len(live) - stats["paper_pass"],
        paper_total=sum(x["paper_points"] for x in live),
        paper_max_abs_end_AGB=max((abs(x["paper_end_delta_AGB"]) for x in live), default=None),
        paper_max_abs_end_BGB=max((abs(x["paper_end_delta_BGB"]) for x in live), default=None),
        paper_and_D7=sum(x["paper_annual"] and x["d7_processes"] and x["d7_biomass"] for x in eligible),
        paper_and_strict=sum(x["paper_annual"] and x["simultaneous_strict"] for x in eligible),
        same_sign_2010=sum(not any(r["paper_growth_sign_flipped_" + k] for k in STOCK) for r in live),
        paper_end_above_1=sum(any(abs(x["paper_end_delta_" + k]) > 1 for k in STOCK) for x in live),
        previous_reader=sum(x["reader_evidence"] is not None for x in rows),
        strict_reader=sum(x["strict_research_readback"] for x in rows),
        certified_50y_supervision=sum(x["certified_50y_supervision"] for x in rows),
    )


def bin_of(x, levels):
    return int(np.searchsorted(levels, x, side="left"))


def groups(rows):
    yield dict(group="all", level="all", **describe(rows))
    for group, attr in (
        ("isolation", "role"),
        ("old_train", "old_train"),
        ("old_reason", "old_reason"),
        ("usda", "usda"),
        ("platform", "platforms"),
        ("source", "evidence_scope"),
        ("full_scope", "scope_50y"),
        ("paper_full_annual", "paper_full_annual"),
        ("paper_annual", "paper_annual"),
        ("C108_paper", "paper_C108"),
        ("temperature_response", "warm_or_transition"),
        ("pairs", "pairs"),
        ("evidence", "use"),
        ("latitude_deg", lambda x: x["latitude"]),
        ("longitude_bin_start", lambda x: (x["longitude"] + 180) // 30 * 30 - 180),
        (
            "min_air_K_le",
            lambda x: ("273.15", "274.15", "278.15", "283.15", "288.15", ">288.15")[
                bin_of(x["raw_min_K"], [273.15, 274.15, 278.15, 283.15, 288.15])
            ],
        ),
        (
            "annual_rain_mm_le",
            lambda x: ("500", "1000", "1500", "2000", "2500", "3000", ">3000")[
                bin_of(x["rain_mm_yr"], [500, 1000, 1500, 2000, 2500, 3000])
            ],
        ),
        ("negative_daily_gpp", lambda x: x["neg"] > 0 if x["integrated"] else None),
        (
            "no_daylight_supply_days_le",
            lambda x: (
                ("0", "365", "1825", "3650", ">3650")[bin_of(x["dry_days"], [0, 365, 1825, 3650])]
                if x["integrated"]
                else None
            ),
        ),
        ("D7_eligible_full", lambda x: x["paper_full_annual"] if x["full_strict"] is not None else None),
    ):
        g = defaultdict(list)
        for r in rows:
            k = attr(r) if callable(attr) else r[attr]
            if k is not None:
                g[k].append(r)
        for name, subset in sorted(g.items()):
            yield dict(group=group, level=name, **describe(subset))


def distributions(rows):
    pooled = {}
    keys = (
        "end_AGB",
        "end_BGB",
        "net49_AGB",
        "net49_BGB",
        "net_1996_2010_AGB",
        "net_1996_2010_BGB",
        "growth_2010_AGB",
        "growth_2010_BGB",
        "min_gpp",
        "min_npp",
        "min_leaf",
        "min_root",
        "min_soil_K",
        "min_surface_K",
        "dry_days",
        "dry_flips",
        "inactive_roots",
        "root_switches",
        "neg",
        "neg_years",
        "zero",
        "thermal_steps",
        "hydro_steps",
        "surface_steps",
        "negative_intervals",
        "zero_supply_intervals",
        "max_soil",
        "max_canopy",
        "max_energy",
        "max_evaporation",
        "max_live_gC",
        "max_npp_gC",
        "zero_flips",
        "daily_over",
        "bad_origin",
        "bad_jan",
        "bad_dec",
        "bad_phase",
        "bad_dec95",
        "bad_jan96",
        "paper_points",
        "paper_series",
    )
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        pooled[k] = quantiles(vals)
    cols = ["paper_end_delta_" + k for k in STOCK] + ["paper_increment2010_delta_" + k for k in STOCK]
    cols += [p + k for p in ("paper_peak_", "paper_bias_", "paper_nrmse_") for k in oracle.FIELDS]
    cols += [
        p + k
        for p in (
            "current_end_",
            "current_peak_end_",
            "current_peak_inc_",
            "current_net15_",
            "current_net49_",
            "current_growth5_peak_",
            "old_end_",
            "old_peak_end_",
            "old_peak_inc_",
            "old_net15_",
            "old_net49_",
            "old_growth5_peak_",
            "native_paper_end_",
            "C108_paper_end_",
        )
        for k in STOCK
    ]
    cols += [
        p + k for p in ("daily_mae_", "full_daily_rmse_", "full_cumulative_", "annual_flux_delta_peak_") for k in FLUX
    ]
    cols += ["daily_peak_" + k for k in DAILY]
    for key in cols:
        vals = [(r[key], r["site"]) for r in rows if r.get(key) is not None]
        if not vals:
            continue
        signed = np.array([t[0] for t in vals])
        worst = vals[int(abs(signed).argmax())]
        pooled["abs_" + key] = dict(
            **quantiles(abs(signed).tolist()), peak=worst[1], signed_peak=worst[0], signed_mean=float(signed.mean())
        )
    return pooled


def totals(rows, all_data):
    done = [r for r in rows if r["integrated"]]
    strict = [r for r in rows if r["full_strict"] is not None]
    valid = [r for r in rows if r["has_current_pair"]]
    result = ledger.stats(rows)
    result["counts"] = describe(rows)
    result["evidence"] = dict(Counter(r["use"] for r in rows))
    result["full_by_paper"] = dict(Counter(f"{r['paper_full_annual']}/{r['paper_annual']}" for r in valid))
    result["joint"] = dict(Counter(f"day={r['daily_ok']}/boundary={not r['bad_strict_state']}" for r in strict))
    result["nonpositive_events"] = {
        k: sum(r.get(k) or 0 for r in done)
        for k in ("neg", "zero", "signed_negative_root", "signed_root_floor", "signed_reserve_floor")
    }
    result["reused"] = dict(Counter(r["evidence_scope"] for r in done))
    result["status_new"] = dict(Counter(r["status"] for r in rows if r["route"] == "new"))
    result["restarts"] = sum(r["switch_bitwise_values"] for r in done)
    result["signed"] = sum(r["signed_record"] for r in done)
    result["independent_paper"] = dict(Counter(str(r["paper_full_annual"]) for r in rows if r["full_source"]))
    result["old_by_paper"] = dict(
        Counter(f"{r['paper_C108']}/{r['paper_annual']}" for r in done if r["paper_C108"] is not None)
    )
    result["strict_by_native_paper"] = dict(Counter(f"{r['paper_full_annual']}/{r['pairs']}" for r in strict))
    matched = [r for r in strict if r["same_input_pair"]]
    result["identity"] = dict(
        source=identity.PIN,
        compared=len(strict),
        aligned=len(matched),
        first_day_mismatch={r["site"]: r["first_day_failed_years"] for r in strict if not r["same_input_pair"]},
        classes=dict(Counter(r["pairs"] for r in matched)),
        platforms=dict(Counter(r["platforms"] for r in matched)),
        annual=dict(Counter(f"{r['paper_full_annual']}/{r['paper_annual']}" for r in matched)),
        zero_mismatch=sum(r["zero_flips"] for r in matched),
        daily_pass=sum(r["daily_ok"] for r in matched),
        state_pass=sum(not r["bad_strict_state"] for r in matched),
        joint=dict(Counter(f"day={r['daily_ok']}/boundary={not r['bad_strict_state']}" for r in matched)),
    )
    result["closure_peaks"] = {}
    for key in ("soil", "canopy", "evaporation", "energy", "live_gC", "npp_gC"):
        if done:
            peak = max(done, key=lambda r: r["max_" + key])
            result["closure_peaks"][key] = dict(site=peak["site"], value=peak["max_" + key])
    result["dry_mask"] = sum(r["dry_days"] for r in done)
    result["thermal_intervals"] = {
        k: sum(r[k] for r in done) for k in ("thermal_steps", "hydro_steps", "surface_steps")
    }
    result["direction"] = {}
    for k in STOCK:
        previous = [r for r in done if r["paper_C108"] is not None]
        result["direction"][k] = dict(
            old_annual_flips=sum(r["old_annual_flips_" + k] for r in previous),
            old_annual_sites=sum(r["old_annual_flips_" + k] > 0 for r in previous),
            old_net15_flips=sum(r["old_net15_flipped_" + k] for r in previous),
            old_annual_count=len(previous) * 49,
            full_annual_flips=sum(r["current_annual_flips_" + k] for r in valid),
            full_annual_sites=sum(r["current_annual_flips_" + k] > 0 for r in valid),
            full_net15_flips=sum(r["current_net15_flipped_" + k] for r in valid),
            full_annual_count=len(valid) * 49,
            paper_growth2010_flips=sum(r["paper_growth_sign_flipped_" + k] for r in done),
            compact_negative_net15=sum(r["net_1996_2010_" + k] < 0 for r in done),
            compact_annual_count=49 * len(done),
            compact_negative_increment=sum(
                int(np.count_nonzero(np.asarray(all_data[r["site"]]["annual"])[1:, STOCK.index(k)] < 0)) for r in done
            ),
        )
    result["tails"] = {}
    for metric in (
        "paper_end_delta",
        "paper_increment2010_delta",
        "paper_peak",
        "current_end",
        "current_net15",
        "current_peak_end",
        "current_peak_inc",
        "old_end",
        "old_net15",
    ):
        x = [max(abs(r[metric + "_" + k]) for k in STOCK) for r in rows if r.get(metric + "_AGB") is not None]
        result["tails"][metric] = dict(
            n=len(x), **{f"above_{a}": sum(v > a for v in x) for a in (0.001, 0.1, 1, 5, 10)}
        )
    if strict:
        result["full_only"] = dict(
            n=len(strict),
            d7_both=sum(r["d7_biomass"] and r["d7_processes"] for r in strict),
            any_zero_flips=sum(r["zero_flips"] > 0 for r in strict),
            zero_flips=sum(r["zero_flips"] for r in strict),
            over_days=sum(r["daily_over"] for r in strict),
            day_fields={k: sum(r["daily_over_" + k] for r in strict) for k in DAILY},
            bad={
                key: sum(r["bad_" + key] > 0 for r in strict)
                for key in ("origin", "jan", "dec", "phase", "dec95", "jan96")
            },
            state_per_station=dict(Counter(k for r in strict for k in all_data[r["site"]]["match"]["failed_fields"])),
        )
    result["paper_annual"] = {
        k: dict(
            n=50 * len(done),
            passed=sum(r["paper_annual_by_field_" + k] for r in done),
            series=sum(abs(r["paper_bias_" + k]) <= 1.0e-3 and r["paper_nrmse_" + k] <= 1.0e-3 for r in done),
        )
        for k in oracle.FIELDS
    }
    return result


def assemble(root, batch, watch, final):
    rows, checked, finish = ledger.matrix(batch, watch, final)
    p = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))["sites"]
    refs = baseline.oracles(batch)
    previous = history_arrays(batch)
    full = full_arrays(batch, p)
    older, views = old_batches(root)
    drivers = identity.verified(batch)
    linked = platforms.verified(batch)
    verify({r["site"] for r in rows if r["role"] == "train"} == set(older), "D9 legacy")
    for r in rows:
        s = r["site"]
        identity.apply(r, drivers.get(s))
        cross = linked.get(s)
        if cross and r["integrated"]:
            verify(cross["linux_record"] == r["compact_digest"] and r["role"] == "train", "physical coverage")
        r["aux_weather_mismatch_years"] = int(cross["whole_half_changed_years"]) if cross else None
        r["aux_initial_changed"] = int(cross["changed_values"]) if cross else None
        r["aux_physical_input"] = cross["comparison"] if cross else None
        r["cross_platform_review"] = bool(cross and cross["comparison"] == "inputs_only")
        enrich(r, checked.get(s, {}), refs[s], older, views, previous.get(s), full.get(s))

    def sequence(selection):
        for r in selection:
            s = r["site"]
            yield from series(
                s, r["role"], checked[s] if r["integrated"] else {}, refs[s], previous.get(s), full.get(s, {})
            )

    return rows, checked, finish, sequence


def year_file(iterator):
    header = ["site", "role", "year", "clock"]
    for name in ("compact", "paper", "full", "C108"):
        header.extend(name + "_mean_" + k for k in oracle.FIELDS)
        for k in STOCK:
            header.extend([name + "_end_" + k, name + "_growth_" + k])
            if name != "paper":
                header.append(name + "_rolling5_" + k)
        if name in ("compact", "full"):
            header.extend(name + "_total_" + k for k in (*FLUX, "resp_maint", "resp_growth"))
    stream = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, compresslevel=2) as out,
        io.TextIOWrapper(out, encoding="utf-8", newline="") as w,
    ):
        writer = csv.DictWriter(w, fieldnames=header, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(iterator)
    return stream.getvalue()


def summary(root, batch, path, dest, final=False, annual=True):
    raw = path.read_bytes()
    rows, checked, finish, series_source = assemble(root, batch, raw.decode("utf-8-sig"), final)
    dest.mkdir(exist_ok=True)
    pins = {}

    def emit(name, data):
        pins[name] = evidence.write_once(dest / name, data)

    stats = totals(rows, checked)
    emit("stations-669.tsv", ledger.table(rows))
    emit("groups.tsv", ledger.table(list(groups(rows))))
    emit("distributions.json", ledger.dump(distributions(rows)))
    limits = [r for r in rows if r["first_reason"] or r["status"] in ("task_error", "audit_failed")]
    if limits:
        emit("boundaries.tsv", ledger.table(limits))
    primary = [r for r in rows if r["full_source"]]
    verify(len(primary) == 65 and all(r["role"] != "test" for r in primary), "current inventory")
    emit("current-65.tsv", ledger.table(primary))
    tail = [
        r
        for r in rows
        if r["integrated"]
        and (
            not r["paper_annual"]
            or r["needs_driver_resolution"]
            or r["pairs"] in ("divergence", "D7_biomass_only")
            or r["use"] == "partial_disagrees"
            or max(abs(r["paper_end_delta_" + k]) for k in STOCK) > 1
        )
    ]
    if tail:
        emit(
            "investigate.tsv",
            ledger.table(sorted(tail, key=lambda r: -max(abs(r["paper_end_delta_" + k]) for k in STOCK))),
        )
    gaps = [r for r in rows if r["needs_daily_state_10"]]
    emit("reference-gaps.tsv", ledger.table(gaps))
    emit("input-review.tsv", ledger.table([r for r in rows if r["needs_driver_resolution"]]))
    by_role = {}
    for role in ledger.ROLES:
        subset = [r for r in rows if r["role"] == role]
        by_role[role] = describe(subset)
        if annual:
            f = year_file(series_source(subset))
            verify(gzip.decompress(f).count(b"\n") == len(subset) * 50 + 1, "incomplete annual panel")
            emit(role + "-years.tsv.gz", f)
    report = dict(
        plan=inv.PLAN,
        candidate=inv.RC,
        gate=evidence.GATE,
        base=evidence.INITIAL,
        continuation=evidence.RECOVERY,
        main=CHECK,
        auxiliary=platforms.PIN,
        historical=HISTPIN,
        source=path.name,
        source_pin=sha(raw),
        final=final,
        files=pins,
        roles=by_role,
        ranks=finish,
        decisions=stats,
        train=False,
        release=False,
        assimilation=False,
    )
    emit("summary.json", ledger.dump(dict(report, files=dict(pins))))
    print(dest, pins["summary.json"], stats["status"], stats["evidence"], stats["paper_compared"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "path", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--final", action="store_true")
    p.add_argument("--skip-years", action="store_true")
    a = p.parse_args()
    summary(a.root, a.batch, a.path, a.dest, a.final, not a.skip_years)
