"""Assemble research evidence only. Never register, select for training or issue a teacher.

Inputs are the separately signed survey, cold label audit and native readback.
The short windows are not additive to a model run. The original 95 rows are
kept apart from two training controls and their four altered parameter arms.
"""

import argparse
import csv
import io
import json
import re
from collections import Counter

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..winter import annual
from ..winter import records as winter
from . import cohort, judge, native_index, records

OLD_FULL = "dca52ad5c0d73ebfd2511d595b72597391a184a9d29f841007721b90f7acaffa"
DRAIN = "b34fb19465bdcfdc0739e06a09eba70a914770ae6a856924584da5f71c06ea89"
STANDARDS = ("annual_pass", "series_pass", "paper_ok", "paired", "d7_same_input")


def pinned(tag, key):
    label, digest = tag.split(":")
    verify(re.fullmatch(key + "-[0-9]{2}", label) and re.fullmatch("[0-9a-f]{64}", digest), "source")
    folder = judge.ROOT / label
    doc = records.data(folder / "report.json", digest)
    verify(not doc["release"] and not doc["training"], "diagnostic only")
    return folder, doc


def table(path, token):
    data = path.read_bytes()
    verify(sha(data) == token, "table")
    return csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t")


def verified(folder, info):
    entries = {}
    for role in cohort.ROLES:
        name = role + "/cases.json"
        if name not in info["files"]:
            continue
        evidence = records.data(folder / name, info["files"][name])
        for key, entry in evidence.items():
            verify(key not in entries and cohort.roster()[key]["role"] == role, "role")
            entries[key] = entry
    rows = []
    for source in ("stations.tsv", "controls.tsv"):
        for row in table(folder / source, info["files"][source]):
            key = row["key"]
            case = cohort.roster()[key]
            verify(
                row["role"] == case["role"]
                and row["group"] == case["group"]
                and row["teacher"] == "False"
                and (source == "controls.tsv") == (case["group"] == "control"),
                "case",
            )
            r = entries.get(key, {})
            verify((row.get("receipt") or None) == r.get("sealed"), "seal")
            rows.append((row, r))
    verify(len(rows) == 101 and {row["key"] for row, _ in rows} == set(cohort.roster()), "missing case")
    return rows


def forward(row):
    if row["program"] == "physical_exit":
        return "isolate_balance" if row["new_reason"] in ("bad_soil", "bad_snow", "bad_combined") else "isolate_physics"
    if row["program"] != "complete":
        return "unfinished"
    if row["key"] in cohort.PERTURB:
        return "perturbation_only"
    if row["paper_ok"] != "True":
        return "paper_departure"
    if row["paired"] == "True":
        return "paper_and_native"
    if row.get("d7_same_input") == "True":
        return "paper_and_d7_only"
    if row["paired"] == "False":
        return "paper_native_unresolved"
    return "paper_only"


def endpoint_summary(row, record):
    """Keep the four original tests, December biomass, and changes on distinct scales."""
    if row["program"] != "complete":
        verify("paper" not in record and not row["paper_ok"], "prefix is not a fifty-year test")
        return {}
    score = record["paper"]
    counts = dict(zip(judge.oracle.FIELDS, score["annual_by_field"], strict=True))
    verify(sum(counts.values()) == int(row["annual_pass"]) and str(score["passed"]) == row["paper_ok"], "paper score")
    errors = [k for k, n in counts.items() if n < 50]
    details = dict(
        annual_over_fields=",".join(errors),
        annual_biomass_over=bool(set(errors).intersection(("AGB", "BGB"))),
        **{
            k: row[k]
            for k in ("paper_first", "paper_first_fields", "paper_series_fields", "paper_n_years", "paper_last15")
        },
    )
    for i, k in enumerate(("AGB", "BGB")):
        details.update(
            {
                k + "_annual_over": 50 - counts[k],
                k + "_peak_mean_gap": score["peak_signed"][i],
                k + "_peak_mean_year": score["year"][i],
                k + "_dec2010": row[k],
                k + "_dec2010_gap": row["paper_" + k + "_gap"],
                k + "_net15": row["delta15_" + k],
                k + "_net49": row["net49_" + k],
            }
        )
    return details


def native_comparison(row, pair, prior):
    """For full JAX versus the paper, compare to the old audited score too."""
    key = row["key"]
    score = pair["full_paper"]
    historical = None
    if row["group"] != "control":
        r = prior[key]
        verify(row["role"] == r["role"] in ("train", "dev") and row["usda"] == r["usda"], "historical role")
        historical = (
            int(r["annual"]) == score["annual"]
            and int(r["series"]) == score["series"]
            and r["first"] == row["native_onset"]
            and r["first_fields"] == row["native_onset_fields"]
            and r["passed"] == str(score["passed"])
        )
    worst = pair["states"]["worst"]
    out = dict(
        key=key,
        role=row["role"],
        platform=pair["platform"],
        source=pair["reference"],
        first_day_driver_years=len(pair["first_weather_differences"]),
        driver_fields=",".join(sorted({k for fields in pair["first_weather_differences"].values() for k in fields})),
        numeric=pair["numeric"],
        paired=pair["matched"],
        daily_over=pair["daily"]["over_days"],
        daily_first=pair["daily"]["first_failed_day"],
        gpp_sign_changes=pair["use_budget"]["signs"],
        state_over=pair["states"]["over"],
        mask_changes=pair["states"]["mask"],
        peak_state=worst["worst"],
        peak_year=worst["year"],
        peak_scale=worst["scaled"],
        d7_aligned=row["d7_same_input"],
        compact_annual=row["annual_pass"],
        compact_sequence=row["series_pass"],
        full_annual=score["annual"] if score else None,
        full_sequence=score["series"] if score else None,
        compact_onset=row["paper_first"],
        compact_fields=row["paper_first_fields"],
        native_onset=row["native_onset"],
        native_fields=row["native_onset_fields"],
        historical_check=historical,
    )
    for when, flags in pair["states"]["leaf_endpoints"].items():
        for name, event in flags.items():
            out[f"{when}_{name}_mismatches"] = len(event["mismatch_years"])
    first = pair.get("first_difference")
    if first:
        out.update(
            first_daily_year=first["year"],
            first_daily_doy=first["day"],
            leaf_before_daily_gap=first["leaf_previous"],
            sign_changed_at_first_daily_gap=first["sign_changed"],
            native_gpp=first["native"][0],
            compact_gpp=first["compact"][0],
            native_maintenance=first["native"][4],
            compact_maintenance=first["compact"][4],
        )
    for i, name in enumerate(("AGB", "BGB")):
        out.update(
            {
                name + "_end_gap": pair["terminal_gap"][i],
                name + "_peak_dec_gap": pair["use_budget"]["changes"][1][i],
                name + "_growth_gap_peak": pair["growth"]["1"]["peak"][i],
                name + "_growth_sign_flips": pair["growth"]["1"]["signs_changed"][i],
                name + "_net15_gap": pair["growth"]["15"]["effect_last"][i],
                name + "_net49_gap": pair["growth"]["49"]["effect_last"][i],
            }
        )
    return out


def cold(row, label, readout, pair, *, linux=False):
    """Two full years only. Never fill missing fields from a different comparison."""
    key = row["key"]
    verify(
        key in cohort.WITNESSES
        and row["role"] == "train"
        and label["receipt"] == row["receipt"]
        and not label["teacher"],
        "witness",
    )
    c = label.get("returned_cache") or {}
    stats = dict(
        key=key,
        d10_cache=c.get("samples") == 901550,
        switch=label["switch_exact"],
        prefix=label["prefix_exact"],
        snow_input=c.get("raw_snow_steps"),
        snow_only_steps=c.get("snow_only_steps"),
        snow_only_mm=c.get("snow_only_mm"),
        snow_mm=c.get("snow_mm"),
        rain_mm=c.get("rain_mm"),
        rain_decode_peak_mm=c.get("rain_decode_peak_mm"),
        melt_mm=label.get("melt_mm"),
        sublimation_mm=label.get("sublimation_mm"),
        max_swe_mm=label.get("max_swe_mm"),
        end_swe_mm=label.get("end_swe_mm"),
        layer_steps=label.get("snow_layer"),
        network_snow=c.get("network_snow_channel"),
        continuous_reference=False,
        supervision_ok=None,
        teacher=False,
    )
    if key in (cohort.WARM, cohort.NATURAL) and not linux:
        original = label["independent"]
        years = [original]
        stats["reference"] = original["reference"]["platform"]
        mismatch = {y: fields for y, fields in pair["first_weather_differences"].items() if int(y) < 1963}
        stats["driver_first_day_mismatches"] = len(mismatch)
        stats["driver_details"] = ",".join(sorted(y + "/" + k for y, fields in mismatch.items() for k in fields))
        stats["daily_over"] = label["days_vs_native"]["over_days"]
        stats["zero_day_mismatch"] = label["days_vs_native"]["zero_mismatch"]
    else:
        cases = [v for v in readout["checks"].values() if v["site"] == key and not v["pilot"] and not v["late"]]
        if not cases:
            return stats
        (trial,) = cases
        verify(
            trial["compact"] == row["receipt"]
            and trial["ctrl_exact"]
            and trial["resumed"]["clock"] == 17520
            and set(trial["coverage"]) == {"1961", "1962"},
            "two-year pairing",
        )
        years = [trial["coverage"][str(i)] for i in (1961, 1962)]
        verify(all(x["observer"] and x["days"]["days"] == 365 for x in years), "missing control")
        stats["reference"] = "Linux"
        stats["driver_first_day_mismatches"] = 0  # confirm_read.native_record verifies the forcing digests directly
        stats["native_receipt"] = trial["receipt"]
        stats["native_job"] = readout["jobs"][trial["key"]]
        stats["heat_clocks"] = ",".join(str(k) for y in years for k in y["process"]["heat_clocks"])
        stats["mask_changes"] = sum(sum(y["signs"].values()) for y in years)
        stats["daily_over"] = sum(z["days"]["over_days"] for z in years)
        stats["zero_day_mismatch"] = sum(z["days"]["zero_mismatch"] for z in years)
    checks = [y["supervision"] for y in years]
    verify(all(x["fields"] == 15 for x in checks) and sum(x["samples"] for x in checks) == 901550, "full supervision")
    process = [y["process"] for y in years]
    verify(sum(x["n"] for x in process) == 35040, "diagnostic duration")
    stats.update(
        continuous_reference=True,
        samples=sum(x["samples"] for x in checks),
        supervision_over=sum(x["beyond"] for x in checks),
        supervision_ok=not any(x["beyond"] for x in checks),
        same_input_15=stats["driver_first_day_mismatches"] == 0 and not any(x["beyond"] for x in checks),
        process_over=sum(x["over"] for x in process),
        process_values=sum(x["values"] for x in process),
        process_events=sum(sum(x["events"].values()) for x in process),
        differing_events=",".join(sorted({k for x in process for k, n in x["events"].items() if n})),
        process_fields=",".join(sorted(set.intersection(*(set(x["fields"]) for x in process)))),
        mismatched_processes=",".join(sorted({k for x in process for k, v in x["fields"].items() if v["over"]})),
    )
    return stats


def prefix_time(calls, mode):
    """Keep only the two cold years, excluding builds and separate decline years."""
    group = [v for v in calls if v["kernel"].startswith(mode + "-") and v["clock"] <= 35040]
    verify([v["clock"] for v in group] == [48, 17520, 35040], "cold calls")
    return {mode + "_" + k: sum(v[k] for v in group) for k in ("wall_s", "cpu_s")}


def sample_cost(row, item, label):
    """Only observations that went through both reader views in the actual trial."""
    key = row["key"]
    verify(key in cohort.WITNESSES and row["role"] == "train" and row["label"] == "probes-01", "sample scope")
    home = judge.ROOT / "results/probes-01/train" / key
    m, pin = records.read(home, row["code"], key, "probes", tables=False)
    q = m["witness"]
    cached = label["returned_cache"]
    verify(
        pin == row["receipt"] == label["receipt"]
        and item["d10_cache"]
        and q["read_ok"]
        and label["rank_check"]
        and (cached["fields"], cached["first_clock"], cached["last_clock"]) == (15, 1, 35040)
        and set(cached["fingerprints"]) == {"conditional", "joint"}
        and cached["fingerprints"] == q["prefix"]["fingerprints"]
        and not q["registered"]
        and not q["labels_ready"]
        and not q["training"],
        "reader",
    )
    if key in winter.CYCLE:
        # Verify the two observing-arm years directly, independently of the
        # first-day digest comparison for the fifty-year reference.
        meta = records.data(judge.ROOT.parent / winter.U / f"cycle-{key}-01/run.json", winter.CYCLE[key])
        verify(meta["site"] == key and label["independent"]["reference"]["pin"] == winter.CYCLE[key], "cycle")
        gaps = {}
        for year in (1961, 1962):
            source = m["input"]["weather"][year - 1961]
            reference = meta["observe"][str(year)]["forcing"]
            verify(source["original_sha"] == reference["forcing_sha256"], "cycle input")
            fields = annual.meteorology(source, dict(reference, year=year))
            if fields:
                gaps[str(year)] = fields
        detail = ",".join(sorted(y + "/" + k for y, fields in gaps.items() for k in fields))
        verify(
            len(gaps) == item["driver_first_day_mismatches"] and detail == item["driver_details"],
            "different first-day records",
        )
    b = q["balance"]
    costs = judge.cost(m)
    sizes = label["measurement"]["bytes"]
    verify(b["n"] == 35040 and b["values"] == 35040 * 11 and q["days"] == 730, "layer coverage")
    return dict(
        key=key,
        switch_values=q["control"]["values"],
        switch_bits=q["control"]["bits_different"],
        prefix_values=q["vs_panel"]["values"],
        prefix_bits=q["vs_panel"]["bits_different"],
        uptake_values=b["values"],
        grid_peak_mm=b["grid_residual"],
        layer_peak_mm=b["layer_residual"],
        root_proxy_over_steps=b["root_proxy"]["above_1e_minus_8"],
        exit_us_over_steps=b["wrong_time"]["above_1e_minus_8"],
        transpir_mm=b["transpir_mm"],
        transpot_mm=b["energy_factors"]["potential_mm"],
        transpot_negative=b["energy_factors"]["negative"],
        beta_product_error=b["energy_factors"]["max_product_error"],
        gate_disagrees=b["gate_disagrees"],
        disabled_flow=b["disabled_with_flow"],
        energy_peak=b["energy_peak"],
        water_peak_mm=b["errors"]["total"],
        mother_bytes=sizes["mother"],
        side_bytes=sizes["side"],
        d10_bytes=q["prefix"]["bytes"],
        **prefix_time(m["calls"], "plain"),
        **prefix_time(m["calls"], "witness"),
        **{
            mode + "_" + col: costs[mode][col]
            for mode in ("plain", "witness")
            for col in ("builds", "lower_s", "compile_s")
        },
    )


def failures(row, record, systems):
    z = record["exit"]
    v = z.get("terms", {})
    out = dict(
        key=row["key"],
        role=row["role"],
        year=z.get("year"),
        day=z.get("day"),
        step=z.get("step"),
        k=z["k"],
        reason=z["reason"],
        through=row["through"],
        last_safe=row.get("last_safe"),
        soil=v.get("soil_balance"),
        snow=v.get("snow_balance"),
        combined=v.get("combined_balance"),
    )
    if "bottom_a" in v:
        # A descriptive closure residual only. Do not replace the actual
        # drainage, validate a rejected interval or infer a native comparison.
        out.update(
            bottom_bin=v["bottom_bin"],
            implicit=v["implicit"],
            corrected=v["corrected"],
            drainage=v["drainage"],
            residual_after_accounting_mm=v["soil_balance"] - (v["drainage"] - v["implicit"]),
            before=v["bottom_in"],
            after=v["bottom_after"],
            zero=-v["bottom_b"] / v["bottom_a"] if v["bottom_a"] else None,
            sink_last=v["last_sink"],
        )
    if row["key"] in systems and "bottom_a" in v:
        old = systems[row["key"]]
        out.update(
            old_exact_k=old["k"],
            same_k=z["k"] == old["k"],
            old_full_fixed_matrix=old["full_jax"]["implicit"],
            old_fortran_fixed_matrix=old["fortran"]["implicit"],
        )
    return out


def responses(effects, pairs):
    """Signed differences from each implementation's own baseline, with provenance."""
    by_key = {p["key"]: p for p in pairs}
    for key, data in effects.items():
        nominal = data["site"]
        verify(key in cohort.PERTURB and nominal == key.split("-vc")[0], "control identity")
        base, treatment = by_key[nominal], by_key[key]
        for i, pool in enumerate(("AGB", "BGB")):
            row = dict(
                key=key,
                pool=pool,
                multiplier=data["multiplier"],
                vcmax25=data["input_vcmax25"],
                reference_platform=treatment["platform"],
                base_driver_years_different=base["first_day_driver_years"],
                arm_driver_years_different=treatment["first_day_driver_years"],
                base_paired=base["paired"],
                arm_paired=treatment["paired"],
                terminal_delta_error=data["terminal_error"][i],
                net15_delta_error=data["net15_error"][i],
                response_sign_changes=data["annual_sign_mismatch"][i],
                growth_response_sign_changes=data["growth_sign_mismatch"][i],
                peak_annual_error=data["annual_response_peak_error"][i],
                peak_growth_error=data["annual_growth_peak_error"][i],
                gradient=False,
            )
            for model in ("compact", "native"):
                values = data[model][pool]
                for metric in ("terminal", "net15", "net49", "growth_peak"):
                    row[model + "_" + metric + "_delta"] = values[metric]
            yield row


def assemble(args):
    folder, info = pinned(args.survey, "survey")
    _, prefix = pinned(args.labels, "labels")
    _, readout = pinned(args.readout, "readout")
    verify(info["roster"] == cohort.ROSTER and prefix["trial"] == info["batches"]["probes-01"], "study")
    keys = set(native_index.CASES) - {cohort.WARM, cohort.NATURAL, cohort.PLUS}
    reference = {
        r["site"]: r
        for r in table(native_index.OLD / "review/final/annual-errors.tsv", OLD_FULL)
        if r["site"] in keys and r["model"] == "full"
    }
    verify(set(reference) == keys and len(reference) == 7, "allowed references")
    matrices = records.data(judge.ROOT / "matrix-01/systems.json", DRAIN)["sites"]
    routes, pairs, stops, short, same_platform, timing = [], [], [], [], [], []
    for row, record in verified(folder, info):
        key = row["key"]
        pair = record.get("pair")
        if pair:
            pairs.append(native_comparison(row, pair, reference))
        item = None
        if key in prefix["checks"]:
            item = cold(row, prefix["checks"][key], readout, pair)
            if item["d10_cache"] and prefix["checks"][key]["rank_check"]:
                timing.append(sample_cost(row, item, prefix["checks"][key]))
            short.append(item)
            # These are second comparisons of the same outputs. The first
            # two comparisons on Windows stay in windows.tsv and are never
            # counted as Linux. No additional sampling cost is incurred here.
            same_platform.append(cold(row, prefix["checks"][key], readout, pair, linux=True))
        if row["group"] == "control":
            continue
        if "exit" in record:
            stops.append(failures(row, record, matrices))
        measure = record.get("observed", {})
        pools = measure.get("pools", {})
        routes.append(
            dict(
                site=key,
                role=row["role"],
                group=row["group"],
                original=row["previous"],
                status=row["program"],
                through=row["through"],
                reason=row["new_reason"],
                exit_k=row["exit_k"],
                **{k: row[k] for k in STANDARDS},
                **endpoint_summary(row, record),
                forward=forward(row),
                reference_50y=row["full_available"],
                daily_ok=row["daily_ok"],
                state_over=row["state_over"],
                actual_restarts=row.get("restarted"),
                input_snow_50y_mm=row.get("input_snow_50y_mm"),
                first_snow_year=row.get("first_snow_year"),
                conditional_snow_missing=(int(row["input_snow_years"]) > 0 if row.get("input_snow_years") else None),
                valid_snow_input_steps=row.get("snow_input_steps"),
                swe_steps=row.get("snow_steps"),
                ice_boundaries=row.get("hydro_ice_dec"),
                snow_boundaries=row.get("snow_dec"),
                valid_negative_gpp_days=row.get("neg_gpp"),
                tiny_days=pools.get("tiny_days"),
                absent_days=pools.get("zero_days"),
                first_regain=pools.get("recovery_zero"),
                tiny_to_ge_1e_8=pools.get("tiny_to_green"),
                positive_leaf_no_area_days=pools.get("positive_leaf_zero_area_days"),
                inactive_nonzero_gpp_days=pools.get("inactive_gpp_nonzero"),
                unfoliated_turnover_gC_m2=pools.get("zero_inlet_turnover"),
                unfoliated_mortality_gC_m2=pools.get("zero_inlet_death"),
                d10_2y=item["d10_cache"] if item else None,
                native_2y=item["supervision_ok"] if item and item["continuous_reference"] else None,
                same_input_15_2y=item.get("same_input_15") if item else None,
                process_over_2y=item.get("process_over") if item else None,
                process_events_2y=item.get("process_events") if item else None,
                labels_50y=False,
                teacher=False,
                job=row.get("job"),
                receipt=row.get("receipt"),
            )
        )
    summary = dict(
        survey=args.survey,
        labels=args.labels,
        readout=args.readout,
        prior=OLD_FULL,
        systems=DRAIN,
        boundary=dict(Counter(x["forward"] for x in routes)),
        departures_with_annual_biomass=sum(x.get("annual_biomass_over") is True for x in routes),
        cold_samples=len(short),
        raw_cache=sum(x["d10_cache"] for x in short),
        continuous_reference=sum(x["continuous_reference"] for x in short),
        independent_15=sum(x["supervision_ok"] is True for x in short),
        same_input_15=sum(x.get("same_input_15") is True for x in short),
        linux=dict(
            samples=len(same_platform),
            paired=sum(x["continuous_reference"] for x in same_platform),
            passed_15=sum(x.get("same_input_15") is True for x in same_platform),
            passed_daily=sum(x.get("daily_over") == x.get("zero_day_mismatch") == 0 for x in same_platform),
            numeric_process_ok=sum(x.get("process_over") == 0 for x in same_platform),
            event_masks_ok=sum(x.get("process_events") == x.get("mask_changes") == 0 for x in same_platform),
            observed_process_ok=sum(
                x.get("process_over") == x.get("process_events") == x.get("mask_changes") == 0 for x in same_platform
            ),
        ),
        missing_solid_input=sum(x["conditional_snow_missing"] is True for x in routes),
        release=False,
        training=False,
        assimilation=False,
        gradient=False,
    )
    print(json.dumps(summary))
    if args.write:
        verify(re.fullmatch("decision-[0-9]{2}", args.write), "output")
        out = judge.ROOT / args.write
        verify(out.resolve() == out, "archive")
        out.mkdir()
        effects = list(responses(info["parameter_effects"], pairs))
        for name, rows in (
            ("sites", routes),
            ("pairs", pairs),
            ("exits", stops),
            ("windows", short),
            ("linux", same_platform),
            ("sample_cost", timing),
            ("responses", effects),
        ):
            judge.table(out / (name + ".tsv"), rows)
        summary["files"] = {p.name: sha(p.read_bytes()) for p in out.glob("*.tsv")}
        print("decision", records.write(out / "report.json", records.encode(summary)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("survey", "labels", "readout"):
        cli.add_argument(k, help="folder:sha256 of the signed report")
    cli.add_argument("--write")
    assemble(cli.parse_args())
