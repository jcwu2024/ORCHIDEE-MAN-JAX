"""Export the D5 pilot scientific record without altering or opening other station data."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from . import multisoil_common as common
from . import multisoil_coupling as coupling
from . import multisoil_coverage as coverage
from . import multisoil_dossier as ds
from . import multisoil_grad as grad
from . import multisoil_grad_native as direct
from . import multisoil_roster as roster
from .delivery_capture import sha, verify

CODES = {
    "base50",
    "perturb4",
    "compact5_50",
    "native_base50",
    "paired_base50",
    "daily10_base50",
    "state_base50",
    "d2_bitwise",
    "jvp28",
    "jvp364",
    "fd367",
    "native_perturb50",
    "jvp50years",
}
KEYS = ("AGB", "BGB", "GPP", "NPP")


def flag(ok):
    return "pass" if ok else "fail"


def stages_evidence(summary):
    """Only the pilot denominator has new evidence. Each test has its own status."""
    return dict(
        base50="pass",
        perturb4="pass",
        compact5_50="pass",
        native_base50="pass",
        paired_base50=summary["paired"],
        daily10_base50=summary["daily10"],
        state_base50=summary["states"],
        d2_bitwise="pass" if summary["d2_values"] else "not_applicable",
        jvp28=summary["jvp28"],
        jvp364=summary["jvp364"],
        fd367=summary["fd367"],
        native_perturb50="untested",
        jvp50years="untested",
    )


def admission(proposal, summaries):
    state = {row["site"]: stages_evidence(row) for row in summaries}
    verify(len(state) == len(summaries) and set(state) == set(ds.SITES), "pilot denominator")
    rows = []
    for old in proposal:
        site = old["site"]
        if site in state:
            verify(old["block_roles"] == old["candidate_split"] == "train" and old["static"] == "pass", "pilot scope")
        row = {
            k: old[k]
            for k in (
                "site",
                "longitude",
                "latitude",
                "njsc",
                "default_soil",
                "block_lon_index",
                "block_lat_index",
                "block_roles",
                "historical_role",
                "historical_short",
                "candidate_split",
                "static_status",
                "static_reason",
            )
        }
        row.update(static_six=old["static"], cold_or_snow=int(any(int(old[f"cold_or_snow_{y}"]) for y in (1961, 1996))))
        row.update({f"historical_{k}": old[k] for k in ("base", "perturb", "full50", "reason", "source")})
        row.update({f"d5_{k}": state.get(site, {}).get(k, "untested") for k in sorted(CODES)})
        rows.append(row)
    verify(len(rows) == len({x["site"] for x in rows}) == 669 and set(state) <= {x["site"] for x in rows}, "roster")
    return rows


def annual_record(site, year, v):
    out = dict(site=site, usda=common.SITES[site], year=year, native_year=v["pin"])
    for ref in ("native", "compact"):
        out.update({k + "_" + ref: x for k, x in zip(KEYS, v[ref] + v["gpp_npp_" + ref], strict=True)})
    for k in KEYS:
        out["delta_" + k] = out[k + "_compact"] - out[k + "_native"]
    np.testing.assert_array_equal([out["delta_AGB"], out["delta_BGB"]], v["biomass_delta"])
    daily = v["daily"]
    verify(daily["days"] == 365 and len(daily["by_field"]) == 10, "daily year")
    accepted = daily["passed"] and not (v["january"]["beyond"] or v["state"]["beyond"])
    verify(bool(accepted) == v["passed"], "annual acceptance")
    out.update(
        year_gate=flag(accepted),
        over_days=daily["over_days"],
        zero_mismatch=daily["zero_mismatch"],
        first_daily_miss=daily["first_failed_day"],
        jan1_beyond=v["january"]["beyond"],
        dec31_beyond=v["state"]["beyond"],
        jan1_worst=v["january"]["worst"],
        dec31_worst=v["state"]["worst"],
        dec31_worst_abs=v["state"]["absolute"][v["state"]["worst"]],
        dec31_missed_fields="|".join(sorted(v["state"]["failed"])),
        jan1_missed_fields="|".join(sorted(v["january"]["failed"])),
        jan1_max_scaled=v["january"]["max_scaled"],
        dec31_max_scaled=v["state"]["max_scaled"],
        **{"day_max_abs_" + k: x for k, x in daily["by_field"].items()},
        **{"jan1_max_abs_" + k: x for k, x in v["january"]["absolute"].items()},
    )
    return out


def compare_years(site, q, native, recovered):
    verify(q["full"] and q["through"] == 2010 and native["last_clock"] == 876000, "no prefix substitution")
    verify(set(q["annual"]) == set(native["years"]) == set(map(str, ds.YEARS)), "50 years")
    verify([q["origin"][k]["fields"] for k in ("step1", "day1")] == [32, 44], "origin state")
    verify(q["january"]["fields"] == 9 and q["december"]["fields"] == 44, "annual state")
    rows = []
    accumulated = recovered["arms"]["base"]
    for i, y in enumerate(ds.YEARS):
        row = annual_record(site, y, q["annual"][str(y)])
        verify(row["native_year"] == native["years"][str(y)], "annual reference")
        np.testing.assert_array_equal([row["AGB_compact"], row["BGB_compact"]], accumulated["endpoint"][i])
        # The two reads use different NumPy reduction strides for 365 daily values.
        # Check the sums independently. Daily and block bitwise gates remain intact.
        np.testing.assert_allclose(
            [row["GPP_compact"], row["NPP_compact"]], accumulated["annual_carbon"][i][:2], rtol=0, atol=1e-10
        )
        rows.append(row)
    bad = [r["year"] for r in rows if r["year_gate"] == "fail"]
    verify(bad == q["invalid_years"] and bool(q["trace_and_regression"]), "trace and yearly flags")
    first = next(((r["year"] - 1961) * 365 + r["first_daily_miss"] for r in rows if r["first_daily_miss"]), None)
    daily = q["daily"]
    verify(daily["days"] == 18250 and first == daily["first_failed_day"], "first daily mismatch")
    verify(all(sum(r[k] for r in rows) == daily[k] for k in ("zero_mismatch", "over_days")), "date counts")
    for k, v in daily["by_field"].items():
        verify(max(r["day_max_abs_" + k] for r in rows) == v, "daily maximum")
    origin = [q["origin"][k]["beyond"] for k in ("step1", "day1")]
    verify(q["passed"] == q["native_match"] == (not bad and not any(origin) and first is None), "frozen gate")
    states_ok = not (any(origin) or q["january"]["beyond"] or q["december"]["beyond"])
    verify(q["passed"] == (daily["passed"] and states_ok), "independent components of paired gate")
    fields = dict(
        paired=flag(q["passed"]),
        daily10=flag(daily["passed"]),
        states=flag(states_ok),
        first_bad_year=bad[0] if bad else "",
        failed_years=len(bad),
        step1_beyond=origin[0],
        day1_beyond=origin[1],
        jan1_beyond=q["january"]["beyond"],
        dec31_beyond=q["december"]["beyond"],
        first_day_year=1961 + (first - 1) // 365 if first else "",
        first_day_doy=1 + (first - 1) % 365 if first else "",
        over_days=daily["over_days"],
        zero_mismatch=daily["zero_mismatch"],
        **{"max_daily_" + k: v for k, v in daily["by_field"].items()},
        **{"max_jan1_" + k: v for k, v in q["january"]["max_abs"].items()},
        **{"native_" + k: v for k, v in q["native_carbon"]["closure"].items()},
    )
    for j, k in enumerate(KEYS):
        delta = np.asarray([r["delta_" + k] for r in rows])
        verify(np.isfinite(delta).all(), "annual values")
        fields.update(
            {
                k + "_2010_native": rows[-1][k + "_native"],
                k + "_2010_compact": rows[-1][k + "_compact"],
                k + "_2010_delta": delta[-1],
                k + "_mean_abs": abs(delta).mean(),
                k + "_max_abs": abs(delta).max(),
                k + "_peak_year": ds.YEARS[abs(delta).argmax()],
                k + "_bias": delta.mean(),
            }
        )
        if j < 2:
            verify(
                fields[k + "_max_abs"] == q["max_abs_year_end"][j] and delta[-1] == q["end_difference"][j],
                "annual summary",
            )
            fields[k + "_growth_error_1996_2010"] = delta[-1] - delta[34]
        else:
            fields[k + "_cumulative_error"] = delta.sum()
    return rows, fields


def gradients(folder, runs, pins):
    ref = runs["native"]
    tag = ds.stages(ref["site"])
    j = runs["gradient-native"]
    ds.links(j, pins, "input_report")
    verify(
        j["year_report"] == ref["years"]["1961"] and j["water_thresholds"] == runs["physical"]["water_thresholds"],
        "JVP origin",
    )
    first = folder / tag["native"] / "1961"
    body = (first / "year.json").read_bytes()
    annual = json.loads(body)
    data = (first / "days.npy").read_bytes()
    verify(
        sha(body) == j["year_report"] and sha(data) == annual["daily"] and j["first_sha"] == annual["first_sha"],
        "first year pin",
    )
    n = j["days"]
    verify(
        n in (28, 364) and j["fixed_initial_clock"] == 48 and j["final_clock"] == 48 * (n + 1), "fixed initial window"
    )
    control = np.load(io.BytesIO(data), allow_pickle=False)[1 : n + 1, :6]
    x = np.asarray(j["native_daily"])
    y = np.asarray(j["compact_daily"])
    dx = np.asarray(j["native_jvp"])
    dy = np.asarray(j["compact_jvp"])
    values = {}
    for count, test in ((28, j["prefix28"]), (n, j)):
        stats = direct.comparison(y, x, control, dy, dx, count)
        verify(all(test[k] == v for k, v in stats.items()), "JVP report drift")
        prefix = f"jvp{count}"
        values.update(
            {
                prefix: flag(all(v["ok"] for v in stats.values())),
                prefix + "_daily": stats["daily"]["max_abs"],
                prefix + "_control": stats["native_control"]["max_abs"],
                prefix + "_max_abs": stats["directions"]["max_abs"],
                prefix + "_misses": stats["directions"]["misses"],
            }
        )
    if n == 28:
        values.update(jvp364="untested", jvp364_daily="", jvp364_control="", jvp364_max_abs="", jvp364_misses="")
    g = runs.get("gradient-static", runs["gradient"])
    ds.links(g, pins, "input_report")
    if "gradient-static" in runs:
        verify(g["indexed_report"] == pins["gradient"] and g["indexed_jvp"]["ok"], "legacy binding")
    verify(
        g["prefix_days"] == [7, 28, 365, 367] and g["start_clock"] == 0 and g["final_clock"] == 367 * 48,
        "cold FD window",
    )
    verify(
        g["parameters"] == j["parameters"] == list(grad.PARAMS) and g["outputs"] == j["outputs"] == list(grad.OBS),
        "gradient axes",
    )
    np.testing.assert_array_equal(g["values"], ref["paper"]["parameter_readback"])
    verify([p["step"] for p in g["probes"]] == [1e-5, 1e-6], "cold FD probes")
    for p in g["probes"]:
        check = grad.compare(g["jvp"], p["difference"], atol=1e-6, rtol=1e-4)
        verify(check == p["gap"], "cold FD reproduction")
    verify(g["passed"] == g["probes"][-1]["gap"]["ok"], "cold FD gate")
    if "sweep" in runs:
        check = runs["sweep"]
        verify(check["source_gradient"] == pins[check["source_stage"].rsplit("-", 1)[0]], "sweep link")
        for h, p in zip([r for r in check["probes"] if r["replicated"]], g["probes"], strict=True):
            verify(h["h"] == p["step"] and h["fd"] == p["difference"][check["axis"]], "sweep recovery")
    values.update(
        fd367=flag(g["passed"]), fd_1e5=g["probes"][0]["gap"]["misses"], fd_1e6=g["probes"][1]["gap"]["misses"]
    )
    rows = []
    for i, axis in enumerate(j["parameters"]):
        for k, output in enumerate(j["outputs"]):
            a, b = dy[i, :, k], dx[i, :, k]
            gap = direct.compare(a, b, atol=1e-9, rtol=1e-8)
            day = 1 + int(gap["worst"][0])
            rows.append(
                dict(
                    site=ref["site"],
                    usda=j["njsc"],
                    axis=axis,
                    output=output,
                    start=2,
                    end=n + 1,
                    prefix28_misses=direct.compare(a[:28], b[:28], atol=1e-9, rtol=1e-8)["misses"],
                    misses=gap["misses"],
                    max_abs=gap["max_abs"],
                    max_scaled=gap["max_scaled"],
                    worst_scaled_doy=1 + day,
                    compact_at_worst=a[day - 1],
                    native_at_worst=b[day - 1],
                    **{
                        f"fd_{step}_misses": grad.compare(
                            np.asarray(g["jvp"])[i, :, k],
                            np.asarray(probe["difference"])[i, :, k],
                            atol=1e-6,
                            rtol=1e-4,
                        )["misses"]
                        for step, probe in zip(("1e5", "1e6"), g["probes"], strict=True)
                    },
                )
            )
    verify(sum(r["misses"] for r in rows) == values[f"jvp{n}_misses"], "JVP denominator")
    for step in ("1e5", "1e6"):
        verify(sum(r[f"fd_{step}_misses"] for r in rows) == values[f"fd_{step}"], "FD denominator")
    return rows, values


def drought(folder, runs, pins):
    """Separate post-hoc, single-year boundary substitutions from autonomous comparisons."""
    rows = []
    for key in ("localize-01", "localize-02"):
        test, pin = common.verified(folder / key, runs["pairs"]["site"], "localize")
        if key == "localize-01":
            prefix, _ = common.verified(folder / "pairs-03", test["site"], "pairs", test["pairs"])
            verify(
                prefix["through"] == 1980 and all(v == runs["pairs"]["annual"][k] for k, v in prefix["annual"].items()),
                "archived 20-year prefix changed",
            )
        else:
            verify(test["pairs"] == pins["pairs"], "long probe link")
        for year, variants in sorted(test["years"].items()):
            replay = variants["replay"]
            d = runs["pairs"]["annual"][year]["daily"]
            verify(
                replay["native"]["max_abs"][0] == d["by_field"]["GPP"] and replay["compact"]["max_abs"] == [0] * 6,
                "zero replay",
            )
            for name, data in variants.items():
                a, b = data["native"], data["compact"]
                rows.append(
                    dict(
                        site=test["site"],
                        year=year,
                        scenario=name,
                        receipt=pin,
                        replay_values=replay["zero_daily"] + replay["zero_end"],
                        mc_change=data["changed_mc"],
                        max_gpp_vs_native=a["max_abs"][0],
                        max_gpp_vs_compact=b["max_abs"][0],
                        annual_gpp_delta=a["flux_sum"][0],
                        annual_npp_delta=a["flux_sum"][1],
                        end_agb_delta=a["end"][0],
                        end_bgb_delta=a["end"][1],
                        zero_days_vs_native=a["zero_mismatch"],
                        water_days_vs_compact=data["water_events"],
                        root_days_vs_compact=data["root_events"],
                    )
                )
    verify(len(rows) == len({(r["year"], r["scenario"]) for r in rows}) == 104, "boundary experiments")
    return sorted(rows, key=lambda r: r["year"])


def precision(runs, pins):
    p = runs["roundoff"]
    ds.links(p, pins, "inputs", "pairs")
    verify(p["from_year"] == 1974 and p["purpose"] == "diagnostic_only", "roundoff design")
    rows = []
    for branch, experiment in p["series"].items():
        series = experiment["annual"]
        verify(set(series) == set(map(str, range(1974, 2011))), "37 autonomous years")
        for year, data in series.items():
            rows.append(
                dict(
                    site=p["site"],
                    usda=p["njsc"],
                    scenario=branch,
                    year=year,
                    initial_mc_change=experiment["mc_change"],
                    peak_daily_GPP=data["max_abs"][0],
                    peak_daily_NPP=data["max_abs"][1],
                    delta_AGB=data["end"][0],
                    delta_BGB=data["end"][1],
                    delta_GPP=data["flux_sum"][0],
                    delta_NPP=data["flux_sum"][1],
                    zero_mismatch=data["zero_mismatch"],
                    water_days=data["water_days"],
                    root_days=data["root_days"],
                )
            )
            if branch == "replay":
                verify(not any(data["max_abs"]), "unperturbed replay")
    verify(len(rows) == 111, "three replays")
    return rows


def effect_sizes(arms, recovered, annual):
    """Compare two scales. The perturbed full-model response is unknown."""
    source = recovered["arms"]
    base = np.asarray(source["base"]["endpoint"])
    for row in arms:
        delta = np.asarray(source[row["arm"]]["endpoint"]) - base
        for i, key in enumerate(("AGB", "BGB")):
            signal = delta[:, i]
            drift = np.asarray([v["delta_" + key] for v in annual])
            verify(signal.shape == drift.shape == (50,), "annual effects")
            row.update(
                {
                    key + "_compact_shift_2010": signal[-1],
                    key + "_base_gap_2010": drift[-1],
                    key + "_compact_shift_ma_1996_2010": abs(signal[35:]).mean(),
                    key + "_base_gap_ma_1996_2010": abs(drift[35:]).mean(),
                }
            )


def response_rows(site, recovered):
    """Annual compact responses relative to the same compact base, with no implied native perturbation."""
    source = recovered["arms"]
    fields = ("AGB", "BGB", "GPP", "NPP", "resp_maint", "resp_growth")
    baseline = np.column_stack((source["base"]["endpoint"], source["base"]["annual_carbon"]))
    verify(baseline.shape == (50, 6) and np.isfinite(baseline).all(), "reference arm")
    rows = []
    for name, record in source.items():
        annual = np.column_stack((record["endpoint"], record["annual_carbon"]))
        verify(annual.shape == baseline.shape and np.isfinite(annual).all(), "response arm")
        for year, data, diff in zip(ds.YEARS, annual, annual - baseline, strict=True):
            row = dict(site=site, usda=common.SITES[site], arm=name, year=year)
            row.update({k + "_compact": x for k, x in zip(fields, data, strict=True)})
            row.update({k + "_vs_compact_base": x for k, x in zip(fields, diff, strict=True)})
            rows.append(row)
    return rows


def station(root, site):
    verify(site in ds.SITES, "D5 pilot only")
    folder = root / "sites" / site
    names = ds.stages(site)
    runs, pins, rows = ds.receipts(folder, site, names)
    arms, storage = ds.check_teacher(root, site, runs, pins, rows)
    pairs = runs["pairs"]
    ds.links(pairs, pins, "native", "inputs", "physical", "labels", "control")
    annual, summary = compare_years(site, pairs, runs["native"], runs["recover"])
    effect_sizes(arms, runs["recover"], annual)
    details, deriv = gradients(folder, runs, pins)
    native = next(r for r in rows if r["stage"] == names["native"])
    closure = {"max5_" + k: max(r[k] for r in arms) for k in ds.BALANCES}
    paper = runs["input"]["paper"]
    site_data = dict(
        site=site,
        usda=common.SITES[site],
        deck=paper["deck"],
        **dict(zip(grad.PARAMS, paper["parameter_readback"], strict=True)),
        ARJV=paper["arjv"],
        **runs["cache"]["properties"],
        **summary,
        **deriv,
        **closure,
        **storage,
        native_cpu_s=native["cpu_s"],
        native_wall_s=native["wall_s"],
        native_peak_mib=native["peak_single_mib"],
    )
    result = {"PILOT": [site_data], "ANNUAL": annual, "ARMS": arms, "RUNS": rows, "DIRECTIONS": details}
    result["COUPLING"] = coupling.daily_rows(folder, site, runs, pins)
    result["RESPONSE"] = response_rows(site, runs["recover"])
    if "localize" in runs:
        result["BOUNDARY"] = drought(folder, runs, pins)
    if "roundoff" in runs:
        result["ROUNDOFF"] = precision(runs, pins)
    return result


def tables(root):
    result = {}
    for site in sorted(ds.SITES, key=common.SITES.get):
        for name, rows in station(root, site).items():
            result.setdefault(name, []).extend(rows)
    proposal = roster.load_roster()
    result["ADMISSION"] = admission(proposal, result["PILOT"])
    result["BLOCKS"], proximity = coverage.geography(proposal)
    for item in result["ADMISSION"]:
        item.update(proximity[item["site"]])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="multisoil_631620da evidence directory")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = tables(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in result.items():
        path = args.out / f"MULTISOIL_{name}.tsv"
        roster.write_table(path, rows)
        print(path.name, len(rows), sha(path.read_bytes()))


if __name__ == "__main__":
    main()
