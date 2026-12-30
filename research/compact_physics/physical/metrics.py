"""Re-read grouped verification tables. No model execution or teacher admission.

Only aggregates leave their original population. The candidate score, its
strict water vote, archived C108 and independent current JAX stay separate.
"""

import argparse
import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory, oracle
from ..renewal import records
from . import harvest, pairs, score, verification
from .route_audit import write_table

N = {"train": 451, "dev": 68, "test": 150}
BASELINE = {
    "first_air": "snow_driver",
    "first_snow": "snow_driver",
    "leaf_floor": "small_leaf",
    "soil_balance": "water_exit",
    "soil_at_or_below_zero": "soil_at_zero",
    "ran_587ed91e": "old_complete",
}
METRICS = oracle.FIELDS
STOCK = METRICS[:2]
NEW = {
    "181.0-097.0": "177ee31fc42ac4042a460cc120dd14ac656d5456d0de6d77b93e860c499d302d",
    "185.0-097.0": "0277580a144418bf744f6a61204922f7cf54a4d318dc195fc04e3fd2bcf44b88",
}


def flag(v):
    verify(v in ("True", "False"), "missing or invalid vote")
    return v == "True"


def read(directory, stamp, role):
    tables = {}
    details = {}
    for k, v in stamp.items():
        if k == "pair_details":
            verify(role != "test", "ineligible pair archive")
            b = (directory / "pairs.zip").read_bytes()
            verify(sha(b) == v, "pair archive digest")
            with zipfile.ZipFile(io.BytesIO(b)) as packet:
                for name in packet.namelist():
                    p = json.loads(packet.read(name))
                    verify(
                        name == p["site"] + ".json"
                        and p["site"] not in details
                        and p["role"] == role
                        and not p["release"],
                        "pair membership",
                    )
                    details[p["site"]] = p
            continue
        verify(k.isidentifier(), "table name")
        data = (directory / (k + ".tsv")).read_bytes()
        verify(sha(data) == v["sha"], "changed table " + k)
        rows = list(csv.DictReader(data.decode("utf-8-sig").splitlines(), delimiter="\t"))
        verify(len(rows) == v["rows"] and all(x["role"] == role for x in rows), "role readback")
        tables[k] = rows
    sites = {v["site"] for v in tables["sites"]}
    verify(
        len(sites) == len(tables["sites"]) and all(x["site"] in sites for rows in tables.values() for x in rows),
        "duplicated or foreign site",
    )
    paired = [r["site"] for r in tables.get("pairs", [])]
    verify(set(details) == set(paired) and len(paired) == len(details), "pairs not synchronized")
    verify({r["site"] for r in tables["sites"] if r.get("pair")} == set(paired), "missing pair votes")
    return tables, details


def stats(seq):
    v = np.asarray(seq, dtype=float)
    verify(v.size and np.isfinite(v).all(), "empty or nonfinite distribution")
    a = abs(v)
    q = np.quantile(a, [0.5, 0.90, 0.95, 0.99])
    return dict(
        n=int(v.size),
        mean=float(v.mean()),
        mae=float(a.mean()),
        rms=float(np.sqrt((v**2).mean())),
        median_abs=q[0],
        p90_abs=q[1],
        p95_abs=q[2],
        p99_abs=q[3],
        peak_abs=a.max(),
    )


def series(x, y):
    """Independent scalar count, correlation diagnostic, and annual four-variable gate."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    verify(x.shape == y.shape == (50,) and np.isfinite(x - y).all(), "50 original annual means")
    err = x - y
    annual = np.abs(err) <= 1.0e-5 + 1.0e-3 * abs(y)
    diag = np.abs(err) <= 2.0e-6 + 1.0e-7 * abs(y)
    bias = err.sum() / max(abs(y).sum(), 1e-30)
    norm = np.sqrt(np.mean(err**2)) / max(np.sqrt(np.mean(y**2)), 1e-30)
    corr = float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) > 0 and np.ptp(y) > 0 else None
    return dict(
        annual_ok=int(annual.sum()),
        diagnostic_ok=int(diag.sum()),
        series_ok=bool(abs(bias) <= 1.0e-3 and norm <= 1.0e-3),
        bias=bias,
        nrmse=norm,
        corr=corr,
        **stats(err),
    )


def paper(rows, by_year):
    """Re-derive every decision from the unrounded values. No endpoint is an annual mean."""
    result = []
    for row in rows:
        y = by_year[row["site"]]
        verify([int(v["year"]) for v in y] == list(oracle.YEARS), "year order")
        common = dict(site=row["site"], role=row["role"])
        votes = []
        for f in METRICS:
            x = np.array([w[f + "_mean"] for w in y], float)
            truth = np.array([w[f + "_paper"] for w in y], float)
            test = series(x, truth)
            np.testing.assert_array_equal(x - truth, np.array([v[f + "_delta"] for v in y], float))
            verify(
                test["peak_abs"] == float(row[f + "_peak"]) and test["mae"] == float(row[f + "_mae"]), "tail mismatch"
            )
            verify(
                int(row[f + "_annual_by_field"]) == test["annual_ok"]
                and test["annual_ok"] == sum(flag(w[f + "_within"]) for w in y),
                "annual mismatch",
            )
            if f in STOCK:
                stock = np.array([r[f + "_dec"] for r in y], float)
                verify(not y[0][f + "_growth"] and not any(s[f + "_paper_dec"] for s in y[:-2]), "invented endpoint")
                np.testing.assert_array_equal(np.diff(stock), np.array([r[f + "_growth"] for r in y[1:]], float))
                for h in (1, 5, 15, 49):
                    verify(float(row[f + "_gain" + str(h)]) == stock[-1] - stock[-1 - h], "growth interval")
                ref_stock = np.array([r[f + "_paper_dec"] for r in y[-2:]], float)
                verify(
                    stock[-1] - ref_stock[-1] == float(row["paper_end_" + f + "_final"])
                    and (stock[-1] - stock[-2]) - (ref_stock[-1] - ref_stock[-2])
                    == float(row["paper_g1_" + f + "_final"]),
                    "official endpoint",
                )
            votes.append(test)
            result.append(dict(**common, field=f, **test))
        count = sum(q["annual_ok"] for q in votes)
        ok = sum(q["series_ok"] for q in votes)
        verify(
            count == int(row["annual"])
            and ok == int(row["series"])
            and (count == 200 and ok == 4) == flag(row["paper"]),
            "paper mismatch",
        )
    return result


def cohort(section, name, rows):
    done = [r for r in rows if flag(r["complete"])]
    historical = sum(flag(r["C108"]) for r in rows)

    def num(key):
        return sum(flag(r[key]) for r in done)

    same = sum(flag(r["paper"]) and flag(r["C108"]) for r in done)
    return dict(
        section=section,
        group=name,
        n=len(rows),
        complete=len(done),
        read=sum(flag(x["read"]) for x in rows),
        strict_water=num("strict_water"),
        alerts=sum(int(x["warnings"]) for x in done),
        all200=sum(int(x["annual"]) == 200 for x in done),
        all4=sum(int(x["series"]) == 4 for x in done),
        passed_values=sum(int(x["annual"]) for x in done),
        passed_series=sum(int(x["series"]) for x in done),
        paper=num("paper"),
        both=sum(flag(x["paper"]) and flag(x["strict_water"]) for x in done),
        C108=historical,
        pass_both_models=same,
        only_compact=num("paper") - same,
        only_C108=sum(flag(x["C108"]) and not flag(x["paper"]) for x in done),
        both_fail=sum(not flag(x["C108"]) and not flag(x["paper"]) for x in done),
        detailed=sum(x.get("reference_columns") == "10" for x in done),
        matched=sum(flag(x["pair"]) for x in done if x["pair"]),
        teacher=num("teacher"),
    )


def groups(rows, done):
    yield cohort("panel", "all", rows)
    for k in ("role", "usda", "prior", "baseline"):
        for name in sorted({r[k] for r in rows}):
            yield cohort(k, name, [r for r in rows if r[k] == name])
    yield cohort("prior", "old_exits", [r for r in rows if r["baseline"] != "old_complete"])
    for flag_key in ("paper", "C108"):
        for value in (True, False):
            yield cohort("decision", flag_key + "_" + str(value), [r for r in done if flag(r[flag_key]) == value])
    for model in ("paper", "C108"):
        yield cohort(
            "disagreement", model + "_only", [r for r in done if flag(r[model]) and flag(r["paper"]) != flag(r["C108"])]
        )
    yield cohort("disagreement", "both_failed", [r for r in done if not flag(r["paper"]) and not flag(r["C108"])])
    for k in (
        "solid_input",
        "layer",
        "liquid_snow",
        "refreeze",
        "melt",
        "snow_uptake",
        "below_zero",
        "thermal_fraction",
        "hydro_fraction",
        "actual_ice",
        "deep_ice",
        "joint_steps",
        "blocked_steps",
        "both_cut_steps",
        "ice_transfers",
        "snow_transfers",
        "limited_transfers",
        "root_cut",
        "under_mcr",
        "zeros",
        "negative",
        "tiny",
        "leaf_zero",
        "tiny_to_green",
        "no_fractions_positive",
        "inactive_gpp_nonzero",
        "warnings",
    ):
        yield cohort("overlap", k, [r for r in done if int(r[k]) > 0])
    for k, v in (
        ("snow_input_no_layer", [r for r in done if int(r["solid_input"]) and not int(r["layer"])]),
        ("no_snow_ice_index", [r for r in done if not int(r["solid_input"]) and int(r["joint_steps"])]),
        ("no_water_flags", [r for r in done if flag(r["strict_water"])]),
        ("strict_no_under", [r for r in done if flag(r["strict_water"]) and not int(r["under_mcr"])]),
    ):
        yield cohort("overlap", k, v)


def pair_row(r, item):
    verify(
        r["site"] == item["site"]
        and r["role"] == item["role"]
        and r["role"] in ("train", "dev")
        and r["source"] == item["source"]
        and r["platform"] == item["platform"]
        and not item["release"]
        and r["columns"] == str(item["columns"])
        and r["digest"] == item["reference"]
        and flag(r["matched"]) == item["matched"],
        "aggregate check",
    )
    t = dict(
        site=r["site"],
        source=r["source"],
        role=r["role"],
        platform=r["platform"],
        columns=item["columns"],
        physical_tree=item["engine"],
        deck_bytes=item["deck_filter"],
        compatibility=",".join(item["compatibility"] or []),
        matched=item["matched"],
    )
    if item["columns"] != 10:
        verify(item["columns"] == 6 and not item["matched"], "mislabelled partial")
        return dict(t, class_="six_columns_only", partial=item["partial"]["all_six"])
    ok = item["checks"]
    probe = not item["first_weather_differences"]
    verify(
        item["states"]["values"] == 47113
        and set(ok) == {"daily", "annual", "carbon", "root_mask"}
        and flag(r["numeric"]) == item["numeric"]
        and flag(r["root_mask"]) == (item["states"]["mask"] == 0)
        and int(r["weather_years"]) == len(item["first_weather_differences"])
        and int(r["zero_mismatch"]) == item["daily"]["zero_mismatch"]
        and all(flag(r[key]) == value for key, value in ok.items())
        and item["numeric"] == all(ok.values())
        and item["matched"] == (probe and item["numeric"]),
        "pair rule",
    )
    return dict(
        t,
        class_="new_50y" if r["source"] == "paired-01" else "archived_50y",
        first_weather=probe,
        numeric=item["numeric"],
        **ok,
        weather_miss=len(item["first_weather_differences"]),
        zero_gpp=item["daily"]["zero_mismatch"],
        root_mask_changes=item["states"]["mask"],
        paired_stock=item["use_budget"]["biomass"],
        paired_process=item["use_budget"]["processes"],
        dec_event_kinds=",".join(e["tag"] for e in item["states"]["state_events"]),
    )


def pair_summary(rows):
    for name, predicate in (
        ("full", lambda p: True),
        ("new", lambda p: p["class_"] == "new_50y"),
        ("linux", lambda p: p["platform"] == "Linux"),
        ("windows", lambda p: p["platform"] == "Windows"),
        ("first_same", lambda p: p["first_weather"]),
        ("first_different", lambda p: not p["first_weather"]),
        ("first_and_deck", lambda p: p["first_weather"] and p["deck_bytes"]),
    ):
        subset = [p for p in rows if p["columns"] == 10 and predicate(p)]
        keys = (
            "deck_bytes first_weather numeric daily annual root_mask carbon matched paired_stock paired_process".split()
        )
        yield dict(
            scope=name,
            n=len(subset),
            **{key: sum(bool(p[key]) for p in subset) for key in keys},
            zero_ok=sum(p["zero_gpp"] == 0 for p in subset),
            no_dec_events=sum(not p["dec_event_kinds"] for p in subset),
            research_both=sum(p["paired_stock"] and p["paired_process"] for p in subset),
        )


def tails(done, years, recent, history, extra):
    for f in METRICS:
        r = [v for row in done for v in years[row["site"]]]
        errors = np.array([w[f + "_delta"] for w in r], float)
        yield dict(reference="paper_annual", kind="means", field=f, **stats(errors))
        yield dict(reference="paper_annual", kind="site_peaks", field=f, **stats([float(x[f + "_peak"]) for x in done]))
        yield dict(reference="paper_annual", kind="site_mae", field=f, **stats([float(x[f + "_mae"]) for x in done]))
        if f not in STOCK:
            continue
        for label in ("end", "g1"):
            key = "paper_" + label + "_" + f
            yield dict(
                reference="paper_endpoint",
                kind=label + "_2010",
                field=f,
                **stats([float(x[key + "_final"]) for x in done]),
                sign_difference=sum(flag(x[key + "_final_sign"]) for x in done),
            )
        for source, group in (
            ("historical_C108", history),
            ("full_10", [r for r in recent if r["columns"] == "10"]),
            ("full_10_weather", [r for r in recent if r["columns"] == "10" and not int(r["weather_years"])]),
            ("full_6", [r for r in recent if r["columns"] == "6"]),
        ):
            if not group:
                continue
            for w in ("end", "g1", "g5", "g15", "g49"):
                key = w + "_" + f
                yield dict(
                    reference=source,
                    kind=w + "_2010",
                    field=f,
                    **stats([float(x[key + "_final"]) for x in group]),
                    sign_difference=sum(flag(x[key + "_final_sign"]) for x in group),
                    all_curve_peak=max(float(x[key + "_peak"]) for x in group),
                    signs_any_interval=sum(int(x[key + "_sign_count"]) > 0 for x in group),
                )
        for h in sorted({int(x["years"]) for x in extra}):
            selected = [r for r in extra if int(r["years"]) == h and r["stock"] == f]
            if selected:
                yield dict(
                    reference="auxiliary",
                    kind="g" + str(h) + "_available",
                    field=f,
                    sites=len({r["site"] for r in selected}),
                    opposite=sum(flag(x["compact_opposite"]) for x in selected),
                    **stats([float(x["compact_delta"]) for x in selected]),
                )


def costs(complete, paired, base):
    index = {r["site"]: r for r in paired}
    for name, token in NEW.items():
        if name not in index:
            continue
        c = next(x for x in complete if x["site"] == name)
        native = records.data(base / "paired-01" / name / "run.json", token)
        verify(
            index[name]["digest"] == token
            and native["through"] == 2010
            and native["site"] == name
            and native["code"] == pairs.CODE,
            "timing identity",
        )
        rows = native["years"].values()
        k = [t for r in rows for t in r["timings"]]
        verify(len(k) == 650 and int(c["main_calls"]) == 50 and int(c["start_calls"]) == 1, "physical call counts")
        result = {"site": name, "C_host": c["host"], "F_host": native["host"]}
        for tag in ("wall_s", "cpu_s"):
            # First of year C is inside its scan. F's 650 timed blocks omit 50 first days.
            fc = sum(a[tag] for a in k)
            cc = sum(float(c[prefix + "_" + tag]) for prefix in ("start", "main"))
            all_c = float(c["elapsed" if tag == "wall_s" else "cpu"])
            result.update(
                {
                    k + "_" + tag: v
                    for k, v in dict(
                        F_blocks=fc,
                        C_main=cc,
                        F_total=native[tag],
                        C_total=all_c,
                        block_ratio_per_day=(fc / 18200) / (cc / 18250),
                        total_ratio=native[tag] / all_c,
                    ).items()
                }
            )
        yield dict(
            result,
            C_prepared_s=c["prepared"],
            C_lower_s=c["lower"],
            C_compile_s=c["compile"],
            C_replay_s=c["restart_wall_s"],
            C_rss_kib=c["process_peak_kib"],
            F_prepared_s=native["prepared_s"],
            F_admit_s=sum(x["admit_s"] for x in rows),
            F_lower_s=sum(x["build"]["lower_s"] for x in rows),
            F_load_compile_s=sum(x["build"]["load_s"] for x in rows),
            F_rss_kib=native["rss_kib"],
        )


def runtime(rows):
    for label, group in (
        ("all", rows),
        ("first_compile", [x for x in rows if int(x["builds"])]),
        ("reused", [x for x in rows if not int(x["builds"])]),
    ):
        if not group:
            continue
        for f in (
            "elapsed",
            "cpu",
            "prepared",
            "lower",
            "compile",
            "main_wall_s",
            "main_cpu_s",
            "restart_wall_s",
            "sealed",
            "process_peak_kib",
            "bytes",
            "forward",
        ):
            vals = [
                float(x[f]) if f != "forward" else float(x["start_wall_s"]) + float(x["main_wall_s"]) for x in group
            ]
            verify(min(vals) >= 0, "duration")
            yield dict(group=label, measure=f, minimum=min(vals), total=sum(vals), **stats(vals))


def reconcile(all_rows, out, details, base):
    """A missing site stays in the denominator. Nothing is filled with zeros."""
    sites = all_rows["sites"]
    done = [r for r in sites if flag(r["complete"])]
    names = {r["site"] for r in done}
    years = defaultdict(list)
    for v in all_rows["annual"]:
        years[v["site"]].append(v)
    verify(set(years) == names and len(sites) == len({x["site"] for x in sites}), "station set")
    science = paper(done, years)
    for role in N:
        rows = [v for v in science if v["role"] == role]
        if rows:
            out["series-" + role].extend(rows)
    for row in sites:
        row["baseline"] = BASELINE[row["prior"]]
        verify(not any(flag(row[k]) for k in ("release", "gradient", "assimilation", "teacher")), "scope")
        if flag(row["complete"]):
            verify(
                int(row["handoffs"]) == 49
                and int(row["cuts"]) >= 4
                and row["through"] == "2010"
                and flag(row["strict_water"]) == (int(row["warnings"]) == 0),
                "cut or water vote",
            )
        else:
            verify(not row["paper"] and not row["pair"], "incomplete counted")
    out["counts"].extend(groups(sites, done))
    for f in METRICS:
        q = [r for r in science if r["field"] == f]
        if not q:
            continue
        valid = [x["corr"] for x in q if x["corr"] is not None]
        out["science"].append(
            dict(
                field=f,
                sites=len(q),
                values=len(q) * 50,
                annual=sum(x["annual_ok"] for x in q),
                diagnostic=sum(x["diagnostic_ok"] for x in q),
                series=sum(x["series_ok"] for x in q),
                annual_all=sum(x["annual_ok"] == 50 for x in q),
                missing_corr=len(q) - len(valid),
                median_corr=np.median(valid) if valid else None,
            )
        )
    if done:
        out["tails"].extend(tails(done, years, all_rows["pairs"], all_rows["history"], all_rows["auxiliary"]))
    for r in all_rows["pairs"]:
        out["pairing"].append(pair_row(r, details[r["site"]]))
    out["reference"].extend(pair_summary(out["pairing"]))
    full = [r for r in all_rows["costs"] if r["site"] in names]
    verify({r["site"] for r in full} == names and len(full) == len(names), "missing times")
    out["runtime"].extend(runtime(full))
    out["paired_time"].extend(costs(full, all_rows["pairs"], base))
    for field in score.CHANNELS:
        rows = [r for r in all_rows["water"] if r["field"] == field]
        verify(len(rows) == len(done) and all(int(r["steps"]) == 876000 for r in rows), "water series")
        if rows:
            out["water"].append(
                dict(
                    field=field,
                    n=len(rows),
                    steps=sum(int(r["steps"]) for r in rows),
                    warnings=sum(int(r["count"]) for r in rows),
                    warning_sites=sum(int(r["count"]) > 0 for r in rows),
                    peak=max(float(r["maximum"]) for r in rows),
                    peak_site_total=max(abs(float(r["signed"])) for r in rows),
                    peak_site_L1=max(float(r["absolute"]) for r in rows),
                )
            )
    notes = [x for x in all_rows["alerts"] if x["old"] != "absent"]
    verify(Counter(x["site"] for x in notes) == Counter({r["site"]: int(r["warnings"]) for r in done}), "warning union")
    probes = {r["site"]: flag(r["exact"]) for r in all_rows["transfer"]}
    verify(
        set(probes) == (set(pairs.READS) | set(pairs.PROBES)) & names and len(probes) == len(all_rows["transfer"]),
        "diagnostic coverage",
    )
    for tag in ("actual", "gap", "aux", "joint", "snow", "depth_limits"):
        b = [v for v in all_rows["boundaries"] if (float(v["swe_mm"]) > 0 if tag == "snow" else flag(v[tag]))]
        if tag in ("actual", "snow"):
            verify(all(flag(v["restarted"]) for v in b), "unreplayed boundary")
        out["links"].append(
            dict(
                flag=tag,
                n=len(done) * 49,
                sites=len({v["site"] for v in b}),
                links=len(b),
                restarts=sum(flag(v["restarted"]) for v in b),
                first_root_mismatch=sum(int(v["roots_first"]) != int(v["roots_expected"]) for v in b),
            )
        )
    return dict(
        errors=sorted(set(r["status"] for r in sites if not flag(r["complete"]))),
        warnings=dict(Counter(x["reason"] for x in notes)),
        previous=dict(Counter(x["old"] for x in all_rows["alerts"])),
        unchanged_probe=probes,
        cost_archive_bytes=sum(int(r["bytes"]) for r in all_rows["costs"]),
        total_restarts=sum(int(r["cuts"]) for r in done),
        full_links=sum(int(r["handoffs"]) for r in done),
    )


def run(check, pin, dest):
    header = records.data(check / "index.json", pin)
    verify(
        header["producer"] == verification.PRODUCER
        and header["reader"] == verification.READER
        and header["total"] == 669
        and header["plan"] == inventory.PLAN
        and header["historical"] == score.HISTORY
        and not header["release"]
        and set(header["groups"]) == set(harvest.GROUPS) == set(N),
        "source mismatch",
    )
    all_rows = defaultdict(list)
    archive = {}
    for role in N:
        fields, refs = read(check / role, header["groups"][role], role)
        verify(len(fields["sites"]) == N[role] and not refs.keys() & archive.keys(), "role stations")
        archive.update(refs)
        for k, v in fields.items():
            all_rows[k].extend(v)
    table = defaultdict(list)
    summary = reconcile(all_rows, table, archive, check.parent)
    verify(
        Counter(v["baseline"] for v in all_rows["sites"])
        == {"old_complete": 574, "snow_driver": 46, "soil_at_zero": 20, "small_leaf": 26, "water_exit": 3}
        and sum(flag(v["C108"]) for v in all_rows["sites"]) == 598,
        "historical denominator drift",
    )
    dest.mkdir()
    files = {k: dict(rows=len(v), sha=write_table(dest / (k + ".tsv"), v)) for k, v in table.items() if v}
    meta = dict(
        tables=files,
        summary=summary,
        verification=pin,
        source=header["source"],
        producer=header["producer"],
        release=False,
        teacher=False,
        gradient=False,
        assimilation=False,
    )
    return records.write(dest / "index.json", records.encode(meta))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("check", type=Path)
    args.add_argument("pin")
    args.add_argument("out", type=Path)
    spec = args.parse_args()
    print(run(spec.check.resolve(), spec.pin, spec.out.resolve()))
