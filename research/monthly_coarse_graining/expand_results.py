"""D6: recheck bounded evidence and publish station/arm results, without unlocking any other role."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from . import bridge_cold_audit as audit
from . import bridge_cold_run as cold
from . import expand_baseline as frozen
from . import expand_cold, expand_direct, expand_store, hybrid_run
from . import expand_plan as plan
from . import large_eval_core as core
from . import large_eval_report as analysis
from . import large_eval_score as score
from . import multisoil_bundle as bundle
from . import multisoil_common as common
from . import multisoil_labels as labels
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .expand_direct import native_series

HISTORY = "c18a2a46ee84c49a46d97d3d2201326f47ae91266a635dc7725654cc6ca74ee5"
YEARS = tuple(map(str, store.YEARS))
SPLIT = ("full", "early", "late")
STOCK = score.STOCK
GROUP_METRICS = ("mae", "bias", "end_bias", "end_abs", "net_change_abs", "net_change_bias")
STATION_METRICS = (*GROUP_METRICS, "net_change_reference", "net_change_prediction")
STORE_V1 = "034804d884a73ffb784639cb40fe50a75662fd12"


def exposure():
    """Published training memberships only. No other station's array or output directory."""
    roster = plan._rows(common.HERE / "MULTISOIL_ROSTER.tsv", plan.ROSTER)
    old = plan._rows(common.HERE / "TEACHER_BULK_SITES.tsv", HISTORY)
    block = {r["site"]: (r["block_lon_index"], r["block_lat_index"]) for r in roster}
    trained = {r["site"]: int(r["last"]) for r in old if r["base"] == "5" and r["failed"] == "NA"}
    verify(len(trained) == 78 and len(block) == 669, "published training roster")
    result = {}
    for site, cls in plan.SITES.items():
        row = next(x for x in roster if x["site"] == site)
        verify((site in trained) == (cls == 2) and common.scope(site) == cls, "historical exposure")
        result[site] = dict(
            site=site,
            usda=cls,
            default_soil=int(row["default_soil"]),
            lon=row["longitude"],
            lat=row["latitude"],
            block="/".join(block[site]),
            cohort="old" if site in trained else "new",
            old_last=trained.get(site),
            trained_neighbors_in_block=sum(s != site and block[s] == block[site] for s in trained),
        )
    return result


def limits(first, last):
    return slice(first - 1961, last - 1960)


def windows(reference, predicted):
    """Rows are end-of-year stocks. Compare cumulative changes from the same opening date."""
    ref, test = np.asarray(reference), np.asarray(predicted)
    verify(ref.shape == test.shape == (50, 2) and np.isfinite([ref, test]).all(), "50 finite stock pairs")
    result = {}
    for span in SPLIT:
        first, last = score.WINDOWS[span]
        section = limits(first, last)
        ref0, test0 = (x[section.start - 1] if section.start else np.zeros(2) for x in (ref, test))
        yr, yt = ref[section], test[section]
        change = (yt[-1] - test0) - (yr[-1] - ref0)
        residual = yt - yr
        result[span] = {
            "mae": abs(residual).mean(axis=0),
            "bias": residual.mean(axis=0),
            "end_bias": residual[-1],
            "end_abs": abs(residual[-1]),
            "net_change_abs": abs(change),
            "net_change_bias": change,
            "net_change_reference": yr[-1] - ref0,
            "net_change_prediction": yt[-1] - test0,
        }
    return result


def read_stages(area, site, proof):
    records, paths, runs = {}, {}, []
    for name, stage in proof["archived"].items():
        folder = area / "sites" / site / stage
        r, pin = common.verified(folder, site, name, proof["pins"][name])
        verify(r["source"] == common.scripts(r["source"]), "stage implementation " + stage)
        verify(
            r["backend"] == "cpu"
            and r["precision"] == "float64"
            and r["runtime"]["x64"]
            and r["runtime"]["source_sha256"] == store.PACKAGE,
            "D6 platform",
        )
        records[name], paths[name] = r, folder
        runs.append(
            dict(
                site=site,
                stage=stage,
                git=r["git"],
                sha256=pin,
                wall_s=r["wall_s"],
                cpu_s=r["cpu_s"] + r.get("child_cpu_s", 0),
                peak_mib=max(r["peak_mib"], r.get("child_peak_mib", 0)),
                cpu=r["cpu"],
                bytes=proof["stage_bytes"][site + "/" + stage],
            )
        )
    return records, paths, runs


def verify_storage(area, archive, site, kind):
    name = f"{kind}-{site}-01"
    raw = (area / "storage" / (name + ".json")).read_bytes()
    record = json.loads(raw)
    verify(record["site"] == site and record["plan"] == plan.PROTOCOL and record["batch"] == name, "archive owner")
    sources = common.scripts(expand_store.SOURCES)
    if record["git"] == STORE_V1:
        # This version predates the additional archive type for the 249 rejection.
        path = STORE_V1 + ":research/monthly_coarse_graining/expand_store.py"
        sources["expand_store"] = sha(subprocess.check_output(["git", "show", path], cwd=common.HERE))
    verify(record["source"] == sources and record["pack_this_call"], "storage code or unknown batch")
    members = bundle.inspect(archive / name, record["index"])
    verify(
        set(members) == set(record["stage_bytes"]) == {site + "/" + s for s in record["archived"].values()},
        "archive selection",
    )
    for stage, tag in record["archived"].items():
        key = site + "/" + tag
        files = members[key]["files"]
        verify(files["run.json"]["sha256"] == record["pins"][stage], "receipt not in archive")
        verify(sum(f["size"] for f in files.values()) == record["stage_bytes"][key], "stage payload bytes")
    verify(
        sum(record["stage_bytes"].values()) == record["bytes"]
        and record["disk_files"] == 3
        and sum(p.stat().st_size for p in (archive / name).iterdir()) == record["disk_bytes"]
        and sum(len(m["files"]) for m in members.values()) == record["files"],
        "bundle size",
    )
    summary = dict(
        site=site,
        batch=name,
        git=record["git"],
        disk_files=record["disk_files"],
        index=record["index"],
        receipt=sha(raw),
        **{
            k: record[k]
            for k in (
                "files",
                "bytes",
                "disk_bytes",
                "wall_s",
                "cpu_s",
                "pack_s",
                "second_read_s",
                "peak_MiB",
                "free_e_after",
                "free_n_after",
            )
        },
    )
    reports, paths, runs = read_stages(area, site, record)
    if kind == "data":
        arms = reports["ledger"]["arms"]
        summary["cache_pin"] = record["pins"]["cache"]
        for end in (1995, 2010):
            view = record["windows"][str(end)]
            verify(
                view["site"] == site
                and view["index"] == record["index"]
                and view["last"] == end
                and view["receipt"] == record["pins"]["cache"]
                and set(view["checked"]) == set(arms)
                and set(arms) == set(view["arms"]) == set(reports["cache"]["arms"]),
                "wrong training view",
            )
            for arm in arms:
                a, b = view["checked"][arm], reports["cache"]["arms"][arm]["checks"][str(end)]
                verify(
                    a["days"] == b["days"] == 365 * (end - 1960)
                    and all(a[k] == b[k] for k in ("conditional", "joint")),
                    "restored examples",
                )
            summary.update(
                {f"bytes_{end}": view["bytes"], f"restore_s_{end}": view["stage_s"], f"view_sha_{end}": view["digest"]}
            )
    return reports, paths, runs, summary


def paired(native_days, compact_days, r, pins):
    q = r["pairs"]
    verify(q["through"] == 2010 and q["full"] and tuple(q["annual"]) == YEARS, "full evaluation")
    for stage in ("input", "labels", "physical", "native", "control"):
        verify(q["inputs" if stage == "input" else stage] == pins[stage], "crossed evidence " + stage)
    comparison = audit.ten(native_days, compact_days)
    verify(q["daily"] == comparison and r["control"]["trace"]["bits_different"] == 0, "recomputed ten fields")
    verify(
        q["native_carbon"] == hybrid_run.audit(native_days, 0.0)
        and q["compact_carbon"] == hybrid_run.audit(compact_days, 0.0),
        "cohort or flow",
    )
    invalid = []
    for i, y in enumerate(YEARS):
        part = slice(365 * i, 365 * (i + 1))
        year = q["annual"][y]
        verify(
            year["pin"] == r["native"]["years"][y]
            and year["daily"] == audit.ten(native_days[part], compact_days[part]),
            "yearly check",
        )
        for source, obs in (("native", native_days), ("compact", compact_days)):
            np.testing.assert_array_equal(year[source], obs[part][-1, 2:4])
        ok = year["daily"]["passed"] and not (year["january"]["beyond"] or year["state"]["beyond"])
        verify(year["passed"] == ok, "yearly flag")
        if not ok:
            invalid.append(int(y))
    origin_ok = not any(q["origin"][k]["beyond"] for k in ("step1", "day1"))
    end_diff = (compact_days - native_days)[364::365, 2:4]
    np.testing.assert_array_equal(np.abs(end_diff).max(axis=0), q["max_abs_year_end"])
    aligned = origin_ok and not invalid and comparison["passed"]
    verify(
        q["invalid_years"] == invalid
        and q["native_match"] == aligned
        and q["passed"] == (aligned and r["control"]["passed"]),
        "D5 admission rule",
    )
    return dict(
        pair_ok=int(q["passed"]),
        daily_ok=int(comparison["passed"]),
        bad_years="|".join(map(str, invalid)),
        over_days=comparison["over_days"],
        zero_mismatch=comparison["zero_mismatch"],
        first_daily_fail=comparison["first_failed_day"],
        max_abs_daily=comparison["max_abs"],
        **{"daily_abs_" + key: val for key, val in comparison["by_field"].items()},
        january_beyond=q["january"]["beyond"],
        december_beyond=q["december"]["beyond"],
        max_abs_AGB=q["max_abs_year_end"][0],
        max_abs_BGB=q["max_abs_year_end"][1],
        terminal_delta_AGB=end_diff[-1, 0],
        terminal_delta_BGB=end_diff[-1, 1],
        max_scaled_jan=q["january"]["peak_scaled"],
        max_scaled_dec=q["december"]["peak_scaled"],
        native_negative_days=int((native_days[:, 0] < 0).sum()),
        state_fail="|".join(
            sorted({k for a in q["annual"].values() for w in ("january", "state") for k in a[w]["failed"]})
        ),
        origin_ok=int(origin_ok),
        max_dec_rstruct=q["december"]["max_abs"]["column.fast.rstruct"],
        max_dec_plant=q["december"]["max_abs"]["column.plant.carbon"],
        native_live=q["native_carbon"]["closure"]["live_gC"],
        native_npp=q["native_carbon"]["closure"]["npp_gC"],
        **q["compact_closure"],
    )


def arm_rows(site, planned, weather, ledger, admitted):
    data = ledger["arms"]
    verify(tuple(planned) == tuple(ledger["planned"]) and tuple(data) == tuple(ledger["available"]), "arm plan")
    old = ledger.get("legacy", {})
    base = np.asarray(data["base"]["annual"])
    p0 = weather["paper"]["parameter_readback"]
    verify(base.shape == (50, 6) and ledger["columns"] == list(score.CARBON), "ledger units")
    for name in planned:
        params = np.asarray(p0) * labels.ARMS[name]
        item = dict(
            site=site,
            arm=name,
            nominal_pair_ok=int(admitted),
            **dict(zip(labels.AXES, params, strict=True)),
            arjv=weather["paper"]["arjv"],
            native_test=("pass" if admitted else "fail") if name == "base" else "untested",
        )
        if name not in data:
            yield dict(**item, compact="absent")
            continue
        arm = data[name]
        np.testing.assert_array_equal(arm["params"], params)
        summary = arm["signed"]
        annual = np.asarray(arm["annual"])
        verify(annual.shape == base.shape and np.isfinite(annual).all() and summary["days"] == 18250, "arm dates")
        valid = summary["passed"]
        yield dict(
            **item,
            compact="pass" if valid else "fail",
            days=summary["days"],
            reuse_exact=int(name in old["bitwise_equal"]) if name in old.get("matches", {}) else "",
            **summary["counts"],
            **summary["totals"],
            minimum_gpp=summary["minimum_gpp"],
            minimum_root=summary["minimum_root"],
            first_negative_root_clock=summary["first"]["negative_root"],
            max_ledger_error=max(summary["max_abs"].values()),
            **{"max_" + k: v for k, v in arm["closure"].items()},
            **{f"{k}_2010": annual[-1, j] for j, k in enumerate(STOCK)},
            **{f"change_vs_base_{k}_2010": annual[-1, j] - base[-1, j] for j, k in enumerate(STOCK)},
        )


def stage_pins(records, paths):
    pins = {k: sha((p / "run.json").read_bytes()) for k, p in paths.items()}
    r = records["ledger"]
    verify(
        all(r["inputs" if k == "input" else k] == pins[k] for k in ("input", "labels", "cache", "physical", "control")),
        "detached ledger",
    )
    verify(all(row["runtime"] == records["input"]["runtime"] for row in records.values()), "mixed platforms")
    verify(
        all(row["paper"] == records["input"]["paper"] for row in records.values() if "paper" in row),
        "different paper runs",
    )
    return pins


def transfers(area, folders):
    rows, runs = {}, []
    models = json.loads((common.HERE / "GROWTH_RUNTIME_MANIFEST.json").read_bytes())
    (expected,) = [m["package"] for m in models if m["model"] == frozen.MODEL]
    for folder in folders:
        verify(
            folder in {f"{prefix}-{n:02}" for prefix in ("baseline", "direct") for n in range(1, 10)},
            "restricted baseline",
        )
        protocol = expand_direct.PROTOCOL if folder.startswith("direct-") else None
        parent = area / folder
        report, token = store.sealed(parent)
        verify(
            report["weights"]["package"] == expected
            and report["weights"]["fit"]["step"] == 1404
            and report["plan"] == plan.PROTOCOL
            and report["supplement"] == protocol
            and report["campaign"] == common._campaign_id()
            and report["physics"] == common.native.PHYSICS
            and report["runtime"]["source_sha256"] == store.PACKAGE
            and report["source"] == common.scripts(report["source"])
            and report["years"] == list(store.YEARS)
            and report["annual_columns"] == list(score.CARBON)
            and report["backend"] == "cpu"
            and set(report["selected"]) == set(report["stations"]) <= plan.SITES.keys(),
            "old M96 source",
        )
        runs.append(
            dict(
                site="all",
                stage=folder,
                git=report["git"],
                sha256=token,
                wall_s=report["wall_s"],
                cpu_s=report["cpu_s"],
                peak_mib=report["peak_mib"],
                cpu=report["cpu"],
                bytes=sum(p.stat().st_size for p in parent.rglob("*") if p.is_file()),
            )
        )
        group = {}
        for site, pin in report["stations"].items():
            verify(site not in rows, "duplicate comparison")
            row, _ = store.sealed(parent / site, pin)
            verify(row.get("supplement") == protocol, "origin of reference changed")
            verify(
                row["site"] == site and row["njsc"] == common.scope(site) and row["pair"] == report["selected"][site],
                "frozen site",
            )
            group[site] = row
            rows[site] = (parent / site, row, report["runtime"])
        verify(frozen.summarize(group, plan.SITES, score.MODES) == report["groups"], "frozen denominator")
    return rows, runs


def predictions(site, result, pins, weather, observations, native, *, direct=False):
    parent, row, runtime = result
    if direct:
        verify(
            row.get("supplement") == expand_direct.PROTOCOL
            and not row["training_authorized"]
            and row["target"] == "native"
            and row["initial"] == weather["initial"],
            "native-only diagnostic",
        )
        pins = {k: pins[k] for k in ("pairs", "native", "input")}
    else:
        verify("supplement" not in row, "supplement in registered sample")
    verify(row["pins"] == {("inputs" if k == "input" else k): v for k, v in pins.items()}, "different pair")
    verify(runtime == weather["runtime"] and row["params"] == weather["paper"]["parameter_readback"], "D4 inputs")
    truth = store.pkg.read_npz(parent / "physical.npz", row["physical"])
    store.equal(
        truth, dict(obs=observations[:, :6], annual=core.annual(observations[:, :6]), native_stock=native[:, :2])
    )
    values, calls = {}, {}
    for mode in score.MODES:
        item = row["modes"][mode]
        r = item["call"]
        verify(
            r["parameters"] == row["params"]
            and r["signed"] == (mode == "signed")
            and r["days"] == 18250
            and r["initial_clock"] == 0,
            "frozen clock and parameters",
        )
        if common.scope(site) == 2:
            verify(item["original"]["status"] == r["status"], "legacy control")
        calls[mode] = dict(
            status=r["status"],
            negative_days=r["negative_days"],
            fail_clock=r["first_failure_clock"],
            reason=r.get("reason"),
            call_s=r["call"]["wall_s"],
            wall_s=r["wall_s"],
        )
        if not item["checksum"]:
            verify(
                r["status"] == "failed"
                and r["phase"] == "checked"
                and r["last_clock"] is None
                and "errors_vs_native" not in item,
                "failed trajectory cannot contribute",
            )
            continue
        verify(
            r["status"] == "ok"
            and r["last_clock"] == 876000
            and r["carbon_valid_prefix_days"] == 18250
            and max(r["closure"].values()) < 1e-8
            and (mode == "signed" or r["negative_days"] == 0),
            "score gate",
        )
        data = store.pkg.read_npz(parent / (mode + ".npz"), item["checksum"])
        analysis.observations(data["obs"], r)
        annual = core.annual(data["obs"])
        np.testing.assert_array_equal(data["annual"], annual)
        values[mode] = annual
        costs = windows(native[:, :2], annual[:, :2])
        for span in SPLIT:
            for name, expected in item["errors_vs_native"][span].items():
                np.testing.assert_allclose(costs[span][name], expected, rtol=0, atol=1e-10)
    return values, calls


def scores(site, cohort, native, series, calls, *, supplement=False):
    verify(set(calls) in (set(), set(score.MODES)) and set(series) <= calls.keys(), "incomplete modes")
    for mode in score.MODES:
        call = calls.get(mode, dict(status="outside_supplement" if supplement else "not_admitted"))
        verify((mode in series) == (call["status"] == "ok"), "status or missing stock")
        if mode in calls:
            verify(call["status"] in ("ok", "failed"), "unknown forecast result")
        for span in SPLIT:
            row = dict(site=site, cohort=cohort, mode=mode, span=span, **call)
            if mode in series:
                numbers = windows(native[:, :2], series[mode][:, :2])[span]
                for stat, pair in numbers.items():
                    row.update({stat + "_" + name: x for name, x in zip(STOCK, pair, strict=True)})
            yield row


def aggregate(scores):
    for cohort in ("new", "old"):
        for mode in score.MODES:
            for span in SPLIT:
                attempted = [r for r in scores if (r["cohort"], r["mode"], r["span"]) == (cohort, mode, span)]
                verify(
                    len(attempted) == (6 if cohort == "new" else 2)
                    and len({r["site"] for r in attempted}) == len(attempted),
                    "complete D6 denominator",
                )
                kept = [r for r in attempted if r["status"] == "ok"]
                row = dict(
                    cohort=cohort,
                    mode=mode,
                    span=span,
                    registered=len(attempted),
                    attempted=sum(r["status"] in ("ok", "failed") for r in attempted),
                    success=len(kept),
                )
                if kept:
                    for k in GROUP_METRICS:
                        for var in STOCK:
                            name = k + "_" + var
                            row[name] = float(np.mean([r[name] for r in kept]))
                yield row


def years(site, accepted, q, values):
    for i, y in enumerate(YEARS):
        rec = q["annual"][y]
        row = dict(
            site=site,
            year=y,
            pair_ok=int(accepted),
            year_gate=int(rec["passed"]),
            bad_days=rec["daily"]["over_days"],
            jan_beyond=rec["january"]["beyond"],
            dec_beyond=rec["state"]["beyond"],
            dec_worst=rec["state"]["worst"],
            jan_fail="|".join(sorted(rec["january"]["failed"])),
            dec_fail="|".join(sorted(rec["state"]["failed"])),
            jan_scaled=rec["january"]["max_scaled"],
            dec_scaled=rec["state"]["max_scaled"],
            dec_rstruct_abs=rec["state"]["absolute"]["column.fast.rstruct"],
            dec_carbon_abs=rec["state"]["absolute"]["column.plant.carbon"],
        )
        for source, matrix in values.items():
            row.update({k + "_" + source: v for k, v in zip(score.CARBON, matrix[i], strict=True)})
        yield row


def write(folder, stem, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    verify(fields and records, "empty export " + stem)
    # A group without an accepted trajectory still has metric columns, left blank.
    if stem in ("SCORES", "DIRECT", "GROUPS", "DIRECT_GROUPS"):
        metrics = GROUP_METRICS if stem.endswith("GROUPS") else STATION_METRICS
        names = [k + "_" + v for k in metrics for v in STOCK]
        fields = [k for k in fields if k not in names] + names
    # Keep missing measurements empty while ensuring every line has a visible last column.
    tail = next(k for k in reversed(fields) if all(row.get(k) not in (None, "") for row in records))
    fields.remove(tail)
    fields.append(tail)
    path = folder / ("EXPAND_" + stem + ".tsv")
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return dict(sha256=sha(path.read_bytes()), rows=len(records))


def paired_base(station, arms, storage, pins):
    """Only the matched nominal 50-year series. This is not a time-split roster."""
    site = station["site"]
    (arm,) = [r for r in arms if r["arm"] == "base" and r["site"] == site]
    verify(
        station["eligible"] == station["pair_ok"] == 1
        and arm["evidence"] == "paired_base"
        and arm["native_test"] == arm["compact"] == "pass"
        and arm["days"] == 18250,
        "not an admitted nominal reference",
    )
    (cache,) = [r for r in storage if r["batch"] == f"data-{site}-01" and r["site"] == site]
    verify(cache["cache_pin"] == pins["cache"], "detached cache")
    return dict(
        site=site,
        cohort=station["cohort"],
        usda=station["usda"],
        block=station["block"],
        first=1961,
        last=2010,
        days=arm["days"],
        arm="base",
        **{k: arm[k] for k in (*labels.AXES, "arjv")},
        **{k: cache[k] for k in ("batch", "index", "cache_pin")},
        **{k + "_pin": pins[k] for k in ("input", "native", "pairs", "ledger")},
    )


def rejected(root, station, reports, paths, tabs):
    """Keep the full reference. One prior December is never a compact 50-year series."""
    site = station["site"]
    cold_diag, weather = reports["cold"], reports["input"]
    bad_dir = paths["cold"] / "rejected"
    failure = (bad_dir / "failure.json").read_bytes()
    verify(
        site == expand_cold.SITE
        and sha(failure) == cold_diag["failure"] == expand_cold.FAILURE
        and not cold_diag["training_usable"]
        and cold_diag["diagnostic_only"]
        and cold_diag["inputs"] == sha((paths["input"] / "run.json").read_bytes())
        and (paths["cold"].parent / "physical-01/failure.json").read_bytes() == failure,
        "rejection evidence",
    )
    bad = json.loads(failure)
    native = native_series(paths["native"], reports["native"], weather)
    y = core.annual(native[:, :6])
    stock = audit.stocks(store.pkg.read_npz(bad_dir / "1961.npz", bad["files"]["1961"]))
    event = cold_diag["event"]
    station.update(
        pair_ok=0,
        eligible=0,
        compact_closed=0,
        native_perturb="untested",
        full_gradient="untested",
        inverse_replay="untested",
        native_negative_days=int((native[:, 0] < 0).sum()),
        rejection="warm_branch",
        first_bad_clock=event["clock"],
        min_at_event_K=event["minimum_K"],
        warm_above_K=event["threshold_K"],
        AGB_1961_compact=stock[0],
        BGB_1961_compact=stock[1],
    )
    for arm in plan.arms(root, site):
        params = weather["paper"]["parameter_readback"] * np.asarray(labels.ARMS[arm])
        tabs["ARMS"].append(
            dict(
                site=site,
                arm=arm,
                nominal_pair_ok=0,
                evidence="hold",
                **dict(zip(labels.AXES, params, strict=True)),
                arjv=weather["paper"]["arjv"],
                native_test="unpaired" if arm == "base" else "untested",
                compact="rejected" if arm == "base" else "not_started",
            )
        )
    tabs["SCORES"].extend(scores(site, station["cohort"], y, {}, {}))
    tabs["DIRECT"].extend(scores(site, station["cohort"], y, {}, {}, supplement=True))
    station["comparison"] = "none"
    for year, annual in zip(YEARS, y, strict=True):
        tabs["ANNUAL"].append(
            dict(
                site=site,
                year=year,
                pair_ok=0,
                year_gate="untested",
                **{k + "_native": value for k, value in zip(score.CARBON, annual, strict=True)},
            )
        )
    tabs["RUNS"].append(
        dict(
            site=site,
            stage="physical-01_failed",
            git=bad["git"],
            sha256=sha(failure),
            wall_s=bad["wall_s"],
            cpu_s=bad["cpu_s"],
            peak_mib=bad["peak_mib"],
            cpu=bad["cpu"],
            bytes=sum(p.stat().st_size for p in bad_dir.iterdir() if p.is_file()),
        )
    )


def collect(root, archive, baseline):
    verify(common.CAMPAIGN == plan.NAME and archive.name == "hybrid-expand-837c9fb5", "D6 only")
    zone = root / common.OUT
    sites = exposure()
    models, runs = transfers(zone, baseline)
    tabs = dict(SITES=list(sites.values()), ARMS=[], SCORES=[], DIRECT=[], ANNUAL=[], RUNS=runs, STORAGE=[], READY=[])
    for site, row in sites.items():
        reports, paths = {}, {}
        excluded = site == expand_cold.SITE
        for kind in ("evidence" if excluded else "data", "reference"):
            r, p, cost, receipt = verify_storage(zone, archive, site, kind)
            reports.update(r)
            paths.update(p)
            runs.extend(cost)
            tabs["STORAGE"].append(receipt)
        if excluded:
            verify(site not in models, "rejected sample was forecast")
            rejected(root, row, reports, paths, tabs)
            continue
        pins = stage_pins(reports, paths)
        weather, physical, ledger = (reports[k] for k in ("input", "physical", "ledger"))
        raw = store.pkg.read_npz(paths["physical"] / "daily.npz", physical["files"]["daily"])
        compact = cold.ledger(raw, weather["seed_gC"])
        native = native_series(paths["native"], reports["native"], weather)
        row.update(paired(native, compact, reports, pins))
        ok = bool(row["pair_ok"])
        annual = dict(native=core.annual(native[:, :6]), compact=core.annual(compact[:, :6]))
        np.testing.assert_allclose(annual["compact"], ledger["arms"]["base"]["annual"], rtol=0, atol=1e-10)
        arm_table = list(arm_rows(site, plan.arms(root, site), weather, ledger, ok))
        usable = ok and ledger["arms"]["base"]["signed"]["passed"]
        for arm in arm_table:
            arm["evidence"] = "hold"
            if usable and arm["compact"] == "pass":
                arm["evidence"] = "paired_base" if arm["arm"] == "base" else "compact_only"
        tabs["ARMS"].extend(arm_table)
        if site == "297.0-089.0":
            # This preflight contributes to costs only. It never supplies a score.
            folder = zone / "sites" / site / "pairs-prefix09"
            early, pin = common.verified(folder, site, "pairs")
            verify(
                not early["full"]
                and early["through"] == 1969
                and early["physical"] == pins["physical"]
                and all(v == reports["pairs"]["annual"][k] for k, v in early["annual"].items()),
                "preflight",
            )
            runs.append(
                dict(
                    site=site,
                    stage=folder.name,
                    git=early["git"],
                    sha256=pin,
                    wall_s=early["wall_s"],
                    cpu_s=early["cpu_s"],
                    peak_mib=early["peak_mib"],
                    cpu=early["cpu"],
                    bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
                )
            )
        row.update(
            eligible=int(usable),
            compact_closed=sum(a["compact"] == "pass" for a in arm_table),
            native_perturb="untested",
            inverse_replay="untested",
            full_gradient="untested",
            **ledger["arms"]["base"]["signed"]["counts"],
            negative_half_hours=ledger["arms"]["base"]["signed"]["totals"]["negative_half_hours"],
            legacy_exact="|".join(ledger.get("legacy", {}).get("bitwise_equal", [])),
            instrument_deltas=reports["control"]["trace"]["bits_different"],
            instrument_values=reports["control"]["trace"]["values"],
            **ledger["properties"],
        )
        direct = expand_direct.candidate(reports["pairs"])
        verify(
            (usable or direct) == (site in models) and not (usable and direct), "frozen transfer denominator " + site
        )
        row["comparison"] = "primary" if usable else ("supplement" if direct else "none")
        values, calls, supplemental, extras = {}, {}, {}, {}
        if usable:
            frozen.admit(reports["pairs"])
            tabs["READY"].append(paired_base(row, arm_table, tabs["STORAGE"], pins))
            values, calls = predictions(site, models[site], pins, weather, compact, annual["native"])
        elif direct:
            supplemental, extras = predictions(site, models[site], pins, weather, native, annual["native"], direct=True)
        tabs["SCORES"].extend(scores(site, row["cohort"], annual["native"], values, calls))
        tabs["DIRECT"].extend(scores(site, row["cohort"], annual["native"], supplemental, extras, supplement=True))
        annual.update({"direct_" + mode: v for mode, v in supplemental.items()})
        tabs["ANNUAL"].extend(years(site, ok, reports["pairs"], dict(**annual, **values)))
    tabs["GROUPS"] = list(aggregate(tabs["SCORES"]))
    tabs["DIRECT_GROUPS"] = list(aggregate(tabs["DIRECT"]))
    verify([s["site"] for s in tabs["READY"]] == [s["site"] for s in tabs["SITES"] if s["eligible"]], "nominal list")
    verify(len(tabs["ANNUAL"]) == 400 and len(tabs["ARMS"]) == 40, "eight-site panel")
    return tabs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--baseline", nargs="*", default=[])
    args = p.parse_args()
    verify(args.output.resolve().parent == (args.root / common.OUT).resolve(), "new D6 report only")
    tables = collect(args.root, args.archive, args.baseline)
    args.output.mkdir(exist_ok=False)
    checks = {k: write(args.output, k, v) for k, v in tables.items()}
    report = dict(
        protocol=plan.PROTOCOL,
        physics=common.native.PHYSICS,
        baseline=args.baseline,
        supplement=expand_direct.PROTOCOL,
        code=common.scripts(("expand_results", "expand_plan", "expand_baseline", "expand_direct", "expand_store")),
        tables=checks,
    )
    print(store.seal(args.output, report), checks)


if __name__ == "__main__":
    main()
