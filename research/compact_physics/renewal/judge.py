"""Verify the sealed 95-site research survey. A full run never implies label qualification."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import baseline, inventory, oracle, routes
from ..winter import paired
from . import alignment, cohort, evidence, native_index, records, schedule
from .repeat_check import BATCH

ROOT = paired.ROOT / BATCH


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def issued(label, token):
    verify(re.fullmatch(r"(panel|probes|pilot)-[0-9]{2}", label), "unknown allocation")
    spec = schedule.validate(records.data(ROOT / "deploy" / ("ticket-" + label + ".json"), token))
    verify(spec["label"] == label, "batch mismatch")
    return spec


def receipts(label, token):
    spec = issued(label, token)
    base = ROOT / "results" / label
    verify(base.resolve() == base, "path alias")
    rows = {}
    for rank in range(spec["ranks"]):
        folder = base / ("rank-" + str(rank))
        if not (folder / "report.sha").exists():
            continue
        report = records.data(folder / "report.json", (folder / "report.sha").read_text().strip())
        verify(report["rank"] == rank and report["spec"] == spec and report["code"] == spec["code"], "rank")
        for rec in report["results"]:
            key = rec["key"]
            verify(key in spec["keys"] and key not in rows, "duplicate worker")
            rows[key] = dict(rank=rank, job=report["job"], pin=rec["pin"], status=rec["status"])
    for key in spec["keys"]:
        case = cohort.roster()[key]
        home = base / case["role"] / key
        if not (home / "receipt").exists():
            continue
        log, pin = records.read(home, spec["code"], key, spec["scope"], tables=False)
        verify(log["label"] == label and not log["release"], "bound research trial")
        if key in rows:
            verify(rows[key] == dict(rank=log["rank"], job=log["job"], pin=pin, status=log["status"]), "worker receipt")
        worker = base / ("worker-" + str(log["rank"]) + ".log")
        line = f"read {log['rank']} {key} {log['status']} {log.get('through')} {pin}"
        # A sealed rank report precedes the separate-process read. A timeout
        # between the two must not be reported as a successful exit read.
        read = key in rows and worker.is_file() and line in worker.read_text(encoding="utf8").splitlines()
        yield key, (home, log, pin, read)


def bindings(k, log, plan):
    claimed = cohort.roster()[k]
    data = log["input"]
    row = plan["sites"][claimed["site"]]
    verify(
        all(data[a] == v for a, v in claimed.items())
        and data["key"] == k
        and data["plan"] == inventory.PLAN
        and data["columns"] == cohort.COLUMNS
        and data["role"] == row["isolation"]
        and data["deck"] == row["paper"]["deck"]
        and data["date0"] == 715765.0
        and data["njsc"] == row["njsc"]
        and data["flags"]["OK_EXPLICITSNOW"],
        "paper binding",
    )
    params = cohort.parameters(k, np.asarray(row["paper"]["parameter_readback"]), row)
    np.testing.assert_array_equal(params, data["parameters"])
    verify(
        data["arjv"] == row["paper"]["arjv"] and data["executed"] == dict(data["effective"], VCMAX25=float(params[0])),
        "effective parameters",
    )
    verify(len(data["weather"]) == (2 if log["scope"] == "pilot" else 50), "weather duration")
    for y, record in enumerate(data["weather"], 1961):
        verify(
            y == record["year"]
            and record["original_sha"] == plan["files"][f"data/forcing/cruncep_twodeg_{y}.nc"]["sha256"],
            "unverified raw input",
        )


def cost(log):
    rec = {}
    for mode in ("events", "plain", "witness"):
        calls = [v for v in log.get("calls", []) if v["kernel"].startswith(mode + "-")]
        lower = [v for a, v in log.get("builds", {}).items() if a.startswith(mode + "-")]
        rec[mode] = dict(
            calls=len(calls),
            builds=len(lower),
            lower_s=sum(v["lower"]["wall_s"] for v in lower),
            compile_s=sum(v["compile"]["wall_s"] for v in lower),
            execution_s=sum(v["wall_s"] for v in calls),
            cpu_s=sum(v["cpu_s"] for v in calls),
        )
    rec["total"] = dict(
        wall_s=log["wall_s"],
        rss_kib=log["rss_kib"],
        cpu_s=log["cpu_s"],
        raw=sum(v["raw"] for v in log["files"].values()),
        stored=sum(v["bytes"] for v in log["files"].values()),
        prepared=log.get("prepared_s"),
        forward=log.get("forward_s"),
        forward_cpu=log.get("cpu_forward_s"),
    )
    return rec


def checkpoint_audit(log, jan, dec, first, read):
    """Independently bind every stored cut to its own December and observed call order."""
    through = log["through"]
    n = through - 1960
    verify(n > 0 and log["validated_days"] == 365 * n, "history extent")

    def signature(columns, i):
        verify(len(columns) == 70, "annual source fields")
        return records.tree_signature({k: v[i] for k, v in columns.items()})

    def check(name, year):
        verify(1961 <= year <= through, "nonexistent predecessor")
        verify(records.tree_signature(read(name)) == signature(dec, year - 1961), name + " differs from December")

    verify(records.tree_signature(alignment.by_stage(first, "day")) == signature(jan, 0), "wrong initial midnight")
    names = log["files"].keys()
    repeated = log["restarts"]
    verify({k for k in names if k.startswith("cut-")} == {"cut-" + k for k in repeated}, "unassociated checkpoint")
    for year, delta in repeated.items():
        verify(int(year) < through and delta["bits_different"] == 0 and delta["passed"], "invalid restart")
        check("cut-" + year, int(year))
    if "obs-1961" in names:
        check("obs-1961", 1961)
    for y, item in log.get("late", {}).items():
        i = int(y) - 1961
        verify(1 <= i < n and item["year"] == int(y), "continuation window")
        verify(item["initial"] == signature(dec, i - 1) and item["final"] == signature(dec, i), "late endpoint")
    failed = log["status"] == "physical_exit"
    verify(failed == ("last-safe" in names) == ("exit" in log), "exit checkpoint")
    if failed:
        check("last-safe", through)
        error = log["exit"]
        verify(error["lo"] == 17520 * n + 1 and error["hi"] == 17520 * (n + 1), "failed year")
        if error["k"] is not None:
            verify(
                error["lo"] <= error["k"] <= error["hi"]
                and all(error[k] == v for k, v in routes.when(error["k"]).items()),
                "failed clock",
            )
    # Failed annual scans may have stepped past the first violation. A kernel
    # exit clock is never counted towards the number of valid years.
    calls = [v for v in log["calls"] if v["kernel"].startswith("events-")]
    seq = [(48, "start")]
    for i in range(1, n + 1):
        seq.append((i * 17520, "main"))
        if str(1959 + i) in repeated:
            seq.append((i * 17520, "restart"))
    if failed:
        seq.append(((n + 1) * 17520, "rejected"))
    verify([x["clock"] for x in calls] == [k for k, _ in seq], "event clock sequence")
    times = {}
    for call, (_, phase) in zip(calls, seq, strict=True):
        item = times.setdefault(phase, dict(calls=0, wall_s=0.0, cpu_s=0.0))
        item["calls"] += 1
        item["wall_s"] += call["wall_s"]
        item["cpu_s"] += call["cpu_s"]
    return dict(through=through, cuts=len(repeated), safe=failed, observer="obs-1961" in names, times=times)


def stocks(row, full, h, paper, paper_end):
    """Annual means for the scientific test and December endpoints for growth."""
    z = h["days"]
    n = len(z) // 365
    ends = z[364::365, 2:4]
    compact = np.stack([q[:, [2, 3, 0, 1]].mean(0) for q in np.split(z, n)])
    for i in range(n):
        item = dict(key=row["key"], role=row["role"], year=1961 + i)
        for j, name in enumerate(oracle.FIELDS):
            item[name + "_mean"] = compact[i, j]
            if paper is not None:
                item[name + "_paper"] = paper[i, j]
                item[name + "_diff"] = compact[i, j] - paper[i, j]
            if j < 2:
                item[name + "_dec"] = ends[i, j]
                item[name + "_growth"] = ends[i, j] - ends[i - 1, j] if i else None
                if full is not None:
                    f = full[364::365, 2:4]
                    item[name + "_native"] = f[i, j]
                    item[name + "_native_growth"] = f[i, j] - f[i - 1, j] if i else None
                if paper is not None and i >= 48:
                    item[name + "_dec_paper"] = paper_end[i - 48, j]
        j = (i + 1) * 365 - 1
        item.update(
            leaf=h["carbon"][j, 0],
            root=h["carbon"][j, 5],
            live=z[j, 6],
            min_soil_K=h["heat_min"][j - 364 : j + 1].min(),
            year_end_ice_mm=h["ice_end"][j],
            year_end_swe_mm=h["swe_end"][j],
            altmax_m=h["altmax"][j],
            end_supply=h["supply_end"][j],
            uptake_mm=h["uptake"][j - 364 : j + 1].sum(),
        )
        yield item


def label_status(home, m):
    q = m.get("witness")
    if q is None:
        return {}
    out = dict(
        interval_days=q["days"],
        read=bool(q.get("read_ok")),
        error=m.get("observation_failure"),
        unchanged=bool(q.get("unchanged")),
        prefix_exact=q.get("vs_panel", {}).get("bits_different") == 0,
    )
    if not out["read"]:
        return out
    prefix = home / "prefix.npz"
    verify(
        q["days"] == 730
        and sha(prefix.read_bytes()) == q["prefix"]["pin"]
        and q["values"] == 1235 * 730
        and len(q["prefix"]["fingerprints"]) == 2
        and not q["labels_ready"]
        and not q["registered"]
        and not q["training"]
        and m["files"]["mother"]["fields"] == 54,
        "witness",
    )
    return dict(
        **out,
        values=q["values"],
        balance=q["balance"],
        snow_steps=q["snow_steps"],
        bytes={k: m["files"][k]["bytes"] for k in ("mother", "side")},
        prefix=q["prefix"],
        network_snow_input=q["network_snow_input"],
        vs_full=q.get("vs_full"),
        control=q["control"],
    )


def observation_line(row, stats):
    ep = stats["events"]
    pools = stats["pools"]
    row.update(
        temperature_min_K=stats["min_soil"],
        neg_gpp=stats["negative"],
        zero_gpp=stats["zero"],
        first_tiny_day=pools["first_tiny"],
        true_zero_day=pools["first_zero"],
        zero_recovery_day=pools["recovery_zero"],
        mc_gap_steps=ep["hydro_ice"]["steps"],
        gap_only=ep["gap_only"],
        fraction_only=ep["aux_only"],
        concurrent_ice_steps=ep["concurrent"]["steps"],
        longest_concurrent_steps=ep["concurrent"]["length"],
        gap_peak_mm=stats["ice_mm"],
        hydro_ice_dec=len([v for v in stats["ice_years"] if v["actual"]]),
        snow_ice_dec=len([v for v in stats["ice_years"] if v["actual"] and v["swe_mm"] > 0]),
        dry_ice_dec=len([v for v in stats["ice_years"] if v["actual"] and v["swe_mm"] == 0]),
        snow_input_steps=ep["solid_input"]["steps"],
        snow_steps=ep["layer"]["steps"],
        swe_peak_mm=stats["swe_mm"],
        snow_dec=len(stats["snow_years"]),
        refreeze_steps=ep["refreeze"]["steps"],
        alt_clip=len(stats["alt_years"]),
        supply_reopenings=stats["resupply"],
        ice_supply_loss=ep["concurrent_supply_block"]["steps"],
        no_ice_root_gain=ep["concurrent_root_loss"]["steps"],
        local_h_max=stats["max_supply_gain"],
        uptake_after_joint=ep["after_joint"]["with_uptake"],
        block_then_uptake=ep["after_joint"]["with_block_then_uptake"],
        min_altmax=stats["minimum_alt"],
        step_uptake_error=stats["uptake_error"],
        combined_mm=stats["water_max"],
        energy=stats["closure"]["energy"],
        restarted=len(stats["restarted"]),
    )


def deviations(days, paper, score):
    """Keep onset, point failures and sequence failures distinct under the original gates."""
    means = oracle.year_means(days)
    delta = means - paper
    tolerance = 1e-5 + 1e-3 * abs(paper)
    ratios = abs(delta) / tolerance
    mask = abs(delta) > tolerance
    years = np.flatnonzero(mask.any(axis=1))
    onset = int(years[0] + 1961) if len(years) else None
    fields = oracle.FIELDS
    bad = (np.abs(score["bias"]) > 1e-3) | (np.asarray(score["nrmse"]) > 1e-3)
    verify(
        score["first"] == onset and 200 - int(mask.sum()) == score["annual"] and 4 - int(bad.sum()) == score["series"],
        "paper gates",
    )
    i, j = np.unravel_index(ratios.argmax(), ratios.shape)
    return dict(
        first=onset,
        first_fields=",".join(fields[k] for k in np.flatnonzero(mask[years[0]])) if onset else "",
        n_years=int(len(years)),
        last15=int((years >= 35).sum()),
        series_fields=",".join(fields[k] for k in np.flatnonzero(bad)),
        worst_year=int(1961 + i),
        worst_field=fields[j],
        ratio=float(ratios[i, j]),
        gap=float(delta[i, j]),
        expected=float(paper[i, j]),
        threshold=float(tolerance[i, j]),
    )


def assess(key, entry, plan, papers):
    case = cohort.roster()[key]
    row = dict(
        key=key,
        **case,
        program="not_run",
        through=None,
        complete=False,
        new_reason=None,
        exit_k=None,
        paper_ok=None,
        annual_pass=None,
        series_pass=None,
        full_available=key in alignment.KEYS,
        paired=None,
        daily_ok=None,
        state_over=None,
        read_2yr=None,
        label_zero=None,
        teacher=False,
    )
    if entry is None:
        return row, {}, [], [], None
    home, m, pin, rank_read = entry
    row.update(
        receipt=pin,
        label=m["label"],
        job=m["job"],
        code=m["code"],
        program=m["status"],
        through=m.get("through"),
        complete=m["status"] == "complete",
        worker_read=rank_read,
    )
    record = dict(timing=cost(m), sealed=pin)
    if m["status"] == "error":
        row["new_reason"] = "worker_error"
        record["error"] = m["error"]
        return row, record, [], [], None
    bindings(key, m, plan)
    row["usda"] = m["input"]["njsc"]
    # Assets.bind reads the forcing before integrating. This remains a full
    # input inventory even if some modeled years are later rejected.
    weather = m["input"]["weather"]
    if len(weather) == 50:
        row.update(
            input_snow_50y_mm=sum(v["snow"] for v in weather),
            input_snow_years=sum(v["snow"] > 0 for v in weather),
            first_snow_year=next((v["year"] for v in weather if v["snow"] > 0), None),
        )
    if "exit" in m:
        record["exit"] = exit = m["exit"]
        row.update(
            new_reason=exit["reason"],
            exit_k=exit["k"],
            exit_year=exit.get("year"),
            exit_day=exit.get("day"),
            exit_step=exit.get("step"),
        )
    if m["status"] == "short":
        row["new_reason"] = "allocation"

    def read(stem):
        return records.load(home, m, stem)

    if "history" not in m["files"]:
        verify(not row["complete"], "missing completed run")
        return row, record, [], [], None
    h, jan, dec, first = map(read, ("history", "jan", "dec", "first"))
    record["checkpoints"] = checkpoint_audit(m, jan, dec, first, read)
    row["last_safe"] = record["checkpoints"]["safe"]
    stats, links = evidence.survey(h, jan, dec, m)
    record["observed"] = stats
    observation_line(row, stats)
    role, paper, ends, c108 = papers[case["site"]]
    verify(role == case["role"], "no cross-split")
    if key in cohort.PERTURB:
        paper = None
    ref = trial = None
    if row["complete"]:
        verify(len(h["days"]) == 18250 and m["validated_days"] == 18250, "complete")
        z = h["days"][364::365, 2:4]
        row.update(
            AGB=z[-1, 0],
            BGB=z[-1, 1],
            delta15_AGB=z[-1, 0] - z[-16, 0],
            delta15_BGB=z[-1, 1] - z[-16, 1],
            net49_AGB=z[-1, 0] - z[0, 0],
            net49_BGB=z[-1, 1] - z[0, 1],
        )
        if paper is not None:
            score = oracle.original_score(oracle.year_means(h["days"]), paper)
            row.update(
                paper_ok=score["passed"],
                annual_pass=score["annual"],
                series_pass=score["series"],
                C108=bool(c108),
                paper_AGB_gap=z[-1, 0] - ends[-1, 0],
                paper_BGB_gap=z[-1, 1] - ends[-1, 1],
            )
            record["paper"] = score
            detail = deviations(h["days"], paper, score)
            record["annual_errors"] = detail
            row.update({"paper_" + name: value for name, value in detail.items()})
        if key in alignment.KEYS:
            pair, ref = alignment.pair(key, m["input"], h, first, jan, dec, paper)
            record["pair"] = pair
            row.update(
                paired=pair["matched"],
                daily_ok=pair["checks"]["daily"],
                state_over=pair["states"]["over"],
                host=pair["platform"],
                root_mismatch=pair["states"]["mask"],
                daily_over=pair["daily"]["over_days"],
                native_paper=pair["full_paper"]["passed"] if pair["full_paper"] else None,
                first_weather_diffs=len(pair["first_weather_differences"]),
                numeric=pair["numeric"],
                biomass_budget=pair["use_budget"]["biomass"],
                process_budget=pair["use_budget"]["processes"],
                same_first_drivers=pair["calendar_match"],
                d7_same_input=bool(
                    pair["calendar_match"] and pair["use_budget"]["biomass"] and pair["use_budget"]["processes"]
                ),
            )
            if paper is not None:
                base = deviations(ref, paper, pair["full_paper"])
                record["native_annual_errors"] = base
                row.update(native_onset=base["first"], native_onset_fields=base["first_fields"])
            if case["group"] == "control":
                trial = dict(native=ref, compact=h["days"], input=m["input"])
    w = label_status(home, m)
    if w:
        record["readout"] = w
        row.update(read_2yr=w["read"], label_zero=w["unchanged"] and w["prefix_exact"])
    if "late" in m:
        record["late"] = m["late"]
        row["late_observed"] = len(m["late"])
        row["late_exact"] = sum(v["exact"] for v in m["late"].values())
    return row, record, list(stocks(row, ref, h, paper, ends)), [dict(key=key, **v) for v in links], trial


def counts(rows):
    def yes(key):
        return int(sum(bool(v.get(key)) for v in rows))

    return dict(
        n=len(rows),
        sealed=sum(x["program"] != "not_run" for x in rows),
        completed=yes("complete"),
        paper_checked=sum(row["paper_ok"] is not None for row in rows),
        paper=yes("paper_ok"),
        annual_200=sum(row["annual_pass"] == 200 for row in rows),
        sequences_4=sum(row["series_pass"] == 4 for row in rows),
        full_available=yes("full_available"),
        judged=sum(row["paired"] is not None for row in rows),
        daily=yes("daily_ok"),
        numeric=yes("numeric"),
        paired=yes("paired"),
        aligned=yes("same_first_drivers"),
        d7_aligned=yes("d7_same_input"),
        biomass_budget=yes("biomass_budget"),
        process_budget=yes("process_budget"),
        d10=yes("read_2yr"),
        d10_exact=yes("label_zero"),
        released=yes("teacher"),
        snow=yes("snow_steps"),
        gap=yes("mc_gap_steps"),
        ice=yes("concurrent_ice_steps"),
        ice_dec=yes("hydro_ice_dec"),
        ice_dec_without_snow=yes("dry_ice_dec"),
        ice_dec_with_snow=yes("snow_ice_dec"),
        active_layer_limits=yes("alt_clip"),
        snow_dec=yes("snow_dec"),
        supply_loss=yes("ice_supply_loss"),
        local_and_then_flow=yes("block_then_uptake"),
        layer_loss=yes("no_ice_root_gain"),
        min_leaf=yes("first_tiny_day"),
        zero_leaf=yes("true_zero_day"),
        negative=yes("neg_gpp"),
        causes=dict(Counter(x["new_reason"] or x["program"] for x in rows if not x["complete"])),
    )


def calculate(batches):
    rows = cohort.roster()
    cases = {}
    for label, pin in batches.items():
        for k, entry in receipts(label, pin):
            if k in cases:
                verify(cases[k][1]["status"] in ("error", "short"), "duplicate assessment " + k)
            cases[k] = entry
    plan, _ = native_index.inventory()
    papers = baseline.oracles(native_index.OLD)
    ledger = []
    detail = {role: {} for role in cohort.ROLES}
    years = defaultdict(list)
    links = defaultdict(list)
    control = {}
    for k, case in rows.items():
        row, record, annu, handoffs, trial = assess(k, cases.get(k), plan, papers)
        ledger.append(row)
        if record:
            detail[case["role"]][k] = record
            years[case["role"]].extend(annu)
            links[case["role"]].extend(handoffs)
        if trial is not None:
            control[k] = trial
    primary = [x for x in ledger if x["group"] != "control"]
    compare = [x for x in ledger if x["group"] == "control"]
    verify(len(primary) == 95 and len(compare) == 6, "scope")
    outcomes = dict(
        system=counts(primary),
        controls=counts(compare),
        groups={k: counts([x for x in primary if x["group"] == k]) for k in ("snow", "cold", "leaf", "water")},
        roles={k: counts([x for x in primary if x["role"] == k]) for k in cohort.ROLES},
    )
    changes = {
        k: alignment.parameter_effect(k, control[x["site"]], control[k])
        for k, x in rows.items()
        if k in cohort.PERTURB and k in control and x["site"] in control
    }
    info = dict(
        summary=outcomes,
        batches=batches,
        parameter_effects=changes,
        roster=cohort.ROSTER,
        inputs=inventory.PLAN,
        release=False,
        training=False,
        gradient=False,
        assimilation=False,
    )
    return info, primary, compare, years, links, detail


def main(args):
    batches = {}
    for tag in args.batches:
        label, pin = tag.split(":")
        verify(re.fullmatch("[a-f0-9]{64}", pin) and label not in batches, "unique batch")
        batches[label] = pin
    results, primary, controls, years, links, detail = calculate(batches)
    print(json.dumps(results["summary"], ensure_ascii=False))
    if args.write:
        verify(re.fullmatch("survey-[0-9]{2}", args.write), "output")
        out = ROOT / args.write
        verify(out.resolve() == out, "output location")
        out.mkdir()
        table(out / "stations.tsv", primary)
        table(out / "controls.tsv", controls)
        for role, d in detail.items():
            if not d:
                continue
            folder = out / role
            folder.mkdir()
            records.write(folder / "cases.json", records.encode(d))
            table(folder / "yearly.tsv", years[role])
            table(folder / "handoffs.tsv", links[role])
        results["files"] = {f.relative_to(out).as_posix(): sha(f.read_bytes()) for f in out.rglob("*") if f.is_file()}
        print("survey", args.write, records.write(out / "report.json", records.encode(results)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batches", nargs="+")
    cli.add_argument("--write")
    main(cli.parse_args())
