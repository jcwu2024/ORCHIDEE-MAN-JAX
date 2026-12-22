"""B24a independent annual and process readback of the non-feedback LAI substitution."""

import argparse
import csv
import os
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

import numpy as np

from . import bridge_report as audit
from . import bridge_trace as trace
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/canopy")
KINDS, SEEDS, ARMS = ("joint", "rotate"), (43, 71), ("base", "alloc_minus", "alloc_plus")
GROUPS = dict(diagnostic=8, legacy=8, training=38)
OLD_FAILURE = "219.0-109.0"
YEARS = tuple(range(1963, 1969))
DAYS = 6 * 365
CLOCKS = 35040 + 48 * np.arange(1, DAYS + 1)
WINDOWS = dict(first3=(1963, 1965), last3=(1966, 1968), full6=(1963, 1968))
PERIODS = {**{str(y): (y, y) for y in YEARS}, **WINDOWS}
TYPES = ("base", "alloc_response")
FIELDS = (
    "clock",
    "lai",
    "physical_lai",
    "layers",
    "physical_layers",
    "gpp",
    "physical_gpp",
    "changed_gpp",
    "active",
    "physical_active",
    "changed_active",
    "active_changes",
    "sun",
    "h_abs_sum",
    "h_bias_sum",
    "q_abs_sum",
    "q_bias_sum",
    "vcmax",
    "physical_vcmax",
)
PHYSICAL_FIELDS = (
    "clock",
    "physical_lai",
    "physical_layers",
    "physical_gpp",
    "physical_active",
    "physical_vcmax",
    "sun",
)
SCORE_METRICS = (
    "physical_annual_gpp",
    "before_annual_gpp",
    "after_annual_gpp",
    "before_mae",
    "after_mae",
    "before_bias",
    "after_bias",
    "before_daily_mae",
    "after_daily_mae",
    "zero_mae",
    "zero_daily_mae",
)


def source_ids(probe):
    return probe.source_ids() | scripts(("bridge_report", "bridge_canopy_report"))


def window(first, last):
    return slice((first - YEARS[0]) * 365, (last - YEARS[0] + 1) * 365)


def check_packet(data):
    verify(set(FIELDS) <= set(data), "B24a daily trace fields")
    verify(
        all(data[name].shape == (DAYS,) and np.isfinite(data[name]).all() for name in FIELDS),
        "B24a daily trace shape and finite values",
    )
    np.testing.assert_array_equal(data["clock"], CLOCKS)
    for name in ("layers", "physical_layers", "sun", "active", "physical_active", "changed_active", "active_changes"):
        x = data[name]
        limit = 20 if name.endswith("layers") else 48
        verify((x >= 0).all() and (x <= limit).all() and (x == np.floor(x)).all(), ("B24a count range", name))
    verify((data["lai"] >= 0).all() and (data["physical_lai"] >= 0).all(), "B24a nonnegative entering LAI")
    verify(
        (data["active_changes"] >= np.abs(data["active"] - data["changed_active"])).all(), "B24a activity XOR counts"
    )
    for name in ("h", "q"):
        absolute, bias = data[name + "_abs_sum"], data[name + "_bias_sum"]
        verify((absolute >= 0).all() and (absolute + 1e-10 >= np.abs(bias)).all(), "B24a illuminated inlet sums")


def score(physical, before, after, response=False):
    """Equal-weight annual errors, with the full plus-minus response formed first."""
    verify(physical.shape == before.shape == after.shape == (DAYS,), "B24a six-year GPP series")
    rows = {}
    for label, (first, last) in PERIODS.items():
        section = window(first, last)
        p, a, b = (x[section].reshape(-1, 365).sum(1) for x in (physical, before, after))
        d, e = a - p, b - p
        rows[label] = dict(
            years=last - first + 1,
            physical_annual_gpp=float(p.mean()),
            before_annual_gpp=float(a.mean()),
            after_annual_gpp=float(b.mean()),
            before_mae=float(np.abs(d).mean()),
            after_mae=float(np.abs(e).mean()),
            before_bias=float(d.mean()),
            after_bias=float(e.mean()),
            before_daily_mae=float(np.abs(before[section] - physical[section]).mean()),
            after_daily_mae=float(np.abs(after[section] - physical[section]).mean()),
            zero_mae=float(np.abs(p).mean()) if response else None,
            zero_daily_mae=float(np.abs(physical[section]).mean()) if response else None,
        )
        rows[label]["delta_mae"] = rows[label]["after_mae"] - rows[label]["before_mae"]
    return rows


def arm_scores(packets):
    result = {}
    if "base" in packets:
        data = packets["base"]
        result["base"] = score(*(data[k] for k in ("physical_gpp", "gpp", "changed_gpp")))
    if all(a in packets for a in ("alloc_minus", "alloc_plus")):
        minus, plus = (packets[a] for a in ("alloc_minus", "alloc_plus"))
        result["alloc_response"] = score(
            *(plus[k] - minus[k] for k in ("physical_gpp", "gpp", "changed_gpp")), response=True
        )
    return result


def longest_true(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(changes[1::2] - changes[::2], initial=0))


def diagnostics(data):
    rows = {}
    for label, (first, last) in PERIODS.items():
        section = window(first, last)
        x = {k: data[k][section] for k in FIELDS}
        n = len(x["clock"])
        mismatch = x["layers"] != x["physical_layers"]
        activity = x["active_changes"] > 0
        error = np.abs(x["gpp"] - x["physical_gpp"])
        changed_error = np.abs(x["changed_gpp"] - x["physical_gpp"])
        direct = x["changed_gpp"] - x["gpp"]
        index = np.flatnonzero(mismatch)
        first_clock = int(x["clock"][index[0]]) if len(index) else None
        day = (first_clock - 35040) // 48 - 1 if first_clock is not None else None
        sun = int(x["sun"].sum())
        row = dict(
            days=n,
            sun_steps=sun,
            layer_wrong_days=int(mismatch.sum()),
            layer_wrong_rate=float(mismatch.mean()),
            first_wrong_clock=first_clock,
            first_wrong_year=YEARS[0] + day // 365 if day is not None else None,
            first_wrong_day=day % 365 + 1 if day is not None else None,
            longest_wrong_days=longest_true(mismatch),
            before_gpp_abs=float(error.sum()),
            after_gpp_abs=float(changed_error.sum()),
            wrong_layer_before_gpp_abs=float(error[mismatch].sum()),
            wrong_layer_before_gpp_share=float(error[mismatch].sum() / error.sum()) if error.sum() else None,
            wrong_layer_after_gpp_abs=float(changed_error[mismatch].sum()),
            wrong_layer_after_gpp_share=float(changed_error[mismatch].sum() / changed_error.sum())
            if changed_error.sum()
            else None,
            active_steps=int(x["active"].sum()),
            physical_active_steps=int(x["physical_active"].sum()),
            changed_active_steps=int(x["changed_active"].sum()),
            active_change_days=int(activity.sum()),
            active_changes=int(x["active_changes"].sum()),
            active_change_day_rate=float(activity.mean()),
            active_change_step_rate=float(x["active_changes"].sum() / (48 * n)),
            direct_gpp=float(direct.sum()),
            direct_gpp_abs=float(np.abs(direct).sum()),
        )
        for name in ("lai", "layers", "vcmax"):
            p, a = x["physical_" + name], x[name]
            row.update(
                {
                    name + "_physical": float(p.mean()),
                    name + "_predicted": float(a.mean()),
                    name + "_mae": float(np.abs(a - p).mean()),
                    name + "_bias": float((a - p).mean()),
                }
            )
        for name in ("h", "q"):
            row.update(
                {
                    name + "_mae": float(x[name + "_abs_sum"].sum() / sun) if sun else None,
                    name + "_bias": float(x[name + "_bias_sum"].sum() / sun) if sun else None,
                }
            )
        classes = dict(
            layer_wrong_no_activity_change=mismatch & ~activity,
            layer_same_no_activity_change=~mismatch & ~activity,
            activity_change=activity,
        )
        for name, keep in classes.items():
            row.update(
                {
                    name + "_days": int(keep.sum()),
                    name + "_direct_gpp": float(direct[keep].sum()),
                    name + "_direct_gpp_abs": float(np.abs(direct[keep]).sum()),
                }
            )
        np.testing.assert_allclose(
            sum(row[k + "_direct_gpp"] for k in classes), row["direct_gpp"], rtol=1e-12, atol=1e-10
        )
        rows[label] = row
    return rows


def check_groups(records):
    first = next(iter(records.values()))["groups"]
    verify(
        set(first) == set(GROUPS) and all(len(first[k]) == len(set(first[k])) == n for k, n in GROUPS.items()),
        "B24a original 54 named slots",
    )
    sites = [s for group in GROUPS for s in first[group]]
    verify(len(set(sites)) == 54 and OLD_FAILURE in first["legacy"], "B24a original physical failure slot")
    for key, record in records.items():
        verify(
            (record["kind"], record["seed"]) == key
            and record["groups"] == first
            and set(record["sites"]) == set(sites),
            "B24a same ordered roster for both models and seeds",
        )
        for group, site_ids in first.items():
            for site in site_ids:
                item = record["sites"][site]
                verify(
                    item["group"] == group
                    and set(item["arms"]) == set(ARMS)
                    and item["status"] in ("ok", "upstream_failed"),
                    "B24a site and arm status roster",
                )
    return first


def attempt_row(key, group, site, arm, site_record, row):
    status, strict = row["status"], row["strict_status"]
    verify(
        status in ("ok", "upstream_failed") and strict in ("ok", "failed", "upstream_failed"),
        "B24a existing signed/strict statuses",
    )
    verify((status == "upstream_failed") == (strict == "upstream_failed"), "B24a physical upstream status")
    if status == "ok":
        verify(
            site_record["status"] == "ok"
            and row["control_activity"]
            and 0 <= row["control_max_abs"] <= 1e-8
            and 0 <= row["control_c3"] <= 1e-8,
            "B24a replay and unchanged-C3 controls",
        )
    if strict == "failed":
        verify(row.get("strict_reason"), "B24a original strict failure")
    return dict(
        kind=key[0],
        seed=key[1],
        group=group,
        site=site,
        arm=arm,
        status=status,
        reason=row.get("reason") or site_record.get("reason"),
        strict_status=strict,
        strict_reason=row.get("strict_reason"),
        sha=row.get("sha"),
        control_max_abs=row.get("control_max_abs"),
        control_gs=row.get("control_gs"),
        control_c3=row.get("control_c3"),
        control_activity=row.get("control_activity"),
        cpu_s=row.get("cpu_s"),
        wall_s=row.get("wall_s"),
        old_signed_daily=row.get("daily"),
        old_signed_final=row.get("final"),
        physical_report=row.get("reference", {}).get("report"),
        physical_daily=row.get("reference", {}).get("daily"),
    )


def readback(root, probe, records):
    groups = check_groups(records)
    scores, arms, attempts = {}, {}, []
    for group, sites in groups.items():
        for site in sites:
            packets = {}
            for key, record in records.items():
                item = record["sites"][site]
                values = {}
                for arm in ARMS:
                    receipt = item["arms"][arm]
                    attempts.append(attempt_row(key, group, site, arm, item, receipt))
                    if receipt["status"] == "upstream_failed":
                        continue
                    data = probe.read(root, record, site, arm)
                    check_packet(data)
                    values[arm] = data
                    arms[(*key, group, site, arm)] = diagnostics(data)
                packets[key] = values
                for name, by_period in arm_scores(values).items():
                    scores[(*key, group, site, name)] = by_period
            for arm in ARMS:
                found = [packets[key][arm] for key in records if arm in packets[key]]
                verify(len(found) in (0, len(records)), "B24a common physical admission, independent of model")
                for other in found[1:]:
                    for k in PHYSICAL_FIELDS:
                        np.testing.assert_array_equal(found[0][k], other[k], err_msg=f"B24a common {site} {arm} {k}")
            print(group, site, "readback", flush=True)
    verify(len(attempts) == len(KINDS) * len(SEEDS) * 54 * len(ARMS), "B24a complete attempt roster")
    verify(
        all(r["status"] == "upstream_failed" for r in attempts if r["site"] == OLD_FAILURE),
        "B24a original upstream physical failure preserved",
    )
    verify(
        sum(r["status"] == "ok" for r in attempts) == len(KINDS) * len(SEEDS) * 53 * len(ARMS),
        "B24a all physically admitted ordinary forecasts replayed",
    )
    return scores, arms, attempts, groups


def average_field(rows, name):
    values = [r[name] for r in rows if r[name] is not None]
    return mean(values) if values else None


def metric_by_site(scores, kind, seeds, group, sites, name, period):
    matched = {}
    for site in sites:
        keys = [(kind, seed, group, site, name) for seed in seeds]
        if all(key in scores for key in keys):
            rows = [scores[key][period] for key in keys]
            matched[site] = {m: average_field(rows, m) for m in SCORE_METRICS}
            matched[site]["delta_mae"] = matched[site]["after_mae"] - matched[site]["before_mae"]
    return matched


def summary_row(header, matched, sites):
    rows = list(matched.values())
    values = {m: average_field(rows, m) for m in (*SCORE_METRICS, "delta_mae")}
    return dict(
        **header,
        planned=len(sites),
        n=len(rows),
        missing=",".join(s for s in sites if s not in matched),
        **values,
        improved=sum(r["delta_mae"] < 0 for r in rows),
        worsened=sum(r["delta_mae"] > 0 for r in rows),
        tied=sum(r["delta_mae"] == 0 for r in rows),
    )


def summarize(scores, groups):
    summary, site_rows, leave_one = [], [], []
    for kind, seeds, group, name, period in product(KINDS, ((43,), (71,), SEEDS), GROUPS, TYPES, PERIODS):
        seed = "both" if len(seeds) == 2 else seeds[0]
        sites = groups[group]
        header = dict(kind=kind, seed=seed, group=group, metric=name, period=period)
        matched = metric_by_site(scores, kind, seeds, group, sites, name, period)
        row = summary_row(header, matched, sites)
        summary.append(row)
        site_rows.extend(dict(**header, site=site, complete=site in matched, **matched.get(site, {})) for site in sites)
        if period in WINDOWS:
            for omitted in matched:
                remaining = {s: r for s, r in matched.items() if s != omitted}
                reduced = summary_row(header, remaining, [s for s in sites if s != omitted])
                leave_one.append(
                    dict(
                        **reduced,
                        omitted=omitted,
                        all_delta_mae=row["delta_mae"],
                        omission_effect=reduced["delta_mae"] - row["delta_mae"] if reduced["n"] else None,
                    )
                )
    return summary, site_rows, leave_one


def arm_summary(arms, groups):
    rows = []
    for kind, seeds, group, arm, period in product(KINDS, ((43,), (71,), SEEDS), GROUPS, ARMS, PERIODS):
        sites = groups[group]
        by_site = []
        complete = []
        for site in sites:
            keys = [(kind, i, group, site, arm) for i in seeds]
            if all(k in arms for k in keys):
                values = [arms[k][period] for k in keys]
                fields = [k for k in values[0] if not k.startswith("first_wrong_")]
                by_site.append(
                    {k: mean(v[k] for v in values) if all(v[k] is not None for v in values) else None for k in fields}
                )
                complete.append(site)
        row = dict(
            kind=kind,
            seed="both" if len(seeds) == 2 else seeds[0],
            group=group,
            arm=arm,
            period=period,
            planned=len(sites),
            n=len(complete),
            missing=",".join(s for s in sites if s not in complete),
        )
        if by_site:
            for name in by_site[0]:
                row[name] = average_field(by_site, name)
                row[name + "_n"] = sum(x[name] is not None for x in by_site)
        rows.append(row)
    return rows


def gates(summary):
    rows = []
    for name, seed in product(TYPES, SEEDS):
        r = next(
            x
            for x in summary
            if (x["kind"], x["group"], x["metric"], x["period"], x["seed"])
            == ("joint", "training", name, "full6", seed)
        )
        rows.append(dict(**r, minimum_improved=20, passed=r["improved"] >= 20 and r["delta_mae"] < 0))
    stable = {name: all(r["passed"] for r in rows if r["metric"] == name) for name in TYPES}
    return rows, dict(**stable, either=any(stable.values()))


def strict_summary(attempts):
    rows = []
    for kind, seed, group, arm in product(KINDS, SEEDS, GROUPS, ARMS):
        data = [r for r in attempts if (r["kind"], r["seed"], r["group"], r["arm"]) == (kind, seed, group, arm)]
        verify(len(data) == GROUPS[group], "B24a strict attempt denominator")
        rows.append(
            dict(
                kind=kind,
                seed=seed,
                group=group,
                arm=arm,
                planned=len(data),
                signed_ok=sum(r["status"] == "ok" for r in data),
                strict_ok=sum(r["strict_status"] == "ok" for r in data),
                strict_failed=sum(r["strict_status"] == "failed" for r in data),
                upstream_failed=sum(r["strict_status"] == "upstream_failed" for r in data),
                strict_failed_sites=",".join(r["site"] for r in data if r["strict_status"] == "failed"),
            )
        )
    return rows


def save(path, rows):
    if rows:
        return audit.save(path, rows)
    with path.open("x", encoding="utf8", newline="") as stream:
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerow(
            ("kind", "seed", "group", "site", "arm", "status", "reason")
        )
    return dict(count=0, sha=sha(path))


def run(args):
    from . import bridge_canopy_probe as probe

    cpu, wall = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / BASE / "report").resolve()
        and not args.output.exists()
        and probe.BASE == BASE
        and probe.KINDS == KINDS
        and probe.SEEDS == SEEDS
        and probe.ARMS == ARMS
        and set(probe.GROUPS) == set(GROUPS)
        and sha(probe.PLAN) == probe.PLAN_SHA
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B24a registered report",
    )
    source = source_ids(probe)
    records, evidence = {}, {}
    for kind, seed in product(KINDS, SEEDS):
        record, digest = probe.sealed(root, kind, seed, ident)
        records[kind, seed], evidence[f"{kind}/{seed}"] = record, digest
    scores, arms, attempts, groups = readback(root, probe, records)
    summary, site_rows, leave_one = summarize(scores, groups)
    gate_rows, stable = gates(summary)
    arm_rows = [
        dict(kind=k, seed=i, group=g, site=s, arm=a, period=w, **r)
        for (k, i, g, s, a), by_period in arms.items()
        for w, r in by_period.items()
    ]
    costs = [
        dict(
            kind=k,
            seed=i,
            **{
                name: record.get(name)
                for name in ("cpu", "cpu_s", "wall_s", "peak_mib", "peak_private_mib", "private_mib", "git")
            },
        )
        for (k, i), record in records.items()
    ]
    tables = dict(
        ANNUAL=[r for r in site_rows if r["period"] not in WINDOWS],
        WINDOWS=[r for r in site_rows if r["period"] in WINDOWS],
        SUMMARY=summary,
        LEAVE_ONE_OUT=leave_one,
        ARM_DIAGNOSTICS=arm_rows,
        ARM_SUMMARY=arm_summary(arms, groups),
        GATES=gate_rows,
        ATTEMPTS=attempts,
        STRICT_SUMMARY=strict_summary(attempts),
        FAILURES=[r for r in attempts if r["status"] != "ok" or r["strict_status"] != "ok"],
        COST=costs,
    )
    verify(
        source_ids(probe) == source
        and sha(probe.PLAN) == probe.PLAN_SHA
        and process.cpu_affinity() == [args.cpu]
        and all(sha(probe.location(root, k, i) / "run.json") == evidence[f"{k}/{i}"] for k, i in records),
        "B24a unchanged report sources and run seals",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {name: save(args.output / ("BRIDGE_CANOPY_" + name + ".tsv"), rows) for name, rows in tables.items()}
    memory = process.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        protocol=probe.PLAN_SHA,
        evidence=evidence,
        provenance={
            f"{k}/{i}": {name: record[name] for name in ("original", "candidate", "inputs")}
            for (k, i), record in records.items()
        },
        groups=groups,
        windows=WINDOWS,
        stable=stable,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", stable, result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(args)
