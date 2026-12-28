"""Reconstruct the 669 physical dispositions. A scheduler line is never a scientific result."""

import argparse
import csv
import io
import json
import re
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import archive, baseline, evidence, references, routes
from . import inventory as inv

ROLES = ("train", "dev", "test")
JOB = evidence.RECOVERY
VALID_STATUSES = {"completed", "physical_exit", "task_error", "audit_failed", "forcing_excluded"}


def table(rows):
    verify(rows, "empty evidence")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode("utf-8")


def dump(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def watch(lines, queue):
    """Allow interleaved ranks and exits before the end of the queue, but no repeated claim."""
    started, ended, finish = {}, {}, {}
    for item in lines.splitlines():
        pieces = item.split()
        if not pieces or pieces[0] not in ("BEGIN", "END", "FINISH"):
            continue
        verify(len(pieces) >= 4, "truncated scheduler event")
        stage, rank, s = pieces[:3]
        i = int(rank)
        verify(0 <= i < 24 and i not in finish, "unknown/finished rank")
        if stage == "FINISH":
            verify(int(s) == sum(x["rank"] == i for x in started.values()), "rank total")
            finish[i] = " ".join(pieces[4:])
            continue
        verify(s in queue, "unscheduled station")
        if stage == "BEGIN":
            verify(s not in started and len(pieces) == 6, "duplicate/malformed claim")
            started[s] = dict(rank=i, begin=int(pieces[3]), room=int(pieces[4]), rss_before=int(pieces[5]))
        else:
            verify(
                s in started and s not in ended and started[s]["rank"] == i and pieces[3] in VALID_STATUSES,
                "unexpected result",
            )
            ended[s] = pieces[3]
    return started, ended, finish


def initial(batch, policy):
    """Recover last *logged* checkpoints only. Avoid guessing which half-hour the interruption hit."""
    previous = policy["prior"]
    verify(len(previous) == 40 and len(policy["recover"]) == 19 and len(policy["sealed"]) == 21, "prior")
    raw = inv.pinned(batch / "seals" / (evidence.INITIAL + "-records.tar"), evidence.OP_PIN)
    with tarfile.open(fileobj=io.BytesIO(raw)) as source:
        lines = source.extractfile("census-17767748.out").read().decode().splitlines()
        started = {a[2]: (int(a[1]), int(a[3])) for line in lines if (a := line.split()) and a[0] == "BEGIN"}
        verify(len(started) == 40 and started.keys() == previous.keys(), "initial claims")
        info = {}
        for s, old in previous.items():
            rank, began = started[s]
            verify(rank == old.get("rank", rank), "initial rank")
            x = info[s] = dict(prior_state=old["status"], prior_rank=rank, prior_begin=iso(began))
            if s not in policy["recover"]:
                continue
            mark = [f for f in source if f.name.endswith("/" + s + "/events.log")]
            verify(len(mark) == 1 and old["status"] == "interrupted", "prior interruption")
            log = source.extractfile(mark[0]).read().decode(errors="replace")
            events = re.findall(r"^(control|readout) (19\d\d|20\d\d)\b", log, flags=re.M)
            x["prior_last_logged"] = " ".join(events[-1]) if events else "no_logged_year"
            x["prior_exit"] = "rank_9_killed" if rank == 9 else "cancellation"
    return info


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def disposition(route, r, started, reported):
    if route == "forcing_excluded":
        verify(not (r or started or reported), "unexpected attempt at a screened station")
        return "forcing_excluded"
    if r:
        if r.get("job") == JOB:
            verify(started and reported == r["status"], "receipt vs job")
        else:
            verify(not (started or reported), "duplicate trajectory")
        return r["status"]
    verify(route == "new", "missing reuse")
    if reported:
        return "sealed_awaiting_checks"
    return "started_no_terminal" if started else "not_started"


def tail(r, static):
    if static["route"] == "forcing_excluded":
        k = static["entry_clock"]
        return dict(
            first_reason=static["entry_reason"],
            observed="raw_forcing",
            first_year=static["entry_year"],
            first_day=static["entry_day"],
            first_step=static["entry_step"],
            from_k=k,
            to_k=k,
        )
    e = r.get("stop") or {}
    f = e.get("from_k", e.get("clock"))
    t = e.get("to_k", e.get("clock"))
    if f is not None:
        verify(1 <= f <= t <= 876000, "stop clock")
    when = routes.when(f)
    last = routes.when(t)
    d = when.get("day") if (when.get("year"), when.get("day")) == (last.get("year"), last.get("day")) else None
    y = when.get("year") if when.get("year") == last.get("year") else None
    if "day" in e:
        verify((e["day"], e["year"]) == (d, y), "day mismatch")
    return dict(
        first_reason=e.get("reason"),
        observed=("day" if d else "segment") if f and f != t else ("step" if f else None),
        first_year=y,
        first_day=d,
        first_step=when.get("step") if f == t else None,
        from_k=f,
        to_k=t,
        mode=e.get("mode"),
        stop_value=e.get("value", e.get("details", {}).get("minimum_K")),
        stop_gpp=e.get("gpp"),
        leaf_before=e.get("prior_leaf"),
        leaf_after=e.get("leaf"),
        stop_balance=e.get("balance"),
        stop_min_pool=e.get("minimum_pool"),
        error=(r.get("error") or {}).get("message"),
        reference_remaining_positive_days=r.get("event_match", {}).get("positive_gpp_remaining_days"),
    )


def fields(active):
    flags = {}
    for k in (
        "clock",
        "zero",
        "neg",
        "first_neg",
        "neg_years",
        "min_gpp",
        "min_npp",
        "dry_days",
        "dry_flips",
        "inactive_roots",
        "root_switches",
        "thermal_steps",
        "hydro_steps",
        "surface_steps",
        "min_soil_K",
        "salinity",
    ):
        flags[k] = active.get(k)
    for k in (
        "min_leaf",
        "min_root",
        "min_surface_K",
        "zero_supply_intervals",
        "negative_intervals",
        "supply_transitions",
    ):
        flags[k] = active.get("additional", {}).get(k)
    for k in ("negative_gpp", "negative_root", "reserve_floor", "root_floor", "invalid"):
        flags["signed_" + k] = (active.get("signed") or {}).get(k)
    for k in ("soil", "canopy", "evaporation", "energy", "live_gC", "npp_gC"):
        flags["max_" + k] = active.get("closure", {}).get(k)
    return flags


def research(r):
    match = r.get("match") or {}
    budget = match.get("research")
    if r.get("status") != "completed":
        return None
    if not match:
        return "no_current_full"
    if budget is None:
        return "partial_pair"
    if match["strict"]:
        return "strict"
    if budget["biomass"] and budget["processes"]:
        return "D7_only"
    if budget["biomass"]:
        return "D7_biomass_only"
    return "divergence"


def scores(r):
    p = r.get("paper") or {}
    m = r.get("match") or {}
    q = m.get("daily", {})
    a = m.get("research") or {}
    z = m.get("handoff", {})
    result = dict(
        paper_annual=p.get("passed"),
        paper_points=p.get("annual"),
        paper_series=p.get("series"),
        paper_first_fail=p.get("first"),
        pairs=research(r),
        full_strict=m.get("strict"),
        daily_ok=q.get("passed"),
        daily_over=q.get("over_days"),
        daily_first=q.get("first_failed_day"),
        zero_flips=q.get("zero_mismatch"),
        sign_flips=m.get("signs"),
        first_zero_flip=m.get("first_zero"),
        bad_origin=m.get("origin_bad"),
        bad_jan=m.get("jan_bad"),
        bad_dec=m.get("dec_bad"),
        bad_phase=m.get("phase_bad"),
        bad_dec95=z.get("1995", {}).get("state"),
        bad_jan96=z.get("1996", {}).get("january"),
        d7_biomass=a.get("biomass"),
        d7_processes=a.get("processes"),
        same_jan_forcing=m.get("drivers", {}).get("first_day"),
    )
    for i, k in enumerate(("AGB", "BGB")):
        for name, key in (("end", "ends"), ("growth_2010", "annual"), ("net_1996_2010", "net15")):
            x = r.get(key)
            result[name + "_" + k] = (x if key == "net15" else x[-1])[i] if x else None
        for reference, source, keys in (
            ("paper", p, ("end_delta", "increment2010_delta", "peak")),
            ("full", m, ("end_delta", "end_peak", "inc_peak", "net15", "growth5_peak")),
        ):
            for key in keys:
                result[reference + "_" + key + "_" + k] = source[key][i] if key in source else None
    for i, k in enumerate(("GPP", "NPP")):
        result["full_daily_max_" + k] = q.get("by_field", {}).get(k)
        result["full_daily_rmse_" + k] = m["daily_rmse"][i] if m else None
        result["full_cumulative_" + k] = m["cumulative"][i] if m else None
    return result


def matrix(batch, log, final=False):
    plan = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    screen = json.loads(inv.pinned(batch / "review/screen-01.json", inv.SCREEN))
    entry = routes.census(plan, screen)
    policy = archive.fixed(batch, JOB, evidence.GATE)
    prior = initial(batch, policy)
    spots = baseline.oracles(batch)
    v = json.loads(inv.pinned(batch / "review/oracles/verified.json", references.ORACLES))
    primary = json.loads(inv.pinned(batch / "review/oracles/current-full.json", v["current"]))["sites"]
    checked, sources = evidence.read_all(batch)
    starts, out, finish = watch(log, policy["queue"])
    verify(checked.keys() <= entry.keys(), "unknown station")
    verify(set(s for s, r in entry.items() if r["full_source"]) == set(primary), "independent references")
    if final:
        verify(
            len(finish) == 24
            and set(starts) == set(out) == set(policy["queue"])
            and set(checked) == {s for s, x in entry.items() if x["route"] != "forcing_excluded"},
            "incomplete batch",
        )
    results = []
    for s, raw in entry.items():
        r = checked.get(s, {})
        action = disposition(raw["route"], r, starts.get(s), out.get(s))
        if r:
            verify(r["role"] == raw["role"], "isolation")
            if s in starts:
                verify(starts[s]["rank"] == r["time"]["rank"], "receipt rank")
        if s in policy["sealed"]:
            verify(r.get("job") == evidence.INITIAL, "lost result")
        if raw["route"] == "reuse":
            verify(r.get("scope") == raw["history"], "history")
        if s in primary:
            verify(raw["full_scientific_check"] == ("inside" if primary[s]["passed"] else "outside"), "native vs paper")
        data = dict(
            site=s,
            role=raw["role"],
            longitude=raw["longitude"],
            latitude=raw["latitude"],
            usda=raw["usda"],
            route=raw["route"],
            status=action,
            compact_host=r.get("host"),
            full_host=raw["full_host"],
            full_source=raw["full_source"],
            paper_full_annual=primary.get(s, {}).get("passed"),
            paper_C108=spots[s][3],
            evidence_scope=r.get("scope"),
            full_fields=(6 if raw["full_source"] == "main_7d" else 10) if raw["full_source"] else 0,
            job=r.get("job") or (JOB if s in starts else None),
            rank=starts.get(s, {}).get("rank", r.get("time", {}).get("rank")),
            scheduler_end=out.get(s),
            recovered_attempt=s in policy["recover"],
            integrated=r.get("status") == "completed",
            plain_years=r.get("year_counts", {}).get("plain"),
            label_years=r.get("year_counts", {}).get("labels"),
            switch_bitwise_values=r.get("passed_checks"),
            signed_record=r.get("signed") is not None,
            certified_50y_supervision=False,
            training_authorized=False,
            gradient_authorized=False,
            **tail(r, raw),
            **scores(r),
            **fields(r),
        )
        data.update(
            {k: raw[k] for k in ("raw_min_K", "raw_mean_K", "rain_mm_yr", "snow_mm_yr", "first_snow", "first_air")}
        )
        data.update(prior.get(s, {}))
        data.update(
            readback=sources.get(s),
            compact_digest=r.get("pin"),
            reference_digest=raw.get("reference"),
            forcing_digest=r.get("forcing_digest"),
        )
        results.append(data)
    return results, checked, finish


def stats(rows):
    return dict(
        total=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        routes=dict(Counter(r["route"] for r in rows)),
        roles=dict(Counter(r["role"] for r in rows)),
        exits=dict(Counter(r["first_reason"] for r in rows if r["first_reason"])),
        paired=dict(Counter(r["pairs"] for r in rows if r["pairs"])),
        full_strict_compared=sum(r["full_strict"] is not None for r in rows),
        full_strict_pass=sum(r["full_strict"] is True for r in rows),
        paper_compared=sum(r["paper_annual"] is not None for r in rows),
        paper_pass=sum(r["paper_annual"] is True for r in rows),
        independent_coverage=sum(r["full_fields"] > 0 for r in rows),
        negative_day_sites=sum(bool(r["neg"]) for r in rows),
        thermal_sites=sum(bool(r["thermal_steps"]) for r in rows),
        hydro_sites=sum(bool(r["hydro_steps"]) for r in rows),
        training=False,
        assimilation=False,
        release=False,
    )


def snapshot(batch, watch_path, dest, final=False):
    raw = watch_path.read_bytes()
    rows, _, finish = matrix(batch, raw.decode("utf-8-sig"), final)
    dest.mkdir(exist_ok=True)
    tab = table(rows)
    pin = evidence.write_once(dest / "stations-669.tsv", tab)
    report = dict(
        plan=inv.PLAN,
        gate=evidence.GATE,
        log=watch_path.name,
        log_pin=sha(raw),
        final=final,
        ledger=pin,
        summary=stats(rows),
        finished=finish,
        roles={k: stats([r for r in rows if r["role"] == k]) for k in ROLES},
    )
    evidence.write_once(dest / "dispositions.json", dump(report))
    print(dest, pin, report["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("watch_path", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    snapshot(args.batch, args.watch_path, args.dest, args.final)
