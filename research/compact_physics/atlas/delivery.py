"""Proof by station. Consolidate pinned experiments, never promote a probe or publish a D9 index."""

import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import domain, experiment, phase_long, scope, unified
from . import census, source

CENSUS = "c0680e8add3d43e4ed4b476bab39575d7ccd8fb16e449fb427b0b8500c906628"
WEATHER = "567093ce8150a3c0b1c87c9a9f3b5f6c98025ee2ca4ff5c9342d9baba94423d9"


def data(path, digest):
    verify(sha(path.read_bytes()) == digest, "changed table")
    return list(csv.DictReader(path.read_text(encoding="utf8").splitlines(), delimiter="\t"))


def completed_years(years, last, key):
    """State counts from complete model years only. The rejected year's suffix is never a thermal record."""
    verify(1960 <= last <= 2010 and list(years) == [str(y) for y in range(1961, last + 1)], "incomplete annual prefix")
    if not years:
        return dict(years_checked=0)
    values = [v[key] for v in years.values()]
    return dict(
        years_checked=len(years),
        through_year=last,
        transition_steps=sum(v["thermal_steps"] for v in values),
        positive_ice_steps=sum(v["hydro_steps"] for v in values),
        max_ice_fraction=max(v["hydro"] for v in values),
        max_thermal_fraction=max(v["thermal"] for v in values),
        max_liquid_gap=max(v["liquid_gap"] for v in values),
    )


def probe(report):
    event = report.get("event")
    complete = report["forward_completed"]
    verify(complete == (not event) and complete == (report["through"] == 2010), "ambiguous domain result")
    if complete:
        verify(report["audit"]["days"] == 18250 and report["audit"]["last_clock"] == 876000, "cold probe length")
        return dict(
            route="needs_pair",
            compact_2010=1,
            lowest_K=report["minimum_K"],
            negative_days=report["negative_gpp"],
            diagnostic_agb=report["end"][0],
            diagnostic_bgb=report["end"][1],
        )
    index = event["clock"] - 1
    verify(0 <= index < 876000, "invalid clock")
    return dict(
        route="requires_full",
        compact_2010=0,
        new_exit=event["reason"],
        exit_clock=index + 1,
        exit_year=1961 + index // 17520,
        exit_day=1 + (index % 17520) // 48,
        exit_step=index % 48 + 1,
        at_K=event.get("at_K", ""),
    )


def negative_count(folder, physical, consumer):
    """A withheld historical panel run has no consumer. Always read the actual signed daily series."""
    obs = phase_long.read(folder / "physical/plain", physical["runs"]["plain"], "daily")["obs"]
    verify(obs.shape == (18250, 6) and np.isfinite(obs).all(), "invalid daily record")
    count = int(np.count_nonzero(obs[:, 0] < 0))
    for receipt in (physical, consumer):
        if receipt and "signed" in receipt:
            verify(receipt["signed"]["counts"]["negative_gpp"] == count, "different signed count")
    return count


def profile_failures(pair):
    """The early route code phase_state does not say which quantity was out of tolerance."""
    counts = {
        k: sum(row["failed"].get(k, {}).get("beyond", 0) for row in pair["phase_states"].values())
        for k in ("liquid", "frozen")
    }
    verify(sum(counts.values()) == pair["phase_beyond"], "unclassified profile excess")
    return counts


def pair_summary(folder, pin, report, check, consumer):
    s = report["site"]
    name = folder.name
    series = unified.selected(folder, pin)
    pair = store.sealed(folder / "pair", report["pair"][1])[0]
    physical = store.sealed(folder / "physical", report["physical"][1])[0]
    ok = report["passed"]
    verify(
        report["reader_passed"] == ok == (not domain.pair_events(pair) and not pair["phase_beyond"])
        and not report["registered"]
        and not report["training_ready"]
        and not report["instrumentation"]
        and check["station"] == [name, pin]
        and check["selected"] == series.engine
        and not check["selection_check"]["bits_different"]
        and check["recomputed"] == report["daily"]
        and check["identity"] == series.identity
        and len(pair["phase_states"]) == 101
        and len(pair["annual"]) == 50,
        "station or gate mismatch",
    )
    verify(
        s in scope.PANEL
        or (
            s in scope.ATLAS
            and physical["signed"]["passed"]
            and physical["signed"]["days"] == 18250
            and report["reference"] == scope.ATLAS[s][1]
        ),
        "unknown pair",
    )
    old = batch = ""
    if ok:
        verify(
            consumer
            and consumer["station"] == [name, pin]
            and consumer["identity"] == series.identity
            and not consumer["training_ready"]
            and not consumer["d9_published"]
            and consumer["signed"]["passed"]
            and len(consumer["targets"]) == 15,
            "no consumer control",
        )
        batch = consumer["actual"]["sha"]
        old = consumer["identical_to_old"] if consumer["old"] else "no_prior_batch"
    else:
        verify(consumer is None and check["fallback_blocks_labels"], "fallback supplied labels")
    daily = pair["daily"]
    counts = profile_failures(pair)
    issues = [x.reason for x in domain.pair_events(pair)] + [k for k, n in counts.items() if n]
    onset = check["onset"]["first"] or {}
    verify(
        bool(issues) == (not ok) and onset.get("daily_index") == daily["first_failed_day"],
        "incomplete gate description",
    )
    gates = dict(
        route_codes=",".join(ev["reason"] for ev in report["events"]),
        failed_checks=",".join(issues),
        day_gate_first_year=onset.get("year", ""),
        day_gate_first_doy=onset.get("day", ""),
        day_gate_fields=",".join(onset.get("exceeded", [])),
        liquid_exceedances=counts["liquid"],
        ice_exceedances=counts["frozen"],
        max_liquid_difference=pair["phase_max_abs"]["liquid"],
        max_ice_difference=pair["phase_max_abs"]["frozen"],
    )
    audit = physical["runs"]["plain"]["audit"]
    years = physical["runs"]["plain"]["years"]
    details = dict(
        site=s,
        usda=report["usda"],
        run=name,
        report=pin,
        reference=report["reference"],
        engine=series.engine,
        **gates,
        first_failed_day=daily["first_failed_day"],
        daily_max=daily["max_abs"],
        days_over=daily["over_days"],
        zero_mismatch=daily["zero_mismatch"],
        year_end_state_fail=sum(int(r["state"]["beyond"] > 0) for r in pair["annual"].values()),
        jan_state_fail=sum(int(r["january"]["beyond"] > 0) for r in pair["annual"].values()),
        phase_exceedances=pair["phase_beyond"],
        end_abs_agb=abs(check["end_difference"][0]),
        end_abs_bgb=abs(check["end_difference"][1]),
        hydro_steps=sum(y["summary"]["hydro_steps"] for y in years.values()),
        heat_steps=sum(y["summary"]["thermal_steps"] for y in years.values()),
        live_residual=audit["closure"]["live_gC"],
        npp_residual=audit["closure"]["npp_gC"],
        prior_replay_changed=check["comparison"]["bits_different"],
        gpp_sign_differences=check["d7_budget"]["signs"],
        d7_biomass_budget=check["d7_budget"]["biomass"],
        d7_process_budget=check["d7_budget"]["processes"],
        old_targets_bits_changed=consumer["old"]["targets"]["bits_different"] if consumer and consumer["old"] else "",
        old_targets_max_abs=consumer["old"]["targets"]["max_abs"] if consumer and consumer["old"] else "",
        d9_batch=batch,
        d9_prior_identical=old,
    )
    for key in (
        "native",
        "compact",
        "end_difference",
        "year_end_max_abs",
        "annual_max_abs",
        "five_year_window_max_abs",
        "change_2010_minus_1995_delta",
    ):
        for suffix, x in zip(("agb", "bgb"), check[key], strict=True):
            details[key + "_" + suffix] = x
    row = dict(
        route="nominal_compact" if ok else "full_selected",
        compact_2010=1,
        paired="passed" if ok else "failed",
        new_exit=gates["failed_checks"],
        **gates,
        labels="research_readback" if ok else "withheld",
        **completed_years(years, 2010, "summary"),
        d9_prior_identical=old,
        checked_run=name,
        checked_pin=pin,
        lowest_K=audit["min_soil_K"],
        negative_days=negative_count(folder, physical, consumer),
        diagnostic_agb=check["compact"][0],
        diagnostic_bgb=check["compact"][1],
    )
    return row, details


def trajectories(s, checked):
    """Mg dry matter per hectare. Both growth curves use their own previous stocks."""
    ref, compact = (np.asarray(checked["annual_ends_" + name]) for name in ("native", "compact"))
    verify(ref.shape == compact.shape == (50, 2) and np.isfinite([ref, compact]).all(), "incomplete trajectories")
    np.testing.assert_array_equal(compact[-1] - ref[-1], checked["end_difference"])
    for i in range(50):
        point = dict(site=s, year=i + 1961, selected=checked["selected"])
        for j, key in enumerate(("agb", "bgb")):
            for label, x in (("native", ref), ("compact", compact)):
                point[key + "_" + label] = x[i, j]
                point[key + "_increment_" + label] = x[i, j] - (x[i - 1, j] if i else 0.0)
            point[key + "_difference"] = compact[i, j] - ref[i, j]
            point[key + "_increment_difference"] = point[key + "_increment_compact"] - point[key + "_increment_native"]
            point[key + "_rolling_five_difference"] = (
                (checked["compact_five_year"][i - 4][j] - checked["reference_five_year"][i - 4][j]) if i >= 4 else ""
            )
        yield point


def soil_control(folder, pin, s, report):
    """Unreleased D5 risk controls. Preserve any original pair rejection, even if annual endpoints agree."""
    verify(
        report["reference"]
        and report["forward_completed"]
        and report["through"] == 2010
        and len(report["years"]) == 50,
        "D5 coverage",
    )
    years = report["years"]
    a = np.asarray([v["native"] for v in years.values()])
    b = np.asarray([v["stocks"] for v in years.values()])
    delta = b - a
    np.testing.assert_array_equal(abs(delta).max(axis=0), report["max_abs_end"])
    row = dict(
        site=s,
        usda=report["material"],
        run=folder,
        pin=pin,
        reference=report["reference"],
        days_over=report["daily"]["over_days"],
        zero_mismatch=report["daily"]["zero_mismatch"],
        first_bad_day=report["daily"]["first_failed_day"],
        max_daily=report["daily"]["max_abs"],
        max_rstruct=max(x["rstruct_difference"] for x in years.values()),
        state_years=",".join(k for k, x in years.items() if x["january"]["beyond"] or x["state"]["beyond"]),
        route="full_only",
        labels="none",
    )
    for k, label in enumerate(("agb", "bgb")):
        row[label + "_end"] = delta[-1, k]
        row[label + "_1995_2010"] = delta[-1, k] - delta[34, k]
        row[label + "_max_abs"] = report["max_abs_end"][k]
    return row


def prefix_summary(states):
    """A prefix ends before the failed year. It is never used as a restart."""
    verify("step1" in states and "day1" in states, "legacy checkpoints")
    bad = [k for k, v in states.items() if v["beyond"]]
    return dict(legacy_boundaries=len(states), legacy_outside=len(bad), legacy_first_outside=bad[0] if bad else "")


def event_check(original, check, links, link):
    """Keep half-hour comparisons separate from daily admission and from the input control."""
    dr = link(links["drivers"])
    j = link(links["journal"])
    tr = link(j["native"])
    s = original["site"]
    verify(
        s == dr["site"] == j["site"] == tr["site"]
        and check["identity"] == dr["identity"] == j["identity"] == tr["identity"]
        and check["inputs"] == dr["inputs"] == original["input"]
        and not dr["delta"]["bits_different"]
        and check["baseline"] == j["source"]
        and tr["reference"] == list(scope.ATLAS[s])
        and tr["event"] == int(original["clock"]) == j["event"]["candidate"] == j["event"]["old"]
        and not tr["delta"]["bits_different"]
        and not tr["native_control"]["bits_different"]
        and tr["stop"] - tr["start"] + 1 == 192,
        "event identity",
    )
    a, b = j["native_clocks"], j["compact_clocks"]
    return dict(
        **prefix_summary(j["legacy_prefix"]),
        driver_bits_changed=dr["delta"]["bits_different"],
        event_run=links["journal"][0],
        event_pin=links["journal"][1],
        event_control=j["controlled"],
        event_half_hour_beyond=j["half_hour"]["beyond"],
        event_changed_fields=",".join(sorted(j["first_bad"])),
        event_thermal_match=a["thermal"] == b["thermal"],
        event_hydro_match=a["hydro"] == b["hydro"],
        event_negative_match=a["negative"] == b["negative"],
        event_thermal_steps=len(b["thermal"]),
        event_hydro_steps=len(b["hydro"]),
        event_min_K=b["min_K"],
        event_peak_ice=b["peak_ice"],
        event_gpp_native=j["native_day"][0],
        event_gpp_compact=j["compact_day"][0],
        event_old_state_beyond=j["old_entry"]["beyond"],
        event_state_beyond=j["final"]["beyond"],
    )


def event_verified(check):
    # Report the original zero-change result even when a separate exact event was recovered.
    exact = not check["prefix_control"]["bits_different"]
    proof = check["direct_cut"]
    return (
        exact == check["prefix_exact"]
        and not check["entry_control"]["bits_different"]
        and not check["event_control"]["bits_different"]
        and bool(check["changed_days"]) != exact
        and (
            exact
            or (
                {"previous_days", "entry", "event"} == set(proof)
                and not any(x["bits_different"] for x in proof.values())
            )
        )
    )


def run(args, record):
    db = source.Snapshot(args.root, record)
    base = args.root / source.OUT
    name, pin = args.candidate
    verify(Path(name).name == name and re.fullmatch(r"evidence-\d{2}\.json", name), "proof list")
    manifest = source.checked(base / "provenance" / name, pin)
    verify(manifest["snapshot"] == source.PIN, "snapshot")

    def link(item):
        key, digest = item
        verify(
            Path(key).name == key
            and (base / key).resolve().parent == base.resolve()
            and re.fullmatch("[0-9a-f]{64}", digest),
            "study boundary",
        )
        r = store.sealed(base / key, digest)[0]
        verify(r["runtime"] == record["runtime"] and r["physics"] == source.PHYSICS, "wrong runtime")
        return r

    census_rows = data(base / "census-01/train.tsv", CENSUS)
    rows = {r["site"]: r for r in census_rows}
    verify(rows.keys() == db.train.keys() and len(census_rows) == len(rows), "roster identity")
    bad = [s for s, r in rows.items() if r["status"] == "failed"]
    verify(bad == db.failed, "duplicate or missing failure")
    raw = link(["weather-01", WEATHER])["sites"]
    control = link(manifest["control"])["sites"]
    after = link(manifest["support"]["after"])["sites"]
    verify(set(after) == set(bad), "local case set")
    depletion = link(manifest["support"]["limit"])
    verify(
        depletion["diagnostic"]
        and not depletion["usable_for_restart"]
        and set(depletion["sites"]) == {s for s in bad if rows[s]["kind"] == "zero"},
        "depletion cases",
    )
    verify(
        set(raw) == {s for s, r in rows.items() if "1" in (r["warn1961_1995"], r["warn1996_2010"])}
        and not set(raw).intersection(bad)
        and set(control) == set(bad),
        "wrong warning or event set",
    )
    for s, r in rows.items():
        r.update(
            route="unchanged",
            compact_2010="",
            paired="unchecked",
            labels="unchecked",
            d9_prior_identical="",
            checked_run="",
            checked_pin="",
        )
        if s in bad:
            local = after[s]
            verify(
                local["clock"] == control[s]["clock"]
                and local["identity"] == control[s]["identity"]
                and not local["control"]["bits_different"],
                "local intervention",
            )
            verify(
                control[s]["clock"] == int(r["clock"])
                and control[s]["plain_close"] == int(r["clock"]) + 48 - int(r["step"])
                and not control[s]["event_control"]["bits_different"]
                and not control[s]["entry_control"]["bits_different"],
                "source day or event mismatch",
            )
            r.update(
                negative_step=",".join(str(j["step"]) for j in control[s]["negative"]),
                day_active_steps=control[s]["active_steps"],
                daylight=control[s]["daylight"],
                dry_daylight=control[s]["dry_daylight"],
                legacy_control_diff=control[s]["prefix_control"]["bits_different"],
                legacy_prefix_exact=control[s]["prefix_exact"],
                legacy_rechecked=bool(control[s]["direct_cut"]),
                legacy_cut_exact=control[s]["direct_exact"],
                legacy_experiment_exact=event_verified(control[s]),
                legacy_plain_day_close=control[s]["plain_close"],
                legacy_recheck_entry_bits=control[s]["direct_cut"].get("entry", {}).get("bits_different", ""),
                legacy_recheck_daily_bits=control[s]["local_response"].get("daily", {}).get("bits_different", ""),
                legacy_recheck_same_exit=(control[s]["local_response"]["error"] == control[s]["error"])
                if control[s]["local_response"]
                else "",
                legacy_event_diff=control[s]["event_control"]["bits_different"],
                unified_event_balance=control[s]["unified_balance"],
                local_thermal_steps=local["summary"]["thermal_steps"],
                local_hydro_steps=local["summary"]["hydro_steps"],
                local_peak_ice=local["summary"]["hydro"],
                route="needs_full_check",
                labels="none",
            )
        if s in depletion["sites"]:
            test = depletion["sites"][s]
            verify(
                test["input"] == r["input"] and test["clock"] == int(r["clock"]) and not test["bad_projection"],
                "depletion identity",
            )
            r.update(
                isolated_days_to_limit=test["projection_exit"],
                isolated_days_upper_bound=test["latest_exit_by_days"],
                real_days_remaining=test["remaining_days"],
            )
        if s in raw:
            ev = raw[s]["first_snow"]
            air = raw[s]["first_air"]
            r.update(
                route="requires_full",
                new_exit="snow_input",
                first_snow_clock=ev["clock"],
                snow_year=ev["year"],
                snow_day=ev["day"],
                snow_step=ev["step"],
                air_cold_clock=air["clock"] if air else "",
                snow_layer="unchecked",
            )
    for s, item in manifest["snow"].items():
        r = link(item)
        verify(
            s in raw and r["site"] == s and r["warning"] == raw[s]["first_snow"] and not r["delta"]["bits_different"],
            "wrong snow evidence",
        )
        rows[s].update(
            snow_layer="observed" if r["peak_depth_m"] > 0 else "none_in_window",
            layer_peak_depth_m=r["peak_depth_m"],
            layer_peak_mass=r["peak_snow"],
            window_peak_melt=r["peak_melt"],
            window_min_soil_K=min(r["min_soil_K"], r["min_bare_K"]),
            window_peak_ice=r["max_ice"],
            checked_run=item[0],
            checked_pin=item[1],
        )
    screened = set()
    for item in manifest["screen"]:
        group = link(item)
        verify(
            group["diagnostic"] and group["snapshot"] == source.PIN and not group["usable_for_restart"], "screen scope"
        )
        for s, r in group["sites"].items():
            verify(
                s not in screened and s in bad and s not in scope.ATLAS and r["input"] == rows[s]["input"],
                "screen collision",
            )
            screened.add(s)
            rows[s].update(
                checked_run=item[0],
                checked_pin=item[1],
                **probe(r),
                **prefix_summary(r["legacy"]),
                **completed_years(r["years"], r["through"], "stats"),
            )
    soils = []
    d5 = manifest["d5"]
    paired = link(d5)
    verify(
        paired["diagnostic"]
        and not paired["usable_for_restart"]
        and set(paired["sites"]) == {"221.0-087.0", "281.0-089.0"},
        "soil controls",
    )
    for s, r in paired["sites"].items():
        verify(rows[s]["status"] == "held_unrun" and int(rows[s]["usda"]) == r["material"], "D5 held training case")
        check = soil_control(d5[0], d5[1], s, r)
        soils.append(check)
        rows[s].update(route="requires_full", paired="D5_control", checked_run=d5[0], checked_pin=d5[1], labels="none")
    pairs = []
    annual = []
    verify(set(manifest["stations"]) == set(scope.PANEL) | set(scope.ATLAS), "public station set")
    for s, links in manifest["stations"].items():
        item = links["station"]
        current = link(item)
        verify(current["site"] == s and s in rows, "other station")
        if s in scope.ATLAS:
            verify(
                s in bad and current["inputs"] == rows[s]["input"] and current["legacy_failure"] == rows[s]["pin"],
                "unmatched failure",
            )
        consumer = link(links["consumer"]) if "consumer" in links else None
        checked = link(links["replay"])
        result, details = pair_summary(base / item[0], item[1], current, checked, consumer)
        annual.extend(trajectories(s, checked))
        if s in scope.ATLAS:
            verify(event_verified(control[s]), "paired experiment has no verified event inlet")
            rows[s].update(event_check(rows[s], checked, links, link))
        rows[s].update(result)
        pairs.append(details)
    verify(set(bad) == screened | set(scope.ATLAS), "partial queue")
    extra = link(manifest["thaw"])
    extra_site = extra["site"]
    verify(
        extra_site == "253.0-111.0"
        and extra["native"] == list(scope.ATLAS[extra_site])
        and not extra["usable_for_restart"]
        and extra["diagnostic"]
        and not any(extra[k]["bits_different"] for k in ("native_control", "delta", "daily", "half")),
        "hydro follow-up",
    )
    rows[extra_site].update(
        hydro_recheck=manifest["thaw"][0],
        hydro_recheck_pin=manifest["thaw"][1],
        hydro_recheck_match=extra["clocks_match"]["hydro"],
        hydro_recheck_halfhour_beyond=extra["half_hour"]["beyond"],
    )
    failures = [rows[s] for s in bad]
    verify(all(r["new_exit"] for r in failures if r["route"] == "requires_full"), "missing domain exit")
    verify(
        all(set(r).issuperset(("legacy_boundaries", "legacy_outside")) for r in failures), "missing prefix comparison"
    )
    record.update(
        proof=args.candidate,
        distribution=dict(Counter(r["route"] for r in failures)),
        t07=dict(Counter(r["route"] for r in failures if r["t07"] == "1")),
        tables={},
        selection_change=False,
    )
    for filename, group in [
        ("train", list(rows.values())),
        ("failures", failures),
        ("warnings", [rows[s] for s in raw]),
        ("stations", pairs),
        ("annual", annual),
        ("soil", soils),
    ]:
        path = args.output / (filename + ".tsv")
        census.write(path, group)
        digest = sha(path.read_bytes())
        verify([r["site"] for r in data(path, digest)] == [r["site"] for r in group], "table readback")
        record["tables"][filename] = dict(sha256=digest, count=len(group))
    db.finish()
    print(record["distribution"], record["t07"], record["tables"])


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
