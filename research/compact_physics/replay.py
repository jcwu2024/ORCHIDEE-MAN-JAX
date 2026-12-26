"""Route authenticated, nominal, whole-site D5/D6 results. No training or site discovery."""

import csv
import json
from dataclasses import asdict
from functools import cache

import numpy as np

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import expand_cold, hybrid_run
from research.monthly_coarse_graining import multisoil_cache as training
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import domain, experiment, probe
from .evidence import D6, SITES, Frozen, audit

WARM = "141.0-075.0"


def january(case, snapshot):
    import jax

    start, weather, _, _ = inputs.load(case.paths["input"], case.site, last=1965, digest=case.pins["input"])
    days = jax.tree.map(lambda v: v[365:386], weather)
    column = package.rebuild(snapshot)["column"]
    verify(int(column.clock) == 17520, "expected 1961 handoff")
    return probe.checked_block(start["site"], column, start["params"], days, case.weather["njsc"])


def rejected(case, record, failure):
    """Use the original failed control and require an independent short reproduction."""
    cold = case.read("cold")
    verify(
        cold["diagnostic_only"]
        and not cold["training_usable"]
        and cold["failure"] == expand_cold.FAILURE
        and cold["inputs"] == case.pins["input"]
        and cold["paper"] == case.weather["paper"],
        "rejection provenance",
    )
    failed_name, pin = failure
    verify(pin == cold["failure"], "interrupted control not pinned")
    failed = case.parent / failed_name
    raw = audit.checked(failed / "failure.json", cold["failure"])
    verify(not (failed / "complete.json").exists(), "ambiguous completion")
    bad = json.loads(raw)
    verify(
        bad["site"] == case.site
        and bad["inputs"] == case.pins["input"]
        and bad["active"] == 1962
        and expand_cold.ERROR in bad["reason"],
        "cold failure",
    )
    snapshot = package.read_npz(failed / "1961.npz", bad["files"]["1961"])
    try:
        january(case, snapshot)
    except domain.OutOfDomain as exc:
        expected = cold["event"]
        event = exc.event
        verify(event.reason == "soil_temperature" and event.clock == expected["clock"], "changed first exit")
        verify(all(event.details[k] == v for k, v in expected.items() if k not in ("date", "clock")), "exit values")
        record.update(
            failure=cold["failure"],
            diagnostic_restart=bad["files"]["1961"],
            diagnostic_only=True,
            historical_clean_prefix=cold["prefix"],
        )
        raise
    raise ValueError("failed to reproduce the pinned cold rejection")


def resolve(case, folder):
    verify(case.weather["runtime"] == case.ref["runtime"], "incompatible reference")
    events, met = case.forcing()
    details = {}
    native = cache(case.full)

    def compact():
        failure = case.rejection_pin()
        if failure:
            rejected(case, details, failure)
        candidate, pair, daily, snapshots = case.paired(native())
        if D6 and case.site == WARM:
            fields, budget = january(case, snapshots["1961"])
            store.equal(fields, {k: v[365:386] for k, v in daily.items()})
            details.update(
                replay_fields=len(fields),
                replay_days=21,
                replay_exact=True,
                budget=budget,
                diagnostic_restart=case.records["physical"]["files"]["1961"],
            )
        return candidate, pair

    result, reasons = domain.route(case.identity, compact, native, events)
    if result.engine == "full_jax":
        np.testing.assert_array_equal(result.days, native().days, strict=True)
    budget = hybrid_run.audit(result.days, 0.0)
    folder.mkdir()
    path = folder / "days.npy"
    np.save(path, result.days, allow_pickle=False)
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), result.days, strict=True)
    record = dict(
        site=case.site,
        usda=case.weather["njsc"],
        input_identity=case.identity,
        campaign_table=case.table_sha,
        folder=str(case.parent),
        deck=case.deck_record,
        paper=case.weather["paper"],
        receipts=case.pins,
        producers={name: rec["git"] for name, rec in case.records.items()},
        engine=result.engine,
        arm="base",
        first_clock=result.first_clock,
        last_clock=result.last_clock,
        cold=True,
        linked_native_years=len(case.ref["years"]),
        mixed=False,
        observations=met,
        replay=details,
        events=[asdict(e) for e in reasons],
        audit=budget,
        daily=sha(path.read_bytes()),
        fields=list(hybrid_run.FIELDS),
        training_ready=False,
        available_targets=["obs"],
        missing_targets=list(training.TARGETS[1:]),
    )
    experiment.write(folder, record)
    print(case.site, result.engine, [e.reason for e in reasons], budget["endpoint"], flush=True)
    return sha((folder / "run.json").read_bytes())


def summary(folder, site, pin):
    """Round trip the sealed result, including its daily budget, before publishing the table."""
    rec, _ = store.sealed(folder, pin)
    path = folder / "days.npy"
    audit.checked(path, rec["daily"])
    days = np.load(path, allow_pickle=False)
    series = domain.Series(rec["engine"], rec["input_identity"], rec["first_clock"], rec["last_clock"], days)
    series.check("full_jax" if rec["events"] else "compact", rec["input_identity"])
    verify(
        rec["site"] == site
        and rec["arm"] == "base"
        and rec["cold"]
        and not rec["mixed"]
        and not rec["training_ready"]
        and rec["missing_targets"] == list(training.TARGETS[1:])
        and rec["fields"] == list(hybrid_run.FIELDS)
        and hybrid_run.audit(days, 0.0) == rec["audit"],
        "inconsistent site receipt",
    )
    return dict(
        site=site,
        usda=rec["usda"],
        arm=rec["arm"],
        engine=series.engine,
        reasons="|".join(e["reason"] for e in rec["events"]),
        exit_clock=next((e["clock"] for e in rec["events"] if e["stage"] == "runtime"), ""),
        first_clock=series.first_clock,
        last_clock=series.last_clock,
        days=len(days),
        AGB_2010=float(days[-1, 2]),
        BGB_2010=float(days[-1, 3]),
        training_ready=False,
        missing_targets="|".join(rec["missing_targets"]),
        source=rec["receipts"]["native" if rec["events"] else "physical"],
        receipt=pin,
        daily=rec["daily"],
    )


def run(args, record):
    """Read sealed training pilots only. Pre-existing native trajectories must start at clock 1."""
    verify(len(set(args.sites)) == len(args.sites), "duplicate site")
    verify(training.TARGETS[0] == "obs" and len(training.TARGETS) == 15, "changed training schema")
    record.update(sites={})
    rows = []
    for site in args.sites:
        case = Frozen(args.root, site)
        verify(
            record["runtime"] == case.ref["runtime"] and record["physics"] == case.ref["physics"], "runtime mismatch"
        )
        record["sites"][site] = resolve(case, args.output / site)
        rows.append(summary(args.output / site, site, record["sites"][site]))
    table = args.output / "routes.tsv"
    with table.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    record["routes"] = sha(table.read_bytes())


if __name__ == "__main__":
    experiment.execute(run, sites=SITES)
