"""Autonomous six-year development validation for the two window-training checkpoints."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import (
    daily_assess,
    projection_review,
    rooted_assess,
    shared_assess,
    shared_data,
    shared_score,
    signed_audit,
    spatial_evidence,
    weak_directions,
)
from .compact_run import ENV, OBS
from .daily_labels import ARMS as MULTIPLIERS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .response_timing_run import physical_check

ARMS = ("base", "mixed_lo", "mixed_hi")
BACKENDS = ("strict", "signed")
PLAN = Path(__file__).with_name("WINDOW_PROTOCOL.md")
SOURCES = tuple(
    dict.fromkeys(
        signed_audit.SOURCES
        + weak_directions.SOURCES
        + ("response_timing", "response_timing_run", "window_fit", "window_assess")
    )
)
HISTORICAL_STRICT = "b009a2002d3c9a114b168e787772dc8879865ee9bc4494a852b609f329f196d5"
HISTORICAL_SIGNED = "760b54653adbf424642e2bc55b938eec0dfac0a1b5c3c75d5649002c3129d8ef"
HISTORICAL_FIT = dict(
    report="1be0a67487f735a5a8f71783e97f65cecf55a034072d1814a1184ffac6a40681",
    step=730,
    weights="fba38f4065707d998cf0de65f28e0b064a16b4b730ff2045b4348e4e219c5721",
    network=dict(seed=17, width=24, memory=48),
)


def historical_reports(base, roster, physics, mode):
    """Bind only the original checked_control development predictions for short."""
    if mode != "short":
        return {}
    pilot = base / "v2_20261220"
    strict_folder = pilot / "validation/checked_control"
    signed_folder = pilot / "signed_audit/checked_control"
    strict, strict_sha = spatial_evidence.report(strict_folder, "validation", "checked_control", {})
    signed, signed_sha = weak_directions.complete_report(signed_folder)
    verify(strict_sha == HISTORICAL_STRICT and signed_sha == HISTORICAL_SIGNED, "frozen historical report digests")
    group = signed["groups"]["validation"]
    key = shared_assess.fingerprint("rooted", HISTORICAL_FIT, physics, scripts(rooted_assess.Rooted.sources))
    signed_key = shared_assess.fingerprint("signed_rooted", HISTORICAL_FIT, physics, scripts(signed_audit.SOURCES))
    verify(
        strict["roster"] == group["roster"] == roster
        and strict["physics"] == signed["physics"] == physics
        and strict["freeze"] is None
        and strict["candidate"] == signed["strict_candidate"] == key
        and signed["signed_candidate"] == signed_key
        and group["strict_report"] == strict_sha
        and signed["source"] == scripts(tuple(signed["source"]))
        and signed["tolerance"] == signed_audit.ATOL,
        "historical development audit identity",
    )
    verify(
        spatial_evidence.close(group["strict_summary"], strict["summary"])
        and spatial_evidence.close(group["summary"], shared_score.summary(group["sites"])),
        "historical validation summary",
    )
    for row in roster["rows"]:
        site = row["site"]
        if row["status"] == "admitted":
            verify(
                tuple(strict["sites"][site]["arms"]) == tuple(group["sites"][site]["arms"]) == ARMS,
                "historical development arm order",
            )
        else:
            excluded = dict(status="physical_" + row["status"], reason=row["reason"])
            verify(strict["sites"][site] == group["sites"][site] == excluded, "historical physical status")
    return {
        "strict": (strict_folder, strict_sha, strict["sites"]),
        "signed": (signed_folder / "validation", signed_sha, group["sites"]),
    }


def compare(strict, signed):
    """Keep existing signed-domain comparison and add explicit clock and observation signs."""
    result = weak_directions.overlap(strict, signed)
    left, right = strict[0], signed[0]
    if result["status"] == "overlap":
        clock = bool(np.array_equal(left["clock"], right["clock"]))
        signs = np.count_nonzero(np.sign(left["obs"]) != np.sign(right["obs"]), axis=0)
        result.update(
            clock_match=clock,
            observation_sign_mismatches=dict(zip(OBS, signs.tolist(), strict=True)),
        )
        result["passed"] = result["passed"] and clock and not bool(signs.any())
    return result


def forecasts(case, row, predictors, dest, historical):
    """Run all six forecasts before opening any teacher labels."""
    verify(tuple(row["arms"]) == ARMS, "development three-arm design")
    site = row["site"]
    entries = {backend: {} for backend in BACKENDS}
    predictions = {backend: {} for backend in BACKENDS}
    overlap = {}
    for backend in BACKENDS:
        (dest / backend).mkdir(parents=True)
    for arm in ARMS:
        params = case.params * np.asarray(MULTIPLIERS[arm])
        runs = {}
        for backend in BACKENDS:
            fields, final, report = runs[backend] = weak_directions.attempt(predictors[backend], case, params)
            report["parameters"] = params.tolist()
            entries[backend][arm] = report
            weak_directions.persist(dest / backend, arm, fields, final, report)
            if fields is not None:
                predictions[backend][arm] = fields["obs"]
            if backend in historical:
                folder, _, sites = historical[backend]
                old = sites[site]["arms"][arm]
                if old["status"] == "ok":
                    np.testing.assert_array_equal(old["parameters"], params)
                report["historical"] = weak_directions.repeat_check(folder, site, arm, old, runs[backend])
        overlap[arm] = compare(runs["strict"], runs["signed"])
    return entries, predictions, overlap


def reference(panel, row, case, physics):
    """Verify original development label gates and return the three daily targets."""
    label, params, clock = spatial_evidence.physical_metadata(panel, row, physics)
    np.testing.assert_array_equal(params, case.params)
    np.testing.assert_array_equal(clock, case.days.end_clock)
    verify(clock[0] == 35088 and clock[-1] == 140160 and len(clock) == 2190, "fixed 1963-1968 development clock")
    verify(label["caller"] == scripts(("panel_labels",)), "label caller")
    verify(
        label["panel"]
        == dict(selection=shared_data.SELECTION, group="validation", admission=row["case_receipt"], arms=list(ARMS)),
        "development label provenance",
    )
    observations, receipt = {}, {}
    for arm in ARMS:
        actual, z = shared_data.reference(panel, row, case, arm)
        teacher = label["arms"][arm]
        verify(teacher["sha"] == row["arms"][arm], "teacher label digest")
        np.testing.assert_array_equal(teacher["multipliers"], MULTIPLIERS[arm])
        np.testing.assert_array_equal(teacher["parameters"], actual)
        closure = physical_check(case, z, teacher, clock)
        receipt[arm] = dict(
            sha256=teacher["sha"], parameters=actual.tolist(), closure=closure, last_clock=int(clock[-1])
        )
        observations[arm] = z["obs"]
    return observations, receipt


def score_entry(actual, predicted, arms):
    """Formal A/D on complete sites, with partial-base and daily diagnostics retained."""
    verify(tuple(actual) == ARMS and tuple(arms) == ARMS, "matched three-arm evaluation")
    verify(
        set(predicted) == {arm for arm, attempt in arms.items() if attempt["status"] == "ok"},
        "forecast success receipts",
    )
    result = dict(status="ok" if len(predicted) == len(ARMS) else "model_failed", arms=arms)
    for arm, prediction in predicted.items():
        diagnostics = daily_assess.scores(actual[arm], prediction, (1095,))
        arms[arm]["diagnostics"] = diagnostics
        if arm == "base":
            result["base"] = projection_review.base_metrics(actual[arm], prediction, diagnostics["periods"]["all"])
            truth, estimate = shared_score.periods(actual[arm]), shared_score.periods(prediction)
            scales = np.maximum([shared_score.rms(v) for v in truth], shared_score.FLOOR)
            error = [float(shared_score.rms(b - a) / s) for a, b, s in zip(truth, estimate, scales, strict=True)]
            result["B"] = float(np.mean(error))
            result["base"]["shared_scale_error"] = dict(zip(OBS, error, strict=True))
    if result["status"] == "ok":
        result["score"] = shared_score.score(actual, predicted)
        verify(
            spatial_evidence.close(result["base"]["shared_scale_error"], result["score"]["trajectory"]["base"]),
            "base and formal scale identity",
        )
    return result


def channels(sites):
    """Equal arm weight within each complete site, then equal site statistics."""
    complete = {site: row["score"] for site, row in sites.items() if row["status"] == "ok"}

    def metric(table, variable, arm=None):
        values = {}
        for site, row in complete.items():
            data = row[table]
            values[site] = float(np.mean([v[variable] for v in data.values()])) if arm is None else data[arm][variable]
        return projection_review.statistics(values)

    return {
        "trajectory": {v: metric("trajectory", v) for v in OBS},
        "response": {v: metric("response", v) for v in OBS},
        "base": {v: metric("trajectory", v, "base") for v in OBS},
        "by_arm": {
            arm: {
                "trajectory": {v: metric("trajectory", v, arm) for v in OBS},
                **({"response": {v: metric("response", v, arm) for v in OBS}} if arm != "base" else {}),
            }
            for arm in ARMS
        },
    }


def backend_summary(sites):
    """Official complete cohort plus separate base, closure, failure and historical denominators."""
    arms = [a for row in sites.values() for a in row.get("arms", {}).values()]
    good = [a for a in arms if a["status"] == "ok"]
    history = [a["historical"] for a in arms if "historical" in a]
    summary = shared_score.summary(sites)
    base = projection_review.summarize_base(sites)
    base["B"] = projection_review.statistics({s: r["B"] for s, r in sites.items() if "B" in r})
    base["shared_scale_channels"] = {
        v: projection_review.statistics({s: r["base"]["shared_scale_error"][v] for s, r in sites.items() if "B" in r})
        for v in OBS
    }
    summary.update(
        channel_summary=channels(sites),
        B=projection_review.statistics({s: r["B"] for s, r in sites.items() if r["status"] == "ok"}),
        base_summary=base,
        execution=dict(
            attempted_arms=len(arms),
            successful_arms=len(good),
            failed_arms=len(arms) - len(good),
            negative_days=sum(len(a.get("negative", [])) for a in good),
            arms_with_negative=sum(bool(a.get("negative")) for a in good),
            closure_max={k: max((a["closure"][k] for a in good), default=None) for k in ("live_gC", "npp_gC")},
        ),
        historical=dict(
            compared_arms=len(history),
            matched_arms=sum(a["passed"] for a in history),
            all_matched=all(a["passed"] for a in history) if history else None,
            max_abs=max((a["max_abs"] for a in history if "max_abs" in a), default=None),
        ),
    )
    return summary


def summarize(sites):
    by_backend = {b: {site: row[b] for site, row in sites.items()} for b in BACKENDS}
    summary = {b: backend_summary(rows) for b, rows in by_backend.items()}
    common = [s for s in sites if all(by_backend[b][s]["status"] == "ok" for b in BACKENDS)]
    all_comparisons = [v for row in sites.values() for v in row.get("comparison", {}).values()]
    matches = [a for a in all_comparisons if a["status"] == "overlap"]
    summary["common"] = dict(
        sites=common,
        **{b: backend_summary({s: by_backend[b][s] for s in common}) if common else None for b in BACKENDS},
    )
    summary["comparison"] = dict(
        **signed_audit.comparison_summary(
            {
                s: {
                    "arms": {
                        k: {"comparison": v, "negative": r["signed"]["arms"][k].get("negative", [])}
                        for k, v in r.get("comparison", {}).items()
                    }
                }
                for s, r in sites.items()
            }
        ),
        common_clock_mismatches=sum(not a["clock_match"] for a in matches),
        common_sign_mismatches={k: sum(a["observation_sign_mismatches"][k] for a in matches) for k in OBS},
    )
    return summary


def run(args):
    from . import window_fit

    start_wall, start_cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and os.environ.get("PJRT_NPROC") == "1", "single CPU process")
    verify(
        all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    meta = window_fit.verify_fit(args.root, args.fit)
    verify(
        meta["mode"] in ("short", "extended")
        and meta["completed"] == 730
        and meta["roster"]["group"] == "train"
        and len(meta["roster"]["rows"]) == 32,
        "verified window training",
    )
    ck = shared_assess.provenance(args.fit, 730, meta["roster"])
    source = scripts(SOURCES)
    record = dict(
        **identity(args),
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        format=1,
        group="validation",
        mode=meta["mode"],
        fit_path=str(args.fit.resolve()),
        fit=ck,
        source=source,
        plan=sha(PLAN.read_bytes()),
        obs=list(OBS),
        arms=list(ARMS),
        sites={},
        builds={},
    )
    verify(record["physics"] == meta["physics"], "window training physical tree")
    base = args.root / "outputs/research/monthly_coarse_graining"
    panel = base / "compact_20261219/panel"
    roster = shared_data.roster(panel, "validation")
    verify(
        len(roster["rows"]) == 8
        and sum(r["status"] == "admitted" for r in roster["rows"]) == 7
        and roster["prefix"] is None,
        "original development roster",
    )
    record.update(
        roster=roster,
        candidate=shared_assess.fingerprint("rooted", ck, record["physics"], scripts(rooted_assess.Rooted.sources)),
        signed_candidate=shared_assess.fingerprint(
            "signed_rooted", ck, record["physics"], scripts(signed_audit.SOURCES)
        ),
    )
    historical = historical_reports(base, roster, record["physics"], record["mode"])
    record["historical"] = {key: value[1] for key, value in historical.items()}
    strict = rooted_assess.Rooted(args.fit, ck)
    predictors = dict(strict=strict, signed=weak_directions.Signed(strict, record["builds"]))
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - start_cpu,
            wall_s=perf_counter() - start_wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(args.output / "run.json", record)

    persist()
    for row in roster["rows"]:
        site = row["site"]
        if row["status"] != "admitted":
            failure = dict(status="physical_" + row["status"], reason=row["reason"])
            record["sites"][site] = dict(**failure, **{b: failure.copy() for b in BACKENDS})
            persist()
            continue
        case = shared_data.load_case(panel, ident, record["physics"], row)
        receipts, predictions, comparisons = forecasts(case, row, predictors, args.output / site, historical)
        # All target data are opened after successful or failed autonomous attempts.
        actual, labels = reference(panel, row, case, record["physics"])
        entry = dict(
            status="physically_admitted",
            origin=case.origin,
            reference=labels,
            comparison=comparisons,
            **{b: score_entry(actual, predictions[b], receipts[b]) for b in BACKENDS},
        )
        record["sites"][site] = entry
        persist()
        print(site, *(f"{b}={entry[b]['status']}" for b in BACKENDS), flush=True)

    verify(source == scripts(SOURCES) and record["plan"] == sha(PLAN.read_bytes()), "assessment sources changed")
    verify(shared_data.roster(panel, "validation") == roster, "development roster changed")
    verify(shared_assess.provenance(args.fit, 730, meta["roster"]) == ck, "checkpoint report changed")
    verify(spatial_evidence.digest(args.fit / meta["checkpoints"]["730"]["file"]) == ck["weights"], "weights changed")
    verify(
        {k: v[1] for k, v in historical_reports(base, roster, record["physics"], record["mode"]).items()}
        == record["historical"],
        "historical receipts changed",
    )
    record.update(summary=summarize(record["sites"]), status="complete")
    persist()
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="validation"))
    return record


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "fit", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
