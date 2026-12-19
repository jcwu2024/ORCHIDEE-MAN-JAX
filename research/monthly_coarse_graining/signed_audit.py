"""Supplementary independent signed-domain forecast audit for train/validation only."""

import argparse
import json
import os
import re
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import (
    compact_package as package,
)
from . import (
    daily_assess,
    daily_run,
    process_control,
    process_fit,
    projection_review,
    rooted_assess,
    shared_assess,
    shared_data,
    shared_score,
    signed_fit,
    spatial_evidence,
)
from .compact_run import OBS, compile_checked, execute
from .daily_fit import FIT_ARMS
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ATOL = 1e-8
DAYS = 2190
SOURCES = tuple(
    dict.fromkeys(
        rooted_assess.Rooted.sources
        + signed_fit.SOURCES
        + process_fit.CHECKS
        + ("projection_review", "spatial_evidence", "signed_audit")
    )
)
NEGATIVE_EVENT = re.compile(
    r"unsupported plant transition at\s+(\d+)\s+gpp=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


def negative_event(reason):
    """Only the strict checker with a reported negative GPP identifies a negative-day failure."""
    found = NEGATIVE_EVENT.search(reason)
    if found:
        clock, gpp = int(found[1]), float(found[2])
        if np.isfinite(gpp) and gpp < 0:
            return dict(clock=clock, gpp=gpp)
    return None


def negative_days(gpp, clock):
    return [dict(clock=int(clock[i]), gpp=float(gpp[i])) for i in np.flatnonzero(gpp < 0)]


def compare_fields(previous, current):
    """Preserve the original discrete fields and 1e-8 absolute tolerance on floating fields."""
    verify(previous.keys() == current.keys(), "strict/signed numeric schema")
    errors = {}
    for name, x in previous.items():
        y = current[name]
        verify(x.shape == y.shape and x.dtype == y.dtype, f"strict/signed shape or dtype: {name}")
        verify(np.isfinite(x).all() and np.isfinite(y).all(), f"strict/signed finite field: {name}")
        errors[name] = float(np.max(abs(x - y))) if x.dtype.kind == "f" else float(np.any(x != y))
    return errors


def compare_success(old, old_end, new, new_end):
    daily = compare_fields(old, new)
    end = compare_fields(old_end, new_end)
    mismatch = int(np.count_nonzero((old["obs"][:, 0] == 0) != (new["obs"][:, 0] == 0)))
    signed_negative = int((new["obs"][:, 0] < 0).sum())
    verify((old["obs"][:, 0] >= 0).all(), "strict daily nonnegative branch")
    maximum = max(*daily.values(), *end.values())
    return dict(
        status="overlap",
        passed=maximum <= ATOL and mismatch == 0 and signed_negative == 0,
        tolerance=ATOL,
        max_abs=maximum,
        daily=daily,
        final=end,
        obs_max_abs=dict(zip(OBS, np.max(abs(old["obs"] - new["obs"]), axis=0).tolist(), strict=True)),
        zero_mismatches=mismatch,
        strict_zeros=int((old["obs"][:, 0] == 0).sum()),
        signed_zeros=int((new["obs"][:, 0] == 0).sum()),
        signed_negative_days=signed_negative,
    )


def compare_failures(strict, current=None, clock=None, reason=None):
    """Keep a recovered negative failure separate from other strict failures."""
    if strict["status"] == "ok":
        verify(reason is not None and current is None, "strict succeeded, signed failed")
        return dict(status="signed_failed_with_strict_ok", passed=False, signed_reason=reason)
    event = negative_event(strict["reason"])
    result = dict(strict_reason=strict["reason"], strict_negative_event=event)
    if current is None:
        return dict(status="both_failed", signed_reason=reason, **result)
    result.update(status="strict_failed_signed_ok", negative_days=int((current < 0).sum()))
    if event is not None:
        at = np.flatnonzero(clock == event["clock"])
        verify(len(at) == 1, "strict failure clock missing from signed trajectory")
        gpp = float(current[at[0]])
        result.update(
            signed_gpp_at_strict_event=gpp,
            signed_event_abs_gap=abs(gpp - event["gpp"]),
            negative_recovered=gpp < 0 and abs(gpp - event["gpp"]) <= ATOL,
        )
    return result


def photo_error(pred, truth):
    error = pred - truth
    absolute = float(abs(error).sum())
    return dict(
        signed_sum=float(error.sum()),
        daily_bias=float(error.mean()),
        daily_mae=float(abs(error).mean()),
        daily_abs=absolute,
        daily_abs_fraction=projection_review.ratio(absolute, float(truth.sum())),
    )


def conditional_metrics(values, physical_values, terms, physical_terms, gpp, draw, autonomous, clock):
    """Compare conditional source controls and the exact training losses without changing either trace."""
    target = np.column_stack((gpp, draw))
    verify(values.shape == physical_values.shape == target.shape and target.shape[1] == 2, "condition shape")
    expected = process_control.oracle(values, gpp, draw)
    expected_physical = process_control.oracle(physical_values, gpp, draw)
    oracle_gap = float(max(abs(terms - expected).max(), abs(physical_terms - expected_physical).max()))
    physical_gap = np.max(abs(physical_values - target), axis=0)
    zero_mismatch = int(np.count_nonzero((physical_values[:, 0] == 0) != (gpp == 0)))
    passed = bool(max(physical_gap) <= ATOL and zero_mismatch == 0 and oracle_gap <= ATOL)
    return dict(
        status="ok",
        passed=passed,
        physical_control=dict(
            max_abs=dict(zip(process_fit.TERMS, physical_gap.tolist(), strict=True)),
            zero_mismatches=zero_mismatch,
            terms=physical_terms.tolist(),
        ),
        terms=dict(zip(process_fit.TERMS, terms.tolist(), strict=True)),
        oracle=expected.tolist(),
        oracle_max_abs=oracle_gap,
        conditional_gpp=photo_error(values[:, 0], gpp),
        autonomous_gpp=photo_error(autonomous, gpp),
        conditional_negative=negative_days(values[:, 0], clock),
    )


def autonomous(site, column, params, days, p, norm):
    """No teacher operands. Discard unneeded trace leaves after a continuous six-year recurrence."""
    from . import signed_rooted

    end, (daily, pred, _) = signed_rooted.integrate(site, column, params, days, p, norm, trace=True, remat=True)
    return end, daily, pred.end


def conditioned(site, params, air, dawn, fields, gpp, draw):
    values = signed_fit.conditional(site, params, air, dawn, fields)
    return values, process_fit.terms(values, gpp, draw)


class Compiler:
    """Reuse each checkified executable for matching array shapes and weak types."""

    def __init__(self, record):
        self.record = record
        self.cache = {}

    def run(self, name, fn, *values):
        import jax

        args = jax.block_until_ready(jax.device_put(values))
        leaves, tree = jax.tree.flatten(args)
        key = name, tree, tuple((x.shape, x.dtype, x.weak_type) for x in leaves)
        if key not in self.cache:
            exe, build = compile_checked(fn, *args)
            self.cache[key] = exe
            self.record.setdefault(name, []).append(build)
        return execute(self.cache[key], *args)


def preflight(folder, train, physics):
    """Draw labels are physical controls; do not tie the evaluated weight to their starting network."""
    raw = (folder / "run.json").read_bytes()
    old = json.loads(raw)
    contract = dict(
        network=old["network"], starting=old["starting"], physics=physics, roster=train, arms=list(FIT_ARMS), days=DAYS
    )
    receipt, draws = process_fit.receipt(folder, contract)
    verify(all(np.isfinite(x).all() for x in draws.values()), "finite checked leaf draw")
    return receipt, draws


def condition(compiler, dataset, site, arm, case, params, pred_end, forecast, draw, dest):
    """Read teacher dawns only here, after independent forecasting and its on-disk receipt."""
    import jax

    (static, initial, actual, days, target, dawn), labels = process_fit.labels(dataset, site, arm)
    np.testing.assert_array_equal(actual, params)
    np.testing.assert_array_equal(labels["clock"], case.days.end_clock)
    np.testing.assert_array_equal(labels["obs"], np.asarray(target.obs))
    gpp = labels["obs"][:, 0]
    phys = process_fit.inlets(target.end, initial.fast.humrel, initial.fast.qsurf)
    for name in ("humrel", "qsurf", "growth", "shumdiag", "stempdiag"):
        np.testing.assert_array_equal(np.asarray(getattr(phys, name)), labels[name])
    hybrid = process_fit.inlets(pred_end, initial.fast.humrel, initial.fast.qsurf)
    a, timing = compiler.run("conditional", conditioned, static, actual, days.air, dawn, hybrid, gpp, draw)
    b, physical_timing = compiler.run("conditional", conditioned, static, actual, days.air, dawn, phys, gpp, draw)
    values, terms = jax.device_get(a)
    physical_values, physical_terms = jax.device_get(b)
    result = conditional_metrics(values, physical_values, terms, physical_terms, gpp, draw, forecast, labels["clock"])
    result.update(
        timing=timing,
        physical_timing=physical_timing,
        daily=package.save_npz(
            dest,
            dict(
                clock=labels["clock"],
                values=values,
                physical=physical_values,
                terms=terms,
                physical_terms=physical_terms,
            ),
        ),
    )
    return result


def comparison_summary(rows):
    arms = [a for site in rows.values() for a in site.get("arms", {}).values()]
    statuses = {}
    for a in arms:
        key = a["comparison"]["status"]
        statuses[key] = statuses.get(key, 0) + 1
    overlap = [a["comparison"] for a in arms if a["comparison"]["status"] == "overlap"]
    failures = [x for x in overlap if not x["passed"]]
    recovered = [a["comparison"] for a in arms if a["comparison"]["status"] == "strict_failed_signed_ok"]
    negative = sum(x.get("negative_recovered", False) for x in recovered)
    return dict(
        attempted=len(arms),
        status=statuses,
        overlap=len(overlap),
        overlap_passed=len(overlap) - len(failures),
        overlap_failed=len(failures),
        overlap_max_abs=max((a["max_abs"] for a in overlap), default=None),
        original_success_supported=not failures and statuses.get("signed_failed_with_strict_ok", 0) == 0,
        negative_recovered=negative,
        other_or_unconfirmed_recovery=len(recovered) - negative,
        signed_negative_days=sum(len(a.get("negative", [])) for a in arms),
        signed_arms_with_negative=sum(bool(a.get("negative")) for a in arms),
    )


def condition_summary(rows):
    """Equal-weight arms within each site and sites within the physical training cohort."""
    result = {}
    for mode in ("base", "all_arms"):
        planned = sum(1 for s in rows.values() for arm in s.get("arms", {}) if mode == "all_arms" or arm == "base")
        entries = {
            site: [
                a["condition"]
                for arm, a in r.get("arms", {}).items()
                if (mode == "all_arms" or arm == "base") and a.get("condition", {}).get("status") == "ok"
            ]
            for site, r in rows.items()
        }
        entries = {s: a for s, a in entries.items() if a}

        def summarize(field, key):
            site_mean = {}
            for site, arms in entries.items():
                data = [a[field][key] for a in arms if a[field][key] is not None]
                if data:
                    site_mean[site] = float(np.mean(data))
            return projection_review.statistics(site_mean)

        rec = dict(
            planned_arms=planned,
            available_arms=sum(map(len, entries.values())),
            sites=list(entries),
            passed_arms=sum(a["passed"] for arms in entries.values() for a in arms),
            terms={k: summarize("terms", k) for k in process_fit.TERMS},
            conditional_negative_days=sum(len(a["conditional_negative"]) for arms in entries.values() for a in arms),
        )
        for field in ("conditional_gpp", "autonomous_gpp"):
            rec[field] = {
                k: summarize(field, k)
                for k in ("signed_sum", "daily_bias", "daily_mae", "daily_abs", "daily_abs_fraction")
            }
        result[mode] = rec
    return result


def evaluate_group(args, record, proc, ident, p, norm, normal, dataset, draws, compiler, group):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    from . import rooted_model

    strict_summary, strict_folder = normal
    dest = args.output / group
    dest.mkdir()
    sites = {}
    out = record["groups"][group] = dict(
        roster=strict_summary["roster"],
        strict_report=strict_summary["report_sha256"],
        strict_summary=strict_summary["summary"],
        strict_base_summary=strict_summary["base_summary"],
        sites=sites,
    )
    for row in out["roster"]["rows"]:
        site = row["site"]
        strict = strict_summary["sites"][site]
        if row["status"] != "admitted":
            sites[site] = strict
            continue
        case = (
            dataset.case(site) if group == "train" else shared_data.load_case(args.panel, ident, record["physics"], row)
        )
        folder = dest / site
        folder.mkdir()
        physical, predictions, arms = {}, {}, {}
        entry = sites[site] = dict(arms=arms)
        for arm, expected in row["arms"].items():
            params = case.params * np.asarray(ARMS[arm])
            prev = strict["arms"][arm]
            result = arms[arm] = dict(strict_status=prev["status"], parameters=params.tolist())
            try:
                run, timing = compiler.run("autonomous", autonomous, case.site, case.state, params, case.days, p, norm)
            except (JaxRuntimeError, FloatingPointError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
                result.update(status="failed", reason=reason, comparison=compare_failures(prev, reason=reason))
                continue

            end, daily, pred_end = run
            initial = jax.device_get(rooted_model.begin(p, case.state))
            end, daily = jax.device_get((end, daily))
            fields = package.flatten(daily)
            final = package.flatten(dict(column=end))
            audit = daily_run.audit(fields, initial, end)
            obs, clock = fields["obs"], fields["clock"]
            np.testing.assert_array_equal(clock, case.days.end_clock)
            result.update(
                status="ok",
                timing=timing,
                **audit,
                negative=negative_days(obs[:, 0], clock),
                daily=package.save_npz(folder / f"{arm}.npz", fields),
                final=package.save_npz(folder / f"{arm}-end.npz", final),
            )
            if prev["status"] == "ok":
                old = package.read_npz(strict_folder / site / f"{arm}.npz", prev["daily"])
                old_end = package.read_npz(strict_folder / site / f"{arm}-end.npz", prev["final"])
                result["comparison"] = compare_success(old, old_end, fields, final)
            else:
                result["comparison"] = compare_failures(prev, obs[:, 0], clock)

            # All observations and teacher inputs are consumed after the autonomous run.
            ref = spatial_evidence.read_arrays(args.panel / "labels" / site / f"{arm}.npz", expected, clock)
            physical[arm], predictions[arm] = ref, obs
            diagnostics = daily_assess.scores(ref, obs, (1095,))
            result["diagnostics"] = diagnostics
            if arm == "base":
                entry["base"] = projection_review.base_metrics(ref, obs, diagnostics["periods"]["all"])
            if group == "train":
                try:
                    result["condition"] = condition(
                        compiler,
                        dataset,
                        site,
                        arm,
                        case,
                        params,
                        pred_end,
                        obs[:, 0],
                        draws[site + "/" + arm],
                        folder / f"{arm}-conditional.npz",
                    )
                except (JaxRuntimeError, FloatingPointError) as exc:
                    result["condition"] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
        complete = len(predictions) == len(row["arms"])
        entry["status"] = "ok" if complete else "model_failed"
        if complete:
            entry["score"] = shared_score.score(physical, predictions)
        record["peak_mib"] = proc.memory_info().peak_wset / 2**20
        write(args.output / "run.json", record)
        print(group, site, entry["status"], sum(len(a.get("negative", [])) for a in arms.values()), flush=True)
    out.update(
        summary=shared_score.summary(sites),
        base_summary=projection_review.summarize_base(sites),
        comparison=comparison_summary(sites),
    )
    if group == "train":
        out["condition_summary"] = condition_summary(sites)
    return out


def run(args):
    start_wall, start_cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and os.getenv("PJRT_NPROC") == "1", "single CPU/PJRT process")
    record = dict(**identity(args), format=1, runtime=ident, obs=OBS, source=scripts(SOURCES), groups={}, builds={})
    train = shared_data.roster(args.panel, "train")
    ck = shared_assess.provenance(args.fit, None, train)
    fit_meta = json.loads((args.fit / "run.json").read_bytes())
    verify(
        fit_meta["physics"] == record["physics"] and fit_meta["source"] == scripts(tuple(fit_meta["source"])),
        "fit physics and training source",
    )
    candidate = shared_assess.fingerprint(
        rooted_assess.Rooted.name, ck, record["physics"], scripts(rooted_assess.Rooted.sources)
    )
    reports = {
        group: (projection_review.evaluate(args.panel, folder, group, candidate), folder)
        for group, folder in (("train", args.training), ("validation", args.validation))
    }
    receipt, draws = preflight(args.preflight, train, record["physics"])
    dataset = shared_data.Training(args.panel, ident, record["physics"], 6, None, case_cache=1)
    verify(dataset.roster == train and len(draws) == 145, "physical condition cohort")
    from . import rooted_boundary

    p, norm, loaded = rooted_boundary.load_fit(args.fit)
    verify(loaded == ck, "final loaded checkpoint")
    record.update(
        fit_path=str(args.fit.resolve()),
        strict_candidate=candidate,
        signed_candidate=shared_assess.fingerprint("signed_rooted", ck, record["physics"], record["source"]),
        preflight=receipt,
        tolerance=ATOL,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    compiler = Compiler(record["builds"])
    for group in ("train", "validation"):
        evaluate_group(args, record, proc, ident, p, norm, reports[group], dataset, draws, compiler, group)
    verify(
        record["source"] == scripts(SOURCES) and shared_assess.provenance(args.fit, None, train) == ck,
        "source or final fit changed",
    )
    verify(
        shared_data.roster(args.panel, "train") == train
        and shared_data.roster(args.panel, "validation") == reports["validation"][0]["roster"],
        "physical cohort changed",
    )
    for summary, folder in reports.values():
        verify(spatial_evidence.digest(folder / "run.json") == summary["report_sha256"], "strict report changed")
    verify(
        spatial_evidence.digest(args.preflight / "run.json") == receipt["preflight"]
        and spatial_evidence.digest(args.preflight / "draw.npz") == receipt["draw"],
        "draw preflight changed",
    )
    record.update(
        cpu_s=process_time() - start_cpu,
        wall_s=perf_counter() - start_wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    return record


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "fit", "training", "validation", "preflight", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
