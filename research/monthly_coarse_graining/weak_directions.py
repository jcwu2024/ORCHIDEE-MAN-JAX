"""Round-one weak-direction diagnostic on the original seven training sites."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import checked_fit, daily_run, rooted_assess, signed_audit, training_secants
from . import compact_package as package
from . import independent_response as independent
from . import shared_assess as assess
from . import shared_data as shared
from .compact_run import OBS, PARAMS
from .daily_fit import FIT_ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

CANDIDATES = ("checked_control", "pair_zero", "pair_delta")
BACKENDS = ("strict", "signed")
PLAN = Path(__file__).with_name("WEAK_DIRECTIONS_PLAN.md")
SOURCES = tuple(dict.fromkeys(signed_audit.SOURCES + training_secants.SOURCES + ("checked_fit", "weak_directions")))
STEP = dict(checked_control=730, pair_zero=1160, pair_delta=1160)


def complete_report(folder):
    raw = (folder / "run.json").read_bytes()
    digest = sha(raw)
    receipt = json.loads((folder / "complete.json").read_bytes())
    verify(receipt["run"] == digest, "unfinished report")
    return json.loads(raw), digest


def schedule(meta, roster, *, paired=False):
    """Confirm the actual history contains only the ordinary, declared training arm schedule."""
    names = FIT_ARMS[1:] if paired else FIT_ARMS
    sites = [r["site"] for r in roster["rows"] if r["status"] == "admitted"]
    expected = Counter((site, arm) for site in sites for arm in names)
    history = meta["history"]
    tasks = []
    counts = {}
    verify(len(sites) == 29 and len(history) == meta["completed"], "complete 29-site training history")
    for i, row in enumerate(history, 1):
        epoch = row["epoch"]
        keys = [entry["key"] for entry in row["examples"]]
        verify(row["step"] == i and 1 <= epoch <= meta["epochs"], "training history steps")
        verify(len(keys) == 1 if paired else 1 <= len(keys) <= meta["batch"], "training minibatch")
        counts.setdefault(epoch, Counter()).update(map(tuple, keys))
        tasks.append((epoch, keys))
    verify(len(counts) == meta["epochs"] and all(c == expected for c in counts.values()), "ordinary-only arm schedule")
    digest = sha(json.dumps(tasks).encode())
    verify(meta["contract"]["schedule"] == digest, "training schedule digest")
    return dict(digest=digest, epochs=meta["epochs"], examples=sum(sum(c.values()) for c in counts.values()))


def fit_backend(args, train, roster, physics):
    meta, _ = complete_report(args.fit)
    pre, pre_digest = complete_report(args.pretrained)
    verify(meta["roster"] == pre["roster"] == roster and pre["physics"] == physics, "full training roster")
    verify(meta["arms"] == pre["arms"] == list(FIT_ARMS), "ordinary five-arm training")
    verify(meta["source"] == scripts(tuple(meta["source"])), "training sources changed")
    pre_ck = checked_fit.start(args.pretrained, roster, meta["network"])
    verify(pre_ck["report"] == pre_digest and meta["starting"] == pre_ck, "original roots_pre checkpoint")
    verify(meta["completed"] == STEP[args.candidate] and meta["epochs"] == 10, "frozen training budget")
    if args.candidate == "checked_control":
        verify(meta["kind"] == "rooted_checked_joint" and meta["experiment"]["mode"] == args.candidate, "baseline")
        verify(meta["source"] == scripts(checked_fit.SOURCES), "checked baseline source")
    else:
        weight = 0.1 if args.candidate == "pair_delta" else 0.0
        verify(
            meta["kind"] == "rooted_response_pair"
            and meta["experiment"]["mode"] == args.candidate
            and meta["experiment"]["weight"] == weight,
            "paired experiment identity",
        )
        verify("response_pair" in meta["source"], "paired training implementation")
    verify(meta["physics"] == physics and pre["physics"] == physics, "physics changed")
    proof = dict(
        pretraining=schedule(pre, roster),
        joint=schedule(meta, roster, paired=args.candidate != "checked_control"),
        arms=list(FIT_ARMS),
        starting=pre_ck,
    )
    rooted, candidate, fit = training_secants.verified_predictor(
        args.fit, STEP[args.candidate], train, physics, rooted_assess.Rooted
    )
    return rooted, candidate, fit, proof


def historical_reports(args, candidate, roster):
    """Only the training portion of the two V2 audit receipts is used."""
    verify(
        (args.baseline_strict is None and args.baseline_signed is None) == (args.candidate != "checked_control"),
        "baseline requires original strict and signed training audit receipts",
    )
    if args.candidate != "checked_control":
        return {}
    verify(args.baseline_strict is not None and args.baseline_signed is not None, "both original baseline receipts")
    strict, strict_sha = complete_report(args.baseline_strict)
    signed, signed_sha = complete_report(args.baseline_signed)
    signed_group = signed["groups"]["train"]
    verify(
        strict["roster"] == signed_group["roster"] == roster
        and strict["candidate"] == signed["strict_candidate"] == candidate
        and signed_group["strict_report"] == strict_sha,
        "baseline training audit identity",
    )
    signed_key = assess.fingerprint(
        "signed_rooted", candidate["fit"], candidate["physics"], scripts(signed_audit.SOURCES)
    )
    verify(
        signed["signed_candidate"] == signed_key and signed["tolerance"] == signed_audit.ATOL, "signed audit identity"
    )
    return dict(
        strict=(args.baseline_strict, strict_sha, strict["sites"]),
        signed=(args.baseline_signed / "train", signed_sha, signed_group["sites"]),
    )


class Signed:
    """Use the same autonomous signed implementation and checks as the V2 audit."""

    def __init__(self, rooted, builds):
        self.p, self.norm = rooted.p, rooted.norm
        self.compiler = signed_audit.Compiler(builds)

    def __call__(self, case, params):
        import jax

        from . import rooted_model

        (end, daily, _), timing = self.compiler.run(
            "autonomous", signed_audit.autonomous, case.site, case.state, params, case.days, self.p, self.norm
        )
        initial = jax.device_get(rooted_model.begin(self.p, case.state))
        end, daily = jax.device_get((end, daily))
        fields = package.flatten(daily)
        return end, fields, dict(**daily_run.audit(fields, initial, end), timing=timing)


def attempt(predictor, case, params):
    from jax.experimental.checkify import JaxRuntimeError

    try:
        end, fields, audit = predictor(case, params)
        obs = np.asarray(fields["obs"])
        verify(obs.shape == (2190, 6) and np.isfinite(obs).all(), "six-year forecast")
        np.testing.assert_array_equal(fields["clock"], case.days.end_clock)
        final = package.flatten(dict(column=end))
        return (
            fields,
            final,
            dict(status="ok", **audit, negative=signed_audit.negative_days(obs[:, 0], fields["clock"])),
        )
    except (JaxRuntimeError, FloatingPointError, AssertionError, ValueError) as exc:
        return None, None, dict(status="failed", reason=f"{type(exc).__name__}: {exc}")


def persist(folder, arm, fields, final, report):
    if report["status"] == "ok":
        report.update(
            daily=package.save_npz(folder / f"{arm}.npz", fields),
            final=package.save_npz(folder / f"{arm}-end.npz", final),
        )


def overlap(strict, signed):
    left, lend, lreport = strict
    right, rend, rreport = signed
    if left is not None and right is not None:
        return signed_audit.compare_success(left, lend, right, rend)
    if right is None:
        return signed_audit.compare_failures(lreport, reason=rreport["reason"])
    return signed_audit.compare_failures(lreport, right["obs"][:, 0], right["clock"])


def repeat_check(folder, site, arm, old, current):
    """Validate repeatability on ordinary training arms without reopening another partition."""
    fields, final, report = current
    if old["status"] != report["status"]:
        return dict(passed=False, previous_status=old["status"], current_status=report["status"])
    if report["status"] != "ok":
        return dict(
            passed=old["reason"] == report["reason"], previous_reason=old["reason"], current_reason=report["reason"]
        )
    previous = package.read_npz(folder / site / f"{arm}.npz", old["daily"])
    previous_end = package.read_npz(folder / site / f"{arm}-end.npz", old["final"])
    daily_error = signed_audit.compare_fields(previous, fields)
    final_error = signed_audit.compare_fields(previous_end, final)
    maximum = max(*daily_error.values(), *final_error.values())
    zeros = np.array_equal(previous["obs"][:, 0] == 0, fields["obs"][:, 0] == 0)
    negatives = np.array_equal(previous["obs"][:, 0] < 0, fields["obs"][:, 0] < 0)
    return dict(
        passed=maximum <= signed_audit.ATOL and zeros and negatives,
        max_abs=maximum,
        zero_days_match=zeros,
        negative_days_match=negatives,
        daily=daily_error,
        final=final_error,
    )


def evaluate_forecasts(case, predictors, dest, site, historical):
    """Each independent trajectory starts at the same case; no target reader here."""
    predictions = {backend: {} for backend in BACKENDS}
    attempts, configs = {}, {}
    for backend in BACKENDS:
        (dest / backend).mkdir(parents=True)
    for arm in independent.ARM_NAMES:
        changed, params, config = training_secants.intervention(case, arm)
        configs[arm] = config
        runs = {}
        entry = attempts[arm] = {}
        for backend, predictor in predictors.items():
            result = runs[backend] = attempt(predictor, changed, params)
            fields, final, report = result
            entry[backend] = report
            persist(dest / backend, arm, fields, final, report)
            if fields is not None:
                predictions[backend][arm] = fields["obs"]
            if arm in FIT_ARMS and backend in historical:
                folder, _, rows = historical[backend]
                report["historical"] = repeat_check(folder, site, arm, rows[site]["arms"][arm], result)
        entry["comparison"] = overlap(runs["strict"], runs["signed"])
    return predictions, attempts, configs


def central_metrics(actual, forecast):
    """Weighted central secants are available when both endpoints succeed, even if base fails."""
    ref = independent.project(actual)
    pred = independent.project(forecast, complete=False)
    result = {}
    for window in independent.WINDOWS:
        a, b = ref[window], pred[window]
        sigma = independent.normalize(a["base"])
        result[window] = {}
        for axis, (minus, plus, h) in independent.PAIRS.items():
            if not {minus, plus} <= b.keys():
                continue
            physical = (a[plus] - a[minus]) / (2 * h * sigma)
            modeled = (b[plus] - b[minus]) / (2 * h * sigma)
            error = float(np.linalg.norm(modeled - physical))
            result[window][axis] = dict(
                weighted_l2_error=error,
                weighted_half_contrast_l2_error=h * error,
                physical_norm=float(np.linalg.norm(physical)),
                forecast_norm=float(np.linalg.norm(modeled)),
                **independent.contrast(physical, modeled),
            )
    return result


def score_site(actual, forecast, dest):
    windows, arrays = independent.windows(actual, forecast)
    arrays.update({"forecast.daily." + arm: v for arm, v in forecast.items()})
    arrays.update({"physical.daily." + arm: v for arm, v in actual.items()})
    return dict(
        status="admitted" if len(forecast) == len(independent.ARM_NAMES) else "model_failed",
        windows=windows,
        channels=training_secants.channel_responses(actual, forecast),
        central=central_metrics(actual, forecast),
        archive=package.save_npz(dest, arrays),
    )


def execution_summary(sites):
    eligible = [r for r in sites.values() if "arms" in r]
    output = {}
    for backend in BACKENDS:
        arms = [a[backend] for r in eligible for a in r["arms"].values()]
        historical = [a["historical"] for a in arms if "historical" in a]
        output[backend] = dict(
            planned_sites=len(sites),
            physically_eligible_sites=len(eligible),
            complete_sites=[s for s, r in sites.items() if r.get(backend, {}).get("status") == "admitted"],
            attempted_arms=len(arms),
            arms_ok=sum(a["status"] == "ok" for a in arms),
            arms_failed=sum(a["status"] == "failed" for a in arms),
            arms_with_negative=sum(bool(a.get("negative")) for a in arms),
            negative_days=sum(len(a.get("negative", [])) for a in arms),
            historical_ordinary_arms=len(historical),
            historical_matched=sum(a["passed"] for a in historical),
            legacy_summary=training_secants.summarize(
                {
                    s: dict(
                        **r[backend],
                        fit_attempts={
                            arm: {"status": "admitted" if a[backend]["status"] == "ok" else "failed"}
                            for arm, a in r["arms"].items()
                        },
                    )
                    if backend in r
                    else {"status": r["status"]}
                    for s, r in sites.items()
                }
            ),
        )
    comparisons = [a["comparison"] for r in eligible for a in r["arms"].values()]
    output["comparison"] = dict(
        statuses=dict(Counter(a["status"] for a in comparisons)),
        overlap_passed=sum(a.get("passed", False) for a in comparisons),
        overlap_failed=sum(a["status"] == "overlap" and not a["passed"] for a in comparisons),
        maximum_overlap_error=max((a["max_abs"] for a in comparisons if a["status"] == "overlap"), default=None),
        negative_recovered=sum(a.get("negative_recovered", False) for a in comparisons),
    )
    return output


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and os.environ.get("PJRT_NPROC") == "1", "single CPU")
    verify(
        all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    train, inventory, inputs = independent.frozen_inputs(args.compact, args.directions)
    entries = training_secants.training_entries(train, inventory)
    roster = shared.roster(args.compact / "panel", "train")
    source = scripts(SOURCES)
    record = dict(
        **identity(args),
        format=1,
        runtime=ident,
        source=source,
        plan=sha(PLAN.read_bytes()),
        name=args.candidate,
        inputs=inputs,
        roster=train,
        parameters=PARAMS,
        channels=OBS,
        arms=list(independent.ARM_NAMES),
        sites={},
        builds={},
    )
    rooted, candidate, fit, training = fit_backend(args, train, roster, record["physics"])
    history = historical_reports(args, candidate, roster)
    record.update(
        candidate=candidate,
        signed_candidate=assess.fingerprint(
            "signed_rooted", candidate["fit"], record["physics"], scripts(signed_audit.SOURCES)
        ),
        fit=fit,
        training=training,
        historical={key: value[1] for key, value in history.items()},
    )
    predictors = dict(strict=rooted, signed=Signed(rooted, record["builds"]))
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    for entry, row in entries:
        site = row["site"]
        if entry["status"] != "admitted":
            record["sites"][site] = dict(status=entry["status"], reason=entry["reason"], prior=row)
            continue
        case = independent.native_case(args.compact, ident, record["physics"], site, row)
        folder = args.output / site
        predicted, attempts, configs = evaluate_forecasts(case, predictors, folder, site, history)
        actual, checked, proof = independent.read_labels(args.compact, args.directions, entry, case, row)
        verify(configs == checked, "forecast and label intervention identity")
        result = dict(
            status="physically_admitted",
            role=entry["role"],
            case=case.origin["case"],
            initial=case.origin["initial"],
            forcing=case.origin["forcing"],
            reference=proof,
            configuration=checked,
            arms=attempts,
        )
        for backend in BACKENDS:
            result[backend] = score_site(actual, predicted[backend], folder / f"{backend}-response.npz")
        record["sites"][site] = result
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(record["peak_mib"] < 2048, "2 GiB")
        write(args.output / "run.json", record)
        print(site, *(f"{backend}={len(predicted[backend])}/13" for backend in BACKENDS), flush=True)
    verify(source == scripts(SOURCES) and record["plan"] == sha(PLAN.read_bytes()), "weak-diagnostic source changed")
    verify(candidate["protocol"] == assess.protocol(), "strict protocol changed")
    verify(assess.provenance(args.fit, STEP[args.candidate], roster) == candidate["fit"], "weights report changed")
    verify(independent.frozen_inputs(args.compact, args.directions)[2] == inputs, "direction inventory changed")
    verify(shared.roster(args.compact / "panel", "train") == roster, "training roster changed")
    verify(
        {key: value[1] for key, value in historical_reports(args, candidate, roster).items()} == record["historical"],
        "historical audit changed",
    )
    record["summary"] = execution_summary(record["sites"])
    record.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))
    return record


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "compact", "directions", "pretrained", "fit", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("baseline-strict", "baseline-signed"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--candidate", choices=CANDIDATES, required=True)
    cli.add_argument("--cpu", type=int, default=10)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
