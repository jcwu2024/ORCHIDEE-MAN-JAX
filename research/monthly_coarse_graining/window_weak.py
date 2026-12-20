"""Six-year weak-direction diagnostics for the matched 6/24-year training-window trial."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

from . import compact_package as package
from . import independent_response as independent
from . import rooted_assess, shared_assess, shared_data, signed_audit, training_secants
from . import weak_directions as weak
from . import weak_directions_compare as comparison
from .compact_run import OBS, PARAMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("WINDOW_PROTOCOL.md")
SOURCES = tuple(dict.fromkeys(weak.SOURCES + ("window_fit", "window_weak")))
NAMES = ("checked_control", "short", "extended")
STEP = 730


def inputs(args):
    """Use the unchanged training prefix and directions from the original compact panel."""
    base = args.root / "outputs/research/monthly_coarse_graining"
    compact = args.compact or base / "compact_20261219"
    directions = args.directions or base / "shared_20261219/directions"
    train, inventory, proof = independent.frozen_inputs(compact, directions)
    entries = training_secants.training_entries(train, inventory)
    return compact, directions, train, entries, proof


def predictor(root, fit, roster, physics):
    """Authenticate the mixed-length fit, then enter the original six-year forecast backend."""
    from . import window_fit

    meta = window_fit.verify_fit(root, fit)
    verify(meta["mode"] in NAMES[1:] and meta["completed"] == STEP, "window joint training")
    verify(meta["roster"] == roster and meta["physics"] == physics, "training roster or physical tree changed")
    verify(meta["arms"] == list(weak.FIT_ARMS), "ordinary training arms")
    ck = shared_assess.provenance(fit, STEP, roster)
    key = shared_assess.fingerprint(rooted_assess.Rooted.name, ck, physics, scripts(rooted_assess.Rooted.sources))
    shared_assess.guard("train", key, None)
    rooted = rooted_assess.Rooted(fit, ck)
    return rooted, key, meta


def training_proof(meta, roster):
    years = meta["contract"]["years"]
    eligible = {row["site"] for row in roster["rows"] if row["status"] == "admitted"}
    verify(eligible == years.keys() and len(years) == 29, "training duration roster")
    long_count = 8 if meta["mode"] == "extended" else 0
    verify(
        set(years.values()) <= {6, 24} and sum(value == 24 for value in years.values()) == long_count,
        "matched station durations",
    )
    total = meta["contract"]["total_years"]
    verify(total == sum(years.values()) * len(weak.FIT_ARMS) * meta["epochs"], "training duration denominator")
    return dict(
        starting=meta["starting"],
        arms=meta["arms"],
        joint=weak.schedule(meta, roster),
        network=meta["network"],
        maximum_days=meta["days"],
        site_years=years,
        total_years=total,
        historical_training_report=meta["contract"]["original"],
        catalog=meta["contract"]["catalog"],
    )


def record_site(args, record, compact, directions, entry, row, predictors, ident):
    """Use the archived 13 interventions, with independent prediction before labels."""
    site = row["site"]
    if entry["status"] != "admitted":
        return dict(status=entry["status"], reason=entry["reason"], prior=row)
    case = independent.native_case(compact, ident, record["physics"], site, row)
    folder = args.output / site
    predicted, attempts, configs = weak.evaluate_forecasts(case, predictors, folder, site, {})
    actual, checked, proof = independent.read_labels(compact, directions, entry, case, row)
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
    for backend in weak.BACKENDS:
        result[backend] = weak.score_site(actual, predicted[backend], folder / f"{backend}-response.npz")
    print(site, *(f"{backend}={len(predicted[backend])}/13" for backend in weak.BACKENDS), flush=True)
    return result


def setup(args):
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and os.environ.get("PJRT_NPROC") == "1", "single CPU")
    verify(
        all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    return proc, ident


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = setup(args)
    compact, directions, train, entries, input_proof = inputs(args)
    roster = shared_data.roster(compact / "panel", "train")
    record = dict(
        **identity(args),
        format=1,
        runtime=ident,
        source=scripts(SOURCES),
        plan=sha(PLAN.read_bytes()),
        weak_plan=sha(weak.PLAN.read_bytes()),
        inputs=input_proof,
        roster=train,
        parameters=PARAMS,
        channels=OBS,
        arms=list(independent.ARM_NAMES),
        sites={},
        builds={},
    )
    verify(Path(record["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(), "research checkout")
    rooted, key, meta = predictor(args.root, args.fit, roster, record["physics"])
    record.update(
        name=meta["mode"],
        candidate=key,
        signed_candidate=shared_assess.fingerprint(
            "signed_rooted", key["fit"], record["physics"], scripts(signed_audit.SOURCES)
        ),
        fit_path=str(args.fit.resolve()),
        training=training_proof(meta, roster),
    )
    predictors = dict(strict=rooted, signed=weak.Signed(rooted, record["builds"]))
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    for entry, row in entries:
        record["sites"][row["site"]] = record_site(args, record, compact, directions, entry, row, predictors, ident)
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(record["peak_mib"] < 2048, "2 GiB")
        write(args.output / "run.json", record)
    from . import window_fit

    final = window_fit.verify_fit(args.root, args.fit)
    verify(final == meta and shared_assess.provenance(args.fit, STEP, roster) == key["fit"], "training changed")
    _, _, current_roster, _, current_proof = inputs(args)
    verify(
        shared_data.roster(compact / "panel", "train") == roster
        and current_roster == train
        and current_proof == input_proof,
        "training or direction inputs changed",
    )
    verify(
        scripts(SOURCES) == record["source"]
        and sha(PLAN.read_bytes()) == record["plan"]
        and sha(weak.PLAN.read_bytes()) == record["weak_plan"]
        and shared_assess.protocol() == key["protocol"],
        "weak evaluator changed",
    )
    record["summary"] = weak.execution_summary(record["sites"])
    record.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))
    return record


def check_scope(model, train, entries, input_proof):
    verify(model["roster"] == train and model["inputs"] == input_proof, "frozen weak roster or directions")
    expected = {row["site"]: (entry, row) for entry, row in entries}
    verify(set(model["sites"]) == expected.keys(), "weak site roster")
    for site, (entry, row) in expected.items():
        result = model["sites"][site]
        if entry["status"] == "admitted":
            verify(
                result["role"] == "train"
                and result["status"] == "physically_admitted"
                and set(result["arms"]) == set(independent.ARM_NAMES),
                "training direction scope",
            )
        else:
            verify(
                result == dict(status=entry["status"], reason=entry["reason"], prior=row), "inherited physical failure"
            )


def common_identity(previous, current):
    for key in ("physics", "inputs", "roster", "parameters", "channels", "arms"):
        verify(previous[key] == current[key], "common identity: " + key)
    for backend in ("candidate", "signed_candidate"):
        a, b = previous[backend], current[backend]
        verify(
            {k: v for k, v in a.items() if k != "fit"} == {k: v for k, v in b.items() if k != "fit"},
            "prediction backend identity",
        )
        verify(
            a["fit"]["network"] == b["fit"]["network"] and a["fit"]["step"] == b["fit"]["step"],
            "checkpoint network or step",
        )
    for key in ("starting", "arms", "joint"):
        verify(previous["training"][key] == current["training"][key], "common training identity: " + key)
    for site, row in current["sites"].items():
        old = previous["sites"][site]
        verify(row["status"] == old["status"], "physical site status changed")
        if row["status"] == "physically_admitted":
            for key in ("role", "case", "initial", "forcing", "reference", "configuration"):
                verify(row[key] == old[key], "site identity: " + key)
        else:
            verify(row == old, "original failed site changed")


def load_reports(args, folders):
    _, _, train, entries, input_proof = inputs(args)
    records, digests = {}, {}
    for name in NAMES:
        record, digest = weak.complete_report(folders[name])
        verify(record["format"] == 1 and record["name"] == name, "weak candidate identity")
        verify(record["candidate"]["fit"]["step"] == STEP, "weak checkpoint step")
        if name == "checked_control":
            verify(
                record["source"] == scripts(weak.SOURCES) and record["plan"] == sha(weak.PLAN.read_bytes()),
                "historical weak evaluator",
            )
        else:
            verify(
                record["source"] == scripts(SOURCES)
                and record["plan"] == sha(PLAN.read_bytes())
                and record["weak_plan"] == sha(weak.PLAN.read_bytes()),
                "window weak evaluator",
            )
            from . import window_fit

            folder = Path(record["fit_path"])
            meta = window_fit.verify_fit(args.root, folder)
            verify(
                meta["mode"] == name
                and record["training"] == training_proof(meta, meta["roster"])
                and record["candidate"]["fit"] == shared_assess.provenance(folder, STEP, meta["roster"]),
                "window training report changed",
            )
        check_scope(record, train, entries, input_proof)
        verify(weak.execution_summary(record["sites"]) == record["summary"], "weak completeness summary readback")
        records[name], digests[name] = record, digest
    verify(
        records["short"]["training"]["maximum_days"] == 2190
        and records["extended"]["training"]["maximum_days"] == 8760,
        "six-year and mixed 24-year training lengths",
    )
    baseline = records["checked_control"]
    verify(
        all(
            records[name]["training"]["historical_training_report"] == baseline["candidate"]["fit"]["report"]
            for name in NAMES[1:]
        ),
        "window training historical control identity",
    )
    physical_base = comparison.readback(folders["checked_control"], baseline)
    for name in NAMES[1:]:
        model = records[name]
        common_identity(baseline, model)
        verify(comparison.readback(folders[name], model) == physical_base, "physical observations changed")
    return records, digests


def repeatability(previous, previous_path, current, current_path):
    """Check every old/new trajectory against signed_audit's original tolerance."""
    result = {}
    for backend in weak.BACKENDS:
        rows = {}
        for site, entry in current["sites"].items():
            if entry["status"] != "physically_admitted":
                continue
            rows[site] = {}
            for arm, attempts in entry["arms"].items():
                old = previous["sites"][site]["arms"][arm][backend]
                attempt = attempts[backend]
                folder = current_path / site / backend
                fields = final = None
                if attempt["status"] == "ok":
                    fields = package.read_npz(folder / f"{arm}.npz", attempt["daily"])
                    final = package.read_npz(folder / f"{arm}-end.npz", attempt["final"])
                rows[site][arm] = weak.repeat_check(previous_path / site, backend, arm, old, (fields, final, attempt))
        values = [r for site in rows.values() for r in site.values()]
        result[backend] = dict(
            attempted=len(values),
            matched=sum(r["passed"] for r in values),
            maximum_abs=max((r["max_abs"] for r in values if "max_abs" in r), default=None),
            tolerance=signed_audit.ATOL,
            sites=rows,
            passed=len(values) == 91 and all(r["passed"] for r in values),
        )
    return result


def changes(reference, candidate):
    """Reuse strict worsening and report labels suitable for each causal contrast."""
    result = comparison.worsened(reference, candidate)
    for key in ("deterioration", "informative_sign_losses"):
        for row in result[key]:
            row["before"] = row.pop("pair_zero")
            row["after"] = row.pop("pair_delta")
    result["informative_wrong"] = {
        name: [
            dict(site=site, channel=channel, physical=row["physical"], forecast=row["forecast"])
            for site, direction in rows.items()
            for channel, row in direction["channels"].items()
            if row["informative"] and not row["same_direction"]
        ]
        for name, rows in (("reference", reference), ("candidate", candidate))
    }
    delta = {
        site: candidate[site]["center"]["weighted_l2_error"] - direction["center"]["weighted_l2_error"]
        for site, direction in reference.items()
    }
    result["center_difference"] = dict(
        sites=delta,
        summary=comparison.statistics(delta),
        strictly_improved=sum(value < 0 for value in delta.values()),
        tied=sum(value == 0 for value in delta.values()),
        strictly_worsened=sum(value > 0 for value in delta.values()),
    )
    return result


def pair_summary(records, reference, candidate):
    """Summarize matched directions for one pair, retaining every partial or failed arm."""
    a, b = records[reference], records[candidate]
    result = {}
    for backend in weak.BACKENDS:
        windows = {}
        for window in independent.WINDOWS:
            directions = {}
            for axis in independent.PAIRS:
                before = comparison.direction_rows(a, backend, window, axis)
                after = comparison.direction_rows(b, backend, window, axis)
                common = sorted(before.keys() & after.keys())
                paired_before = {site: before[site] for site in common}
                paired_after = {site: after[site] for site in common}
                directions[axis] = dict(
                    all_available={
                        reference: comparison.summarize_direction(before),
                        candidate: comparison.summarize_direction(after),
                    },
                    pair_common={
                        reference: comparison.summarize_direction(paired_before),
                        candidate: comparison.summarize_direction(paired_after),
                    },
                    pair_changes=changes(paired_before, paired_after),
                )
            windows[window] = directions
        result[backend] = dict(
            windows=windows,
            arm_losses=comparison.arm_losses({"pair_zero": a, "pair_delta": b}, backend),
            completeness={name: records[name]["summary"][backend] for name in (reference, candidate)},
        )
    return dict(reference=reference, candidate=candidate, report=result)


def compare(args):
    t, c = perf_counter(), process_time()
    proc, ident = setup(args)
    folders = {name: getattr(args, name) for name in NAMES}
    records, digests = load_reports(args, folders)
    repeat = repeatability(records["checked_control"], folders["checked_control"], records["short"], folders["short"])
    report = dict(
        **identity(args),
        format=1,
        group="train",
        runtime=ident,
        source=scripts(SOURCES + ("weak_directions_compare",)),
        plan=sha(PLAN.read_bytes()),
        weak_plan=sha(weak.PLAN.read_bytes()),
        inputs=digests,
        short_repeatability=repeat,
        short_control_passed=all(r["passed"] for r in repeat.values()),
        short_vs_history=pair_summary(records, "checked_control", "short"),
        extended_vs_short=pair_summary(records, "short", "extended"),
        path_comparisons={name: model["summary"]["comparison"] for name, model in records.items()},
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", report)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))
    for backend, row in repeat.items():
        print(backend, "short historical match", row["matched"], "/", row["attempted"], row["maximum_abs"], flush=True)
    return report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("fit", "compact", "directions", "checked-control", "short", "extended"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--cpu", type=int, default=10)
    args = cli.parse_args()
    comparisons = (args.checked_control, args.short, args.extended)
    if (args.fit is not None and any(comparisons)) or (args.fit is None and not all(comparisons)):
        cli.error("supply --fit, or all of --checked-control --short --extended")
    return args


if __name__ == "__main__":
    args = parser()
    (run if args.fit else compare)(args)
