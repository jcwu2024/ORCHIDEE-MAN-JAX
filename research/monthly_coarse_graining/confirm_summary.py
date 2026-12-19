"""Independent audit of the two frozen confirmation estimators and their paired results."""

import argparse
import sys
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import psutil

from . import confirm_inverse, error_compare, error_metric
from . import confirm_protocol as protocol
from . import daily_inverse as inverse
from . import shared_inverse as shared
from . import shared_transfer as transfer
from .compact_audit import check_file, read_json, sha
from .compact_run import OBS, PARAMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

SOURCES = (
    "confirm_summary",
    "shared_transfer",
    "error_compare",
    "confirm_inverse",
    "confirm_protocol",
    "confirm_labels",
)
CHANGED = protocol.ARMS[1:]
CLOCK = 35040 + 48 * np.arange(1, shared.CHECK_DAYS + 1)
MEMORY_LIMIT = int(0.6 * 2**30)


def read_run(args, folder, method):
    digest = sha(folder / "run.json")
    record = read_json(folder / "run.json", digest)
    verify(
        record["complete"] is True and read_json(folder / "complete.json") == dict(run=digest, group="confirm"),
        "confirmation completion",
    )
    verify(
        record["physics"] == protocol.PHYSICS
        and tuple(record["channels"]) == inverse.CHANNELS
        and tuple(record["parameter_names"]) == PARAMS
        and record["runtime"]["backend"] == "cpu"
        and record["runtime"]["x64"] is True,
        "physical inverse identity",
    )
    c = record["contract"]
    expected = confirm_inverse.contract(
        SimpleNamespace(
            root=args.root,
            panel=args.panel,
            training_panel=args.training_panel,
            fit=args.fit,
            freeze=args.freeze,
            metric=args.metric,
            kind=method,
            cpu=record["cpu"],
        ),
        record["physics"],
    )
    verify(
        c == expected and c["method"] == method and c["selection"] == confirm_inverse.SELECTION,
        "confirmation inverse contract",
    )
    verify(list(record["sites"]) == [row["site"] for row in c["roster"]["rows"]], "complete site order")
    for row in c["roster"]["rows"]:
        entry = record["sites"][row["site"]]
        if row["status"] == "admitted":
            verify(list(entry["results"]) == c["tags"], "complete target order")
            verify(all(v["status"] in ("ok", "failed") for v in entry["results"].values()), "unknown inverse status")
            complete = all(v["status"] == "ok" for v in entry["results"].values())
            verify(entry["status"] in (("ok",) if complete else ("partial", "site_failed")), "site result status")
        else:
            verify(
                entry["status"] == "physical_" + row["status"]
                and entry["reason"] == row["reason"]
                and not entry.get("results"),
                "retained physical failure",
            )
    return record, digest


def common_contract(main, weighted, plan, selection):
    a, b = main["contract"], weighted["contract"]
    differing = {"method", "prior", "cpu"}
    verify(
        {k: v for k, v in a.items() if k not in differing} == {k: v for k, v in b.items() if k not in differing},
        "different confirmation operands",
    )
    verify(
        selection == confirm_inverse.SELECTION == a["selection"]
        and a["trials"] == plan["trials"]
        and a["protocol"] == plan["protocol"]
        and a["freeze"] == plan["freeze"] == protocol.FREEZE
        and a["metric"] == plan["moment"] == protocol.MOMENT
        and a["candidate"]["fit"]["weights"] == plan["weights"] == protocol.WEIGHTS
        and a["candidate"]["fit"]["step"] == 730,
        "frozen confirmation identity",
    )
    verify(
        a["method"] == "main"
        and a["prior"] is None
        and b["method"] == "metric"
        and b["prior"] == plan["prior"] == error_metric.PRIOR.tolist()
        and a["bounds"] == plan["bounds"]
        and a["budget"] == plan["budget"] == 40
        and a["days"] == plan["calibration_days"] == shared.CALIBRATION_DAYS
        and a["check_days"] == plan["days"] == shared.CHECK_DAYS
        and a["tags"] == shared.expected_tags(protocol.ARMS, plan["noise"]),
        "estimation plan",
    )
    verify([r["site"] for r in a["roster"]["rows"]] == plan["groups"]["confirm"], "frozen site order")
    verify(main["runtime"]["source_sha256"] == weighted["runtime"]["source_sha256"], "physical package identity")
    return a


def read_daily(path, digest, *, replay=None, clock=CLOCK):
    """Admit exactly the six-year daily record and, for replays, both parameter vectors."""
    with np.load(check_file(path, digest), allow_pickle=False) as z:
        fields = set(z.files)
        verify(len(fields) == len(z.files) and {"obs", "clock"} <= fields, "daily archive schema")
        a, stored = z["obs"], z["clock"]
        verify(
            a.shape == (len(clock), 6) and a.dtype.kind == "f" and stored.dtype.kind in "iu" and np.isfinite(a).all(),
            "daily values",
        )
        np.testing.assert_array_equal(stored, clock)
        if replay is not None:
            verify(
                fields == {"obs", "clock", "physical_parameters", "multipliers"}
                and set(replay) == {"physical_parameters", "multipliers"},
                "confirmation replay schema",
            )
            for name, expected in replay.items():
                value = z[name]
                verify(
                    value.shape == (4,) and value.dtype.kind == "f" and np.isfinite(value).all(), "replay parameters"
                )
                np.testing.assert_array_equal(value, expected)
    return a


def site_labels(panel, row, trial):
    """Recheck the label files, including completed prefixes of failed physical sites."""
    available = {}
    if not row["arms"]:
        return available, None, None
    folder = panel / "labels" / row["site"]
    meta = read_json(folder / "run.json", row["run"])
    receipt = read_json(panel / "receipts" / f"{row['site']}.json", row["case_receipt"])
    params = np.asarray(receipt["checks"]["parameters"], dtype=np.float64)
    verify(
        params.shape == (4,)
        and np.isfinite(params).all()
        and np.all(params > 0)
        and meta["origin"]["case"] == row["case"]
        and meta["multipliers"] == trial["multipliers"],
        "label case and parameters",
    )
    for arm, digest in row["arms"].items():
        item = meta["arms"][arm]
        verify(arm in protocol.ARMS and item["sha"] == digest, "physical label arm")
        np.testing.assert_array_equal(item["multipliers"], trial["multipliers"][arm])
        np.testing.assert_array_equal(item["parameters"], params * np.asarray(trial["multipliers"][arm]))
        available[arm] = read_daily(folder / f"{arm}.npz", digest)
    return available, meta["origin"], params


def label_reference(row, trial, params, arm):
    return dict(
        report=row["run"],
        daily=row["arms"][arm],
        name=arm,
        parameters=(params * np.asarray(trial["multipliers"][arm])).tolist(),
    )


def target_inputs(item, trial, arm, noise, truth):
    seed = trial["seeds"][arm]
    verify(item["arm"] == arm and item["noise"] == noise and item["seed"] == seed, "confirmation target identity")
    clean = transfer.project(truth[: shared.CALIBRATION_DAYS])
    sigma = inverse.normalize(clean)
    observed = clean + np.random.default_rng(seed).normal(size=clean.shape) * sigma * noise
    verify(np.shape(item["observations"]) == np.shape(item["sigma"]) == (78,), "synthetic observation shape")
    np.testing.assert_allclose(item["observations"], observed, atol=transfer.ATOL, rtol=transfer.RTOL)
    np.testing.assert_allclose(item["sigma"], sigma, atol=transfer.ATOL, rtol=transfer.RTOL)
    return clean, sigma, observed


def evaluate(entry, item, trial, arm, noise, params, base, truth, actual, method, lower):
    clean, sigma, observed = target_inputs(item, trial, arm, noise, truth)
    expected = np.asarray(trial["multipliers"][arm])
    q = np.asarray(item["diagnostics"]["q"])
    error = (q / expected - 1) * 100
    np.testing.assert_array_equal(item["expected"], expected)
    np.testing.assert_array_equal(item["physical_parameters"], q * params)
    np.testing.assert_array_equal(item["relative_error_percent"], error)
    baseline = transfer.physical(base, truth, clean, sigma)
    fitted = transfer.physical(actual, truth, clean, sigma)
    noisy, _ = transfer.objective(actual, observed, sigma)
    transfer.close(item["baseline_physical"], baseline, "clean baseline loss")
    transfer.close(item["fitted_physical"], fitted, "clean fitted physical loss")
    transfer.close(item["fitted_physical_noisy_cost"], noisy, "noisy physical loss")
    opt = error_compare.audit_solver(entry, item, params, method, lower)
    b, f = baseline["objective"], fitted["objective"]
    if arm == "base":
        np.testing.assert_array_equal(base, truth)
        np.testing.assert_array_equal(expected, np.ones(4))
        verify(b == 0.0, "no-change clean baseline must be zero")
    return dict(
        expected=expected.tolist(),
        q=q.tolist(),
        physical_parameters=item["physical_parameters"],
        relative_parameter_error=error.tolist(),
        baseline=baseline,
        fitted=fitted,
        fitted_noisy_cost=noisy,
        delta=f - b,
        relative_delta_percent=None if b == 0 else (f - b) / b * 100,
        loss_ratio=None if b == 0 else f / b,
        improvement=None if arm == "base" else transfer.direction(b, f),
        solver=opt,
        replay=transfer.duration(item["replay_cost"]),
        archive=item["archive"],
        reference=item["reference"],
    )


def read_site(folder, method, entry, row, trial, arrays, origin, params, lower):
    outcomes = []
    if row["status"] == "admitted":
        verify(
            list(arrays) == list(protocol.ARMS)
            and entry["case"] == origin["case"] == row["case"]
            and entry["initial"] == origin["initial"]
            and entry["weather"] == origin["weather"],
            "inverse site origin",
        )
        np.testing.assert_array_equal(entry["baseline"], params)
        verify(entry["base_reference"] == label_reference(row, trial, params, "base"), "original physical receipt")
    for arm in protocol.ARMS:
        for noise in (0, 1):
            tag = f"{arm}-noise{noise}"
            result = dict(site=row["site"], tag=tag, arm=arm, noise=noise)
            if row["status"] != "admitted":
                result.update(status="physical_unavailable", reason=row["reason"], physical_status=row["status"])
            else:
                item = entry["results"][tag]
                if item["status"] == "failed":
                    result.update(status="failed", reason=item["reason"])
                    # An unsuccessful physical replay may still have a complete optimizer history.
                    if "diagnostics" in item and "physical_parameters" in item:
                        verify(item["reference"] == label_reference(row, trial, params, arm), "failed target receipt")
                        target_inputs(item, trial, arm, noise, arrays[arm])
                        result["failed_optimizer"] = error_compare.audit_solver(entry, item, params, method, lower)
                    elif "diagnostics" in item:
                        result["unverified_optimizer_calls"] = item["diagnostics"]["executions"]
                else:
                    verify(item["status"] == "ok", "unknown target status")
                    verify(item["reference"] == label_reference(row, trial, params, arm), "fitted target receipt")
                    actual = read_daily(
                        folder / row["site"] / f"{tag}.npz",
                        item["archive"],
                        replay=dict(
                            physical_parameters=item["physical_parameters"], multipliers=item["diagnostics"]["q"]
                        ),
                    )
                    result.update(
                        status="ok",
                        **evaluate(
                            entry, item, trial, arm, noise, params, arrays["base"], arrays[arm], actual, method, lower
                        ),
                    )
            outcomes.append(result)
    return outcomes


def conditional_degradation(comparisons):
    """After a lower clean fitting loss, count worsening of each future carbon metric."""
    result = dict(fitting_improved=len(comparisons), fields={})
    for field in OBS:
        percent_tested, percent_worse, rmse_worse = 0, [], []
        for site, tag, before, after in comparisons:
            a, b = before["later"]["metrics"][field], after["later"]["metrics"][field]
            identity = dict(site=site, tag=tag)
            if a["percent"] is not None and b["percent"] is not None:
                percent_tested += 1
                if transfer.direction(abs(a["percent"]), abs(b["percent"])) == "degraded":
                    percent_worse.append(identity)
            if transfer.direction(a["daily_rmse"], b["daily_rmse"]) == "degraded":
                rmse_worse.append(identity)
        result["fields"][field] = dict(
            absolute_percent=dict(tested=percent_tested, degraded=len(percent_worse), cases=percent_worse),
            daily_rmse=dict(tested=len(comparisons), degraded=len(rmse_worse), cases=rmse_worse),
        )
    return result


def changes_summary(rows):
    result = transfer.summarize(rows)
    improved = [
        (r["site"], r["tag"], r["baseline"], r["fitted"])
        for r in rows
        if r["status"] == "ok" and r["improvement"] == "improved"
    ]
    result["later_degradation_after_improvement"] = conditional_degradation(improved)
    result["failed_optimizer_work"] = error_compare.failed_solver_work(rows)
    return result


def zero_summary(rows):
    """The true no-change arm has no baseline improvement ratio."""
    s = transfer.summarize(rows)
    counts = (
        "scheduled_sites",
        "admitted_sites",
        "physical_unavailable_sites",
        "expected",
        "attempted",
        "successful",
        "failed",
        "missing",
        "complete_sites",
    )
    successes = [r for r in rows if r["status"] == "ok"]
    return dict(
        **{k: s[k] for k in counts},
        fitted_physical_loss=s["objective"]["fitted"],
        fitted_noisy_cost=transfer.named_summary(successes, lambda r: r["fitted_noisy_cost"]),
        parameter_deviation_percent=s["parameters"],
        max_parameter_deviation_percent=s["max_parameter_abs_error_percent"],
        any_active_bound=s["any_active_bound"],
        any_near_bound=s["any_near_bound"],
        solver=s["solver"],
        holdout={
            k: {name: s["holdout"][k][name] for name in ("fitted_percent", "fitted_abs_percent", "fitted_daily_rmse")}
            for k in OBS
        },
        cost=s["cost"],
        failed_optimizer_work=error_compare.failed_solver_work(rows),
    )


def by_noise(rows, summary):
    return dict(all=summary(rows), noise={f"noise{n}": summary([r for r in rows if r["noise"] == n]) for n in (0, 1)})


def site_medians(pairs, sites, expected):
    """Primary spatial comparison counts only sites with all planned paired targets."""
    rows = []
    for site in sites:
        subset = [p for p in pairs if p["site"] == site]
        valid = [p for p in subset if p["main_status"] == p["extra_status"] == "ok"]
        verify(len(subset) == expected, "station target denominator")
        count = len(valid)
        m = float(np.median([p["main_loss"] for p in valid])) if valid else None
        w = float(np.median([p["extra_loss"] for p in valid])) if valid else None
        rows.append(
            dict(
                site=site,
                tag="station_median",
                expected=expected,
                paired=count,
                complete=count == expected,
                main=m,
                metric=w,
                difference=None if not valid else w - m,
                comparison=None if not valid else transfer.direction(m, w),
            )
        )
    complete = [r for r in rows if r["complete"]]
    counts = transfer.count_directions((r["main"], r["metric"]) for r in complete)
    return dict(
        sites=rows,
        expected_sites=len(sites),
        complete_sites=len(complete),
        partial_sites=sum(0 < r["paired"] < expected for r in rows),
        no_common_target_sites=sum(r["paired"] == 0 for r in rows),
        metric_lower=counts["improved"],
        main_lower=counts["degraded"],
        equivalent=counts["same"],
        full_site_median_difference=transfer.named_summary(complete, lambda r: r["difference"]),
    )


def pair_changed(main_rows, weighted_rows, main_record, weighted_record, sites):
    by_key = {(r["site"], r["tag"]): r for r in main_rows}
    pairs, improved = [], {0: [], 1: []}
    for extra in weighted_rows:
        site, tag = extra["site"], extra["tag"]
        m = by_key[site, tag]
        if site not in sites or extra["arm"] == "base":
            continue
        pair = error_compare.compare_pair(
            m, extra, main_record["sites"][site]["results"][tag], weighted_record["sites"][site]["results"][tag]
        )
        pairs.append(pair)
        if pair.get("comparison") == "improved":
            improved[extra["noise"]].append((site, tag, m["fitted"], extra["fitted"]))
    comparable = error_compare.same_cpu(main_record, weighted_record)
    groups = by_noise(pairs, lambda p: error_compare.paired_summary(p, comparable))
    spatial = dict(
        all=site_medians(pairs, sites, 8),
        noise={f"noise{n}": site_medians([p for p in pairs if p["noise"] == n], sites, 4) for n in (0, 1)},
    )
    return dict(
        pairs=pairs,
        target_statistics=groups,
        station_medians=spatial,
        metric_later_degradation_after_lower_loss=dict(
            all=conditional_degradation(improved[0] + improved[1]),
            noise={f"noise{n}": conditional_degradation(improved[n]) for n in (0, 1)},
        ),
        same_cpu_conditions=comparable,
    )


def pair_zero(main_rows, weighted_rows, sites, comparable):
    pairs = []
    by_key = {(r["site"], r["tag"]): r for r in main_rows if r["arm"] == "base"}
    for extra in weighted_rows:
        if extra["arm"] != "base" or extra["site"] not in sites:
            continue
        m = by_key[extra["site"], extra["tag"]]
        pair = dict(
            site=extra["site"],
            tag=extra["tag"],
            noise=extra["noise"],
            main_status=m["status"],
            metric_status=extra["status"],
        )
        if m["status"] == extra["status"] == "ok":
            verify(
                m["reference"] == extra["reference"] and m["expected"] == extra["expected"] == [1.0] * 4,
                "paired no-change truth",
            )
            pair.update(
                main_loss=m["fitted"]["objective"],
                metric_loss=extra["fitted"]["objective"],
                main_deviation=m["relative_parameter_error"],
                metric_deviation=extra["relative_parameter_error"],
                main_calls=m["solver"]["executions"],
                metric_calls=extra["solver"]["executions"],
                main_optimizer=m["solver"]["optimizer"],
                metric_optimizer=extra["solver"]["optimizer"],
                main_replay=m["replay"],
                metric_replay=extra["replay"],
            )
        pairs.append(pair)

    def summary(rows):
        valid = [r for r in rows if r["main_status"] == r["metric_status"] == "ok"]
        return dict(
            expected=len(rows),
            paired=len(valid),
            main_only=sum(r["main_status"] == "ok" and r["metric_status"] != "ok" for r in rows),
            metric_only=sum(r["main_status"] != "ok" and r["metric_status"] == "ok" for r in rows),
            neither=sum(r["main_status"] != "ok" and r["metric_status"] != "ok" for r in rows),
            main_loss=transfer.named_summary(valid, lambda r: r["main_loss"]),
            metric_loss=transfer.named_summary(valid, lambda r: r["metric_loss"]),
            main_max_deviation=transfer.named_summary(valid, lambda r: max(abs(x) for x in r["main_deviation"])),
            metric_max_deviation=transfer.named_summary(valid, lambda r: max(abs(x) for x in r["metric_deviation"])),
            main_calls=sum(r["main_calls"] for r in valid),
            metric_calls=sum(r["metric_calls"] for r in valid),
            main_optimizer=transfer.sum_times([r["main_optimizer"] for r in valid]),
            metric_optimizer=transfer.sum_times([r["metric_optimizer"] for r in valid]),
            main_replay=transfer.sum_times([r["main_replay"] for r in valid]),
            metric_replay=transfer.sum_times([r["metric_replay"] for r in valid]),
        )

    return dict(pairs=pairs, statistics=by_noise(pairs, summary), same_cpu_conditions=comparable)


def method_report(record, rows, digest):
    changed = [r for r in rows if r["arm"] in CHANGED]
    null = [r for r in rows if r["arm"] == "base"]
    times = {site: transfer.site_timing(entry) for site, entry in record["sites"].items()}
    return dict(
        run=digest,
        contract=record["contract"],
        changed=by_noise(changed, changes_summary),
        no_change=by_noise(null, zero_summary),
        site_times=times,
        preparation=error_compare.preparation_totals(times),
        run_time=transfer.duration(record),
        run_peak_mib=record["peak_mib"],
        experiments=rows,
    )


def run(args):
    t, c = perf_counter(), process_time()
    verify(shared.available_virtual() > 5 * 2**30, "available system commit")
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    source = scripts(SOURCES)
    main, main_hash = read_run(args, args.main, "main")
    weighted, weighted_hash = read_run(args, args.weighted, "metric")
    plan, selection = protocol.read(args.panel)
    contract = common_contract(main, weighted, plan, selection)
    inventory = read_json(args.panel / "labels.json", contract["labels"])
    verify(list(inventory["sites"].values()) == contract["roster"]["rows"], "physical inventory")
    fit = contract["candidate"]["fit"]
    receipt = read_json(args.fit / "run.json", fit["report"])
    check_file(args.fit / receipt["checkpoints"][str(fit["step"])]["file"], fit["weights"])
    lower, moment = error_metric.load(args.metric, contract["candidate"], contract["freeze"])
    moment_record = read_json(args.metric / "run.json", moment)
    verify(moment == protocol.MOMENT and len(moment_record["sites"]) == 29, "fixed training moment population")
    all_rows = dict(main=[], metric=[])
    physical = []
    for row in contract["roster"]["rows"]:
        verify(transfer.peak_bytes(proc) < MEMORY_LIMIT, "statistics memory budget")
        site = row["site"]
        trial = plan["trials"][site]
        arrays, origin, params = site_labels(args.panel, row, trial)
        physical.append(
            dict(
                site=site,
                status=row["status"],
                reason=row.get("reason"),
                label_arms=list(arrays),
                label_archive=row["arms"],
                run=row.get("run"),
                case_receipt=row["case_receipt"],
            )
        )
        for method, record, folder in (("main", main, args.main), ("metric", weighted, args.weighted)):
            all_rows[method].extend(
                read_site(
                    folder,
                    method,
                    record["sites"][site],
                    row,
                    trial,
                    arrays,
                    origin,
                    params,
                    lower if method == "metric" else None,
                )
            )
        # Both methods must have seen the same fixed observations, even when replay failed.
        if row["status"] == "admitted":
            for tag in contract["tags"]:
                a, b = (r["sites"][site]["results"][tag] for r in (main, weighted))
                if "observations" in a and "observations" in b:
                    verify(a["reference"] == b["reference"], "paired label")
                    for k in ("seed", "sigma", "observations"):
                        np.testing.assert_array_equal(a[k], b[k])
        print(site, row["status"], flush=True)
    sites = contract["sites"]
    report = dict(
        selection=selection,
        labels=contract["labels"],
        inputs=contract["inputs"],
        plan=plan["trials"],
        candidate=contract["candidate"],
        frozen=contract["freeze"],
        metric=moment,
        moment=dict(archive=moment_record["archive"], training=moment_record["training"], sites=moment_record["sites"]),
        physical=dict(
            scheduled_sites=len(physical),
            scheduled_label_arms=len(physical) * len(protocol.ARMS),
            scheduled_changed_targets=len(physical) * len(CHANGED) * 2,
            scheduled_no_change_targets=len(physical) * 2,
            completed_label_arms=sum(len(r["label_arms"]) for r in physical),
            admitted_sites=len(sites),
            sites=physical,
        ),
        main=method_report(main, all_rows["main"], main_hash),
        metric_estimator=method_report(weighted, all_rows["metric"], weighted_hash),
        changed_comparison=pair_changed(all_rows["main"], all_rows["metric"], main, weighted, sites),
        no_change_comparison=pair_zero(
            all_rows["main"], all_rows["metric"], sites, error_compare.same_cpu(main, weighted)
        ),
        source=dict(
            scripts=source, command=sys.argv, python=sys.executable, numpy=np.__version__, affinity=proc.cpu_affinity()
        ),
    )
    verify(
        source == scripts(SOURCES)
        and sha(args.main / "run.json") == main_hash
        and sha(args.weighted / "run.json") == weighted_hash
        and sha(args.panel / "labels.json") == contract["labels"]
        and sha(args.panel / "selection.json") == selection
        and sha(args.freeze) == contract["freeze"]
        and sha(args.metric / "run.json") == moment
        and sha(args.fit / "run.json") == fit["report"],
        "confirmation audit inputs changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output / "report.json"
    write(out, report)
    peak = transfer.peak_bytes(proc)
    verify(peak < MEMORY_LIMIT, "statistics memory budget after serialization")
    report.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=peak / 2**20)
    write(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "training-panel", "fit", "freeze", "metric", "main", "weighted", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=18)
    run(parser.parse_args())
