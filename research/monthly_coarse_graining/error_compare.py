"""Audit the frozen winner's supplementary estimators against its primary inversion."""

import argparse
import sys
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import psutil

from . import daily_fit as fit
from . import daily_inverse as inverse
from . import error_inverse, error_metric
from . import shared_inverse as shared
from . import shared_transfer as transfer
from .compact_audit import check_file, command_path, read_json, sha
from .compact_run import OBS, PARAMS
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

MEMORY_LIMIT = int(0.6 * 2**30)


def frozen_winner(args, main):
    frozen = read_json(args.freeze, main["freeze"])
    name = frozen["decision"]["winner"]
    key = frozen["validation"][name]["candidate"]
    verify(frozen["names"][0] == name and frozen["authorized"][0] == key == main["candidate"], "frozen winner")
    return name, key


def check_moment(folder, panel, fit_path, freeze, key, winner):
    """Reconstruct the training-only residual matrix and its second moment."""
    factor, digest = error_metric.load(folder, key, freeze)
    record = read_json(folder / "run.json", digest)
    verify(record["winner"] == winner, "error-model winner")
    training_path = command_path(record, "--training")
    training, training_hash = error_metric.training_report(panel, training_path, fit_path)
    verify(training_hash == record["training"] and training["candidate"] == key, "training error provenance")
    selected, excluded, residuals = [], {}, []
    clock = 35040 + 48 * np.arange(1, shared.CHECK_DAYS + 1)
    for row in training["roster"]["rows"]:
        site = row["site"]
        result = training["sites"][site]
        if row["status"] != "admitted" or result["status"] != "ok":
            excluded[site] = result["status"]
            continue
        verify(set(row["arms"]) == set(result["arms"]) == set(fit.FIT_ARMS), "training error arms")
        selected.append(site)
        current = []
        for arm in fit.FIT_ARMS:
            forecast = result["arms"][arm]
            verify(forecast["status"] == "ok", "incomplete training forecast")
            truth = transfer.read_daily(panel / "labels" / site / f"{arm}.npz", row["arms"][arm], clock)
            pred = transfer.read_daily(training_path / site / f"{arm}.npz", forecast["daily"], clock)
            target = transfer.project(truth[: shared.CALIBRATION_DAYS])
            current.append((transfer.project(pred[: shared.CALIBRATION_DAYS]) - target) / inverse.normalize(target))
        residuals.append(np.stack(current))
    verify(selected == record["sites"] and excluded == record["excluded"] and selected, "error training population")
    x = np.stack(residuals)
    with np.load(check_file(folder / "error.npz", record["archive"]), allow_pickle=False) as z:
        verify(set(z.files) == {"residuals", "covariance", "factor"} and len(z.files) == 3, "error packet schema")
        saved_x, cov, saved_factor = z["residuals"], z["covariance"], z["factor"]
    np.testing.assert_allclose(saved_x, x, atol=transfer.ATOL, rtol=transfer.RTOL)
    matrix, independently_factored = rebuild_moment(saved_x)
    np.testing.assert_allclose(cov, matrix, atol=1e-12, rtol=1e-13)
    np.testing.assert_allclose(saved_factor, independently_factored, atol=1e-12, rtol=1e-13)
    np.testing.assert_array_equal(saved_factor, factor)
    transfer.close(record["trace"], float(np.trace(matrix)), "error moment trace")
    transfer.close(record["diagonal"], np.diag(matrix).tolist(), "error moment diagonal")
    transfer.close(record["eigenvalues"], np.linalg.eigvalsh(matrix).tolist(), "error moment eigenvalues")
    transfer.close(record["mean"], saved_x.mean((0, 1)).tolist(), "error residual mean")
    return factor, dict(
        run=digest,
        archive=record["archive"],
        training=training_hash,
        sites=selected,
        excluded=excluded,
        prior=record["prior"],
        trace=record["trace"],
        eigenvalues=record["eigenvalues"],
        maximum_residual_difference=float(abs(saved_x - x).max()),
    )


def rebuild_moment(residuals):
    x = np.asarray(residuals, dtype=np.float64)
    verify(x.ndim == 3 and x.shape[0] > 0 and x.shape[1:] == (5, 78) and np.isfinite(x).all(), "error residuals")
    flat = x.reshape(-1, 78)
    matrix = np.eye(78) + flat.T @ flat / len(flat)
    return matrix, np.linalg.cholesky(matrix)


def supplement_contract(folder, method, main, winner, moment, main_record):
    digest = sha(folder / "run.json")
    record = read_json(folder / "run.json", digest)
    c = record["contract"]
    verify(
        record["complete"] is True and read_json(folder / "complete.json") == dict(run=digest, group="test"),
        "completed supplementary receipt",
    )
    verify(
        c["method"] == method
        and c["winner"] == winner
        and c["candidate"] == main["candidate"]
        and c["freeze"] == main["freeze"]
        and c["roster"] == main["roster"]
        and c["metric"] == moment
        and c["source"] == scripts(error_inverse.SOURCES),
        "supplementary identity",
    )
    verify(
        c["sites"] == error_inverse.selected_sites(main["roster"], method)
        and c["budget"] == main["limit"] == 40
        and c["days"] == main["days"]
        and c["check_days"] == main["check_days"]
        and c["seed"] == main["seed"]
        and c["tags"] == main["tags"]
        and c["fit"] == main["fit_path"]
        and c["panel"] == main["panel"],
        "fixed supplementary scope",
    )
    np.testing.assert_array_equal(c["bounds"], [inverse.LOWER, inverse.UPPER])
    verify(c["prior"] == (None if method == "physical" else error_metric.PRIOR.tolist()), "supplementary prior")
    verify(
        tuple(record["parameter_names"]) == PARAMS
        and tuple(record["channels"]) == inverse.CHANNELS
        and record["physics"] == main_record["physics"]
        and c["cpu"] == record["cpu"]
        and record["runtime"]["source_sha256"] == main_record["runtime"]["source_sha256"],
        "physical/runtime identity",
    )
    verify(set(record["sites"]) <= {r["site"] for r in c["roster"]["rows"]}, "supplementary site identities")
    return record, digest


def transformed_initial(entry, observations, sigma, lower):
    """Independently whiten the initial projection and observation Jacobian."""
    p, j = np.asarray(entry["initial_projection"]), np.asarray(entry["initial_jacobian"])
    verify(p.shape == (78,) and j.shape == (78, 4) and lower.shape == (78, 78), "metric projection dimensions")
    values = np.column_stack(((p - observations) / sigma, j / sigma[:, None]))
    whitened = np.linalg.solve(lower, values)
    return dict(initial_projection=whitened[:, 0].tolist(), initial_jacobian=whitened[:, 1:].tolist())


def target_inputs(row, arm, noise, seed, truth):
    verify(
        row["arm"] == arm and row["noise"] == noise and row["seed"] == seed + inverse.HOLDOUTS.index(arm),
        "target identity",
    )
    clean = transfer.project(truth[: shared.CALIBRATION_DAYS])
    sigma = inverse.normalize(clean)
    y = clean + np.random.default_rng(row["seed"]).normal(size=clean.shape) * sigma * noise
    verify(np.shape(row["sigma"]) == np.shape(row["observations"]) == (78,), "target shape")
    np.testing.assert_allclose(row["sigma"], sigma, atol=transfer.ATOL, rtol=transfer.RTOL)
    np.testing.assert_allclose(row["observations"], y, atol=transfer.ATOL, rtol=transfer.RTOL)
    return clean, sigma, y


def audit_solver(entry, row, params, method, lower):
    q = np.asarray(row["diagnostics"]["q"])
    np.testing.assert_array_equal(row["physical_parameters"], q * params)
    # Prior residual and gradient at q0=1 are both zero. For the metric
    # estimator the history's condition uses its whitened observation Jacobian.
    y, sigma = np.asarray(row["observations"]), np.asarray(row["sigma"])
    if method == "metric":
        verify(lower is not None, "error factor required")
        entry = transformed_initial(entry, y, sigma, lower)
        y, sigma = np.zeros(78), np.ones(78)
    opt = transfer.solver(entry, row, y, sigma, 40)
    prior = error_metric.PRIOR if method in ("prior", "metric") else None

    def penalty(v):
        return 0.0 if prior is None else float(np.sum(((np.asarray(v) - 1) / prior) ** 2) / 2)

    for trial in row["diagnostics"]["history"]:
        verify(trial["cost"] >= penalty(trial["q"]) - transfer.ATOL, "negative internal data term")
    opt["prior_penalty"] = penalty(q)
    opt["internal_data_term"] = opt["final_cost"] - opt["prior_penalty"]
    return opt


def audit_supplement(entry, row, arm, noise, seed, params, baseline, truth, actual, method, lower):
    """Verify common physical scores and the correct internal solver objective."""
    clean, sigma, y = target_inputs(row, arm, noise, seed, truth)
    q = np.asarray(row["diagnostics"]["q"])
    expected = np.asarray(ARMS[arm])
    error = (q / expected - 1) * 100
    np.testing.assert_array_equal(row["expected"], expected)
    np.testing.assert_array_equal(row["relative_error_percent"], error)
    base_score = transfer.physical(baseline, truth, clean, sigma)
    fitted_score = transfer.physical(actual, truth, clean, sigma)
    noisy, _ = transfer.objective(actual, y, sigma)
    transfer.close(row["baseline_physical"], base_score, "baseline physical score")
    transfer.close(row["fitted_physical"], fitted_score, "replay physical score")
    transfer.close(row["fitted_physical_noisy_cost"], noisy, "noisy physical replay score")
    if method == "physical":
        np.testing.assert_allclose(
            entry["initial_projection"], transfer.project(baseline[: shared.CALIBRATION_DAYS]), atol=1e-8, rtol=0
        )
    opt = audit_solver(entry, row, params, method, lower)
    b, f = base_score["objective"], fitted_score["objective"]
    return dict(
        expected=expected.tolist(),
        q=q.tolist(),
        physical_parameters=row["physical_parameters"],
        relative_parameter_error=error.tolist(),
        baseline=base_score,
        fitted=fitted_score,
        fitted_noisy_cost=noisy,
        delta=f - b,
        relative_delta_percent=None if b == 0 else (f - b) / b * 100,
        loss_ratio=None if b == 0 else f / b,
        improvement=transfer.direction(b, f),
        solver=opt,
        replay=transfer.duration(row["replay_cost"]),
        archive=row["archive"],
        reference=row["reference"],
    )


def outcomes(folder, method, record, main, root, panel, lower):
    selected = (
        error_inverse.selected_sites(main["roster"], method)
        if method
        else [r["site"] for r in main["roster"]["rows"] if r["status"] == "admitted"]
    )
    results, timings = [], {}
    # Supplementary receipts have a fixed panel calendar but omit first_year/group.
    source_record = dict(record, contract=dict(record["contract"], group="test"))
    for scheduled in main["roster"]["rows"]:
        site = scheduled["site"]
        entry = record["sites"].get(site, {})
        if method:
            entry = dict(entry, first_year=1963)
        timings[site] = transfer.site_timing(entry)
        raw_rows = entry.get("results", {})
        verify(set(raw_rows) <= set(main["tags"]), "unregistered target")
        inputs, base, truths = None, None, {}
        for arm in inverse.HOLDOUTS:
            for noise in (0.0, 1.0):
                tag = f"{arm}-noise{noise:g}"
                result = dict(site=site, tag=tag, arm=arm, noise=noise)
                row = raw_rows.get(tag)
                if scheduled["status"] != "admitted":
                    verify(not raw_rows, "unavailable site has inverse trials")
                    result.update(status="physical_unavailable", reason=scheduled.get("reason"))
                elif site not in selected:
                    verify(not raw_rows, "extra site outside supplemental scope")
                    result.update(status="not_scheduled")
                elif row is None:
                    result.update(status="missing", reason=entry.get("reason"))
                elif row["status"] == "failed" and "diagnostics" not in row:
                    result.update(status="failed", reason=row["reason"])
                else:
                    verify(row["status"] in ("ok", "failed"), "unknown inverse result")
                    if inputs is None:
                        inputs = transfer.case_and_labels(root, panel, scheduled, entry, source_record)
                        base = transfer.reference(inputs, "base", entry["base_reference"])
                    if arm not in truths:
                        truths[arm] = transfer.reference(inputs, arm, row["reference"])
                    else:
                        verify(
                            row["reference"]
                            == dict(
                                report=inputs[2],
                                daily=inputs[1]["arms"][arm]["sha"],
                                name=arm,
                                parameters=(inputs[4] * np.asarray(ARMS[arm])).tolist(),
                            ),
                            "shared truth receipt",
                        )
                    if row["status"] == "failed":
                        # The optimizer may have completed before physical replay failed.
                        target_inputs(row, arm, noise, main["seed"], truths[arm])
                        result.update(
                            status="failed",
                            reason=row["reason"],
                            failed_optimizer=audit_solver(entry, row, inputs[4], method, lower),
                        )
                    else:
                        actual = transfer.read_daily(
                            folder / site / f"{tag}.npz", row["archive"], inputs[3], replay=True
                        )
                        operands = (entry, row, arm, noise, main["seed"], inputs[4], base, truths[arm], actual)
                        checked = (
                            transfer.evaluate(*operands, main["limit"])
                            if method is None
                            else audit_supplement(*operands, method, lower)
                        )
                        result.update(status="ok", **checked)
                results.append(result)
    return results, timings, selected


def compare_pair(main, extra, main_row=None, extra_row=None):
    verify(all(main[k] == extra[k] for k in ("site", "tag", "arm", "noise")), "paired target")
    pair = dict(
        site=main["site"],
        tag=main["tag"],
        arm=main["arm"],
        noise=main["noise"],
        main_status=main["status"],
        extra_status=extra["status"],
    )
    if main["status"] != "ok" or extra["status"] != "ok":
        return pair
    verify(main["reference"] == extra["reference"] and main["expected"] == extra["expected"], "paired truth")
    if main_row is not None:
        for k in ("observations", "sigma", "seed"):
            np.testing.assert_array_equal(main_row[k], extra_row[k])
    transfer.close(main["baseline"], extra["baseline"], "paired physical baseline")
    a, b = main["fitted"]["objective"], extra["fitted"]["objective"]
    pair.update(
        main_loss=a,
        extra_loss=b,
        delta=b - a,
        relative_delta_percent=None if a == 0 else (b - a) / a * 100,
        comparison=transfer.direction(a, b),
        main_q=main["q"],
        extra_q=extra["q"],
        q_delta=(np.asarray(extra["q"]) - main["q"]).tolist(),
        physical_parameter_delta=(np.asarray(extra["physical_parameters"]) - main["physical_parameters"]).tolist(),
        abs_parameter_error_delta=(
            abs(np.asarray(extra["relative_parameter_error"])) - abs(np.asarray(main["relative_parameter_error"]))
        ).tolist(),
        main_solver_status=main["solver"]["status"],
        extra_solver_status=extra["solver"]["status"],
        main_calls=main["solver"]["executions"],
        extra_calls=extra["solver"]["executions"],
        main_time={k: main["solver"][k] for k in ("evaluation", "optimizer", "optimizer_overhead")},
        extra_time={k: extra["solver"][k] for k in ("evaluation", "optimizer", "optimizer_overhead")},
    )
    pair["main_time"]["replay"], pair["extra_time"]["replay"] = main["replay"], extra["replay"]
    holdout = {}
    for k in OBS:
        m, e = main["fitted"]["later"]["metrics"][k], extra["fitted"]["later"]["metrics"][k]
        holdout[k] = dict(
            main_percent=m["percent"],
            extra_percent=e["percent"],
            abs_percent_delta=None
            if m["percent"] is None or e["percent"] is None
            else abs(e["percent"]) - abs(m["percent"]),
            rmse_delta=e["daily_rmse"] - m["daily_rmse"],
        )
    pair["holdout"] = holdout
    return pair


def same_cpu(main, other):
    keys = ("backend", "x64", "platform", "packages", "xla_flags")
    return main["cpu"] == other["cpu"] and all(main["runtime"].get(k) == other["runtime"].get(k) for k in keys)


def paired_summary(pairs, comparable):
    both = [p for p in pairs if p["main_status"] == p["extra_status"] == "ok"]
    counts = dict(
        expected=len(pairs),
        paired=len(both),
        main_only=sum(p["main_status"] == "ok" and p["extra_status"] != "ok" for p in pairs),
        extra_only=sum(p["main_status"] != "ok" and p["extra_status"] == "ok" for p in pairs),
        neither=sum(p["main_status"] != "ok" and p["extra_status"] != "ok" for p in pairs),
    )
    stat = transfer.named_summary
    out = dict(
        counts=counts,
        physical_loss=transfer.count_directions((p["main_loss"], p["extra_loss"]) for p in both),
        main_loss=stat(both, lambda p: p["main_loss"]),
        extra_loss=stat(both, lambda p: p["extra_loss"]),
        delta=stat(both, lambda p: p["delta"]),
        relative_delta_percent=stat(both, lambda p: p["relative_delta_percent"]),
        main_calls=sum(p["main_calls"] for p in both),
        extra_calls=sum(p["extra_calls"] for p in both),
    )
    out["holdout"] = {
        k: dict(
            abs_percent_delta=stat(both, lambda p: p["holdout"][k]["abs_percent_delta"]),
            rmse_delta=stat(both, lambda p: p["holdout"][k]["rmse_delta"]),
            abs_percent_change=transfer.count_directions(
                (abs(p["holdout"][k]["main_percent"]), abs(p["holdout"][k]["extra_percent"]))
                for p in both
                if p["holdout"][k]["abs_percent_delta"] is not None
            ),
        )
        for k in OBS
    }
    out["parameters"] = {
        name: dict(
            q_delta=stat(both, lambda p: p["q_delta"][i]),
            abs_error_delta=stat(both, lambda p: p["abs_parameter_error_delta"][i]),
            abs_error_change=transfer.count_directions((0.0, p["abs_parameter_error_delta"][i]) for p in both),
        )
        for i, name in enumerate(PARAMS)
    }
    out["timing"] = dict(same_cpu_conditions=comparable)
    for name in ("evaluation", "optimizer", "optimizer_overhead", "replay"):
        m = transfer.sum_times([p["main_time"][name] for p in both])
        e = transfer.sum_times([p["extra_time"][name] for p in both])
        out["timing"][name] = dict(
            main=m, extra=e, extra_over_main_cpu=e["cpu_s"] / m["cpu_s"] if comparable and m["cpu_s"] > 0 else None
        )
    return out


def preparation_totals(times):
    result = {}
    for name in sorted({k for t in times.values() for k in t}):
        values = [t[name] for t in times.values() if name in t]
        if name.endswith("_cache_reused"):
            result[name] = dict(reused=sum(values), built=len(values) - sum(values), recorded=len(values))
        else:
            result[name] = dict(**transfer.sum_times(values), recorded_sites=len(values))
    return result


def failed_solver_work(rows):
    items = [r["failed_optimizer"] for r in rows if "failed_optimizer" in r]
    return dict(
        recorded=len(items),
        executions=sum(r["executions"] for r in items),
        evaluation=transfer.sum_times([r["evaluation"] for r in items]),
        optimizer=transfer.sum_times([r["optimizer"] for r in items]),
    )


def common_intersection(primary, reports):
    """Show the shared scope and all-success subset without changing other denominators."""
    sites = set(primary["scope"])
    for method in reports.values():
        sites &= set(method["scope"])
    ordered = [site for site in primary["scope"] if site in sites]
    all_rows = dict(main=primary["experiments"], **{k: v["experiments"] for k, v in reports.items()})
    keys = {(r["site"], r["tag"]) for r in primary["experiments"] if r["site"] in sites}
    success = set(keys)
    for rows in all_rows.values():
        success &= {(r["site"], r["tag"]) for r in rows if r["status"] == "ok"}
    return dict(
        scheduled_sites=ordered,
        expected=len(keys),
        common_success=len(success),
        identities=[dict(site=site, tag=tag) for site, tag in sorted(success)],
        summary={
            k: transfer.summarize([r for r in rows if (r["site"], r["tag"]) in success]) for k, rows in all_rows.items()
        },
    )


def run(args):
    t, c = perf_counter(), process_time()
    sources = scripts(("error_compare", "shared_transfer"))
    verify(shared.available_virtual() > 5 * 2**30, "available system commit")
    supplied = [
        (k, p)
        for k, p in (("prior", args.prior_run), ("metric", args.metric_run), ("physical", args.physical_run))
        if p is not None
    ]
    verify(supplied, "at least one completed supplemental result required")
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    main_hint = read_json(args.main / "run.json")["contract"]
    verify(main_hint["group"] == "test", "primary frozen test inversion required")
    winner, key = frozen_winner(args, main_hint)
    main_args = SimpleNamespace(run=args.main, root=args.root, panel=args.panel, freeze=args.freeze)
    main_record, main, root, main_hash, adapter = transfer.contract_for(main_args)
    verify(main == main_hint, "primary contract changed")
    lower, moment = check_moment(args.error_model, args.panel, Path(main["fit_path"]), main["freeze"], key, winner)
    main_rows, main_times, admitted = outcomes(args.main, None, main_record, main, root, args.panel, None)
    primary = dict(
        run=main_hash,
        contract=main,
        adapter=adapter,
        scope=admitted,
        summary=transfer.groups(main_rows, main),
        experiments=main_rows,
        site_times=main_times,
        preparation=preparation_totals(main_times),
        run_time=transfer.duration(main_record),
        run_peak_mib=main_record["peak_mib"],
    )
    reports = {}
    for method, path in supplied:
        record, digest = supplement_contract(path, method, main, winner, moment["run"], main_record)
        rows, times, selected = outcomes(
            path, method, record, main, root, args.panel, lower if method == "metric" else None
        )
        scope = [r for r in rows if r["status"] != "not_scheduled"]
        common = [r for r in main_rows if r["status"] == "physical_unavailable" or r["site"] in selected]
        look = {(r["site"], r["tag"]): r for r in main_rows}
        pairs = []
        for extra in rows:
            if extra["site"] not in selected:
                continue
            m = look[extra["site"], extra["tag"]]
            site, tag = extra["site"], extra["tag"]
            pairs.append(
                compare_pair(
                    m,
                    extra,
                    main_record["sites"].get(site, {}).get("results", {}).get(tag),
                    record["sites"].get(site, {}).get("results", {}).get(tag),
                )
            )
        comparable = same_cpu(main_record, record)
        reports[method] = dict(
            run=digest,
            contract=record["contract"],
            scope=selected,
            original_scheduled_sites=len(main["roster"]["rows"]),
            original_admitted_sites=len(admitted),
            not_scheduled_sites=len(admitted) - len(selected),
            original_expected_experiments=len(admitted) * len(main["tags"]),
            expected_experiments=len(selected) * len(main["tags"]),
            main_on_scope=transfer.groups(common, main),
            supplement=transfer.groups(scope, main),
            experiments=rows,
            pairs=pairs,
            paired=dict(
                all=paired_summary(pairs, comparable),
                noise={
                    f"noise{n:g}": paired_summary([p for p in pairs if p["noise"] == n], comparable)
                    for n in main["noise"]
                },
                combination={
                    tag: paired_summary([p for p in pairs if p["tag"] == tag], comparable) for tag in main["tags"]
                },
            ),
            site_times=times,
            preparation=preparation_totals(times),
            failed_solver_work=failed_solver_work(rows),
            run_time=transfer.duration(record),
            run_peak_mib=record["peak_mib"],
            same_cpu_conditions=comparable,
        )
        verify(sha(path / "run.json") == digest, "supplement changed")
        print(
            method,
            reports[method]["paired"]["all"]["counts"],
            reports[method]["paired"]["all"]["physical_loss"],
            flush=True,
        )
    verify(
        reports and sha(args.main / "run.json") == main_hash and sha(args.error_model / "run.json") == moment["run"],
        "missing or changed input",
    )
    verify(sources == scripts(tuple(sources)), "statistics source changed")
    peak = transfer.peak_bytes(proc)
    verify(peak < MEMORY_LIMIT, "statistics memory budget")
    report = dict(
        winner=winner,
        candidate=key,
        freeze=main["freeze"],
        moment=moment,
        primary=primary,
        methods=reports,
        common_intersection=common_intersection(primary, reports),
        source=dict(
            script=sources["error_compare"],
            dependencies={"shared_transfer": sources["shared_transfer"]},
            command=sys.argv,
            python=sys.executable,
            numpy=np.__version__,
            affinity=proc.cpu_affinity(),
        ),
        peak_mib=peak / 2**20,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    report_file = args.output / "report.json"
    write(report_file, report)
    peak = transfer.peak_bytes(proc)
    verify(peak < MEMORY_LIMIT, "statistics memory budget after writing")
    report.update(peak_mib=peak / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t)
    write(report_file, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "panel", "freeze", "error-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("prior-run", "metric-run", "physical-run", "root"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--cpu", type=int, default=18)
    run(parser.parse_args())
