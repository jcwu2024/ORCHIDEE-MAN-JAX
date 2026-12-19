"""Read-only verification and statistics for completed shared-inverse experiments."""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import compact_package as package
from . import daily_inverse as inverse
from . import shared_assess as assess
from . import shared_data as data
from . import shared_inverse
from .compact_audit import check_file, read_json, sha
from .compact_run import OBS, PARAMS
from .compact_score import metrics
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

DAYS = shared_inverse.CALIBRATION_DAYS
CHECK = shared_inverse.CHECK_DAYS
MONTH_LENGTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
ATOL = 1e-10
RTOL = 1e-10
MEMORY_LIMIT = int(0.55 * 2**30)
NEAR_BOUND_FRACTION = 1e-6


def close(actual, expected, name):
    """Check independently recomputed statistics, allowing summation roundoff."""
    if isinstance(expected, dict):
        verify(isinstance(actual, dict) and set(actual) == set(expected), (name, "fields"))
        for key in expected:
            close(actual[key], expected[key], f"{name}.{key}")
    elif isinstance(expected, (list, tuple)):
        verify(isinstance(actual, (list, tuple)) and len(actual) == len(expected), (name, "length"))
        for i, value in enumerate(expected):
            close(actual[i], value, f"{name}[{i}]")
    elif isinstance(expected, float):
        verify(
            type(actual) in (float, int) and np.isfinite(actual) and np.isclose(actual, expected, atol=ATOL, rtol=RTOL),
            (name, actual, expected),
        )
    else:
        verify(actual == expected, (name, actual, expected))


def project(daily):
    """Independent NumPy reading of the fixed no-leap 26-observation year."""
    a = np.asarray(daily)
    verify(a.ndim == 2 and a.shape[1] == 6 and len(a) > 0 and len(a) % 365 == 0, "annual observation shape")
    a = a.reshape(-1, 365, 6)
    flux = np.stack((a[:, :, 0], a[:, :, 4] + a[:, :, 5]), axis=2)
    monthly = np.add.reduceat(flux, np.r_[0, MONTH_LENGTHS.cumsum()[:-1]], axis=1) / MONTH_LENGTHS[None, :, None]
    return np.c_[monthly[:, :, 0], monthly[:, :, 1], a[:, -1, 2:4]].ravel()


def objective(candidate, observations, sigma):
    residual = (project(candidate[:DAYS]) - observations) / sigma
    return float(residual @ residual / 2), float(np.sqrt(np.mean(residual**2)))


def physical(candidate, truth, clean, sigma):
    cost, rms = objective(candidate, clean, sigma)
    return dict(
        objective=cost,
        rms_in_sigma=rms,
        calibration=metrics(truth[:DAYS], candidate[:DAYS]),
        later=metrics(truth[DAYS:], candidate[DAYS:]),
    )


def read_daily(path, digest, clock, *, replay=False):
    """Hash the complete file but decompress only the two relevant arrays."""
    with np.load(check_file(path, digest), allow_pickle=False) as z:
        verify(len(z.files) == len(set(z.files)) and {"obs", "clock"} <= set(z.files), "daily fields")
        if replay:
            verify(set(z.files) == {"obs", "clock"}, "physical replay schema")
        observed, stored_clock = z["obs"], z["clock"]
    verify(
        observed.ndim == 2
        and observed.shape == (len(stored_clock), 6)
        and observed.dtype.kind == "f"
        and stored_clock.dtype.kind in "iu",
        "daily array shape",
    )
    verify(len(observed) >= len(clock) and (not replay or len(observed) == len(clock)), "daily interval")
    np.testing.assert_array_equal(stored_clock[: len(clock)], clock)
    observed = observed[: len(clock)]
    verify(np.isfinite(observed).all(), "nonfinite daily observations")
    return observed


def source_matches(record):
    verify(isinstance(record, dict) and record and record == scripts(tuple(record)), "source digest mismatch")


def verify_adapter(folder, candidate, report):
    receipt = folder.with_name(folder.name + ".inverse_backend.json")
    if not receipt.exists():
        verify(candidate["backend"] not in ("rooted", "flux"), "missing inverse adapter receipt")
        return None
    extra = read_json(receipt)
    verify(
        extra["output"] == str(folder.resolve())
        and extra["backend"] == candidate["backend"]
        and extra["forecast"] == candidate["source"]
        and extra["protocol"] == candidate["protocol"],
        "adapter candidate identity",
    )
    source_matches(extra["adapter"])
    digest = sha(receipt)
    final = folder / f"inverse-backend-{report}.json"
    verify(read_json(final) == dict(run=report, adapter=digest), "adapter completion")
    return dict(receipt=digest, complete=sha(final))


def verify_fit(candidate, contract, panel):
    fit = candidate["fit"]
    folder = Path(contract["fit_path"])
    record = read_json(folder / "run.json", fit["report"])
    step = fit["step"]
    verify(
        type(step) is int and 0 < step <= record["completed"] and record["network"] == fit["network"],
        "training checkpoint identity",
    )
    item = record["checkpoints"][str(step)]
    verify(item["sha"] == fit["weights"] and Path(item["file"]).name == item["file"], "checkpoint manifest")
    check_file(folder / item["file"], fit["weights"])
    if panel is not None:
        roster = data.roster(panel, "train")
        verify(assess.provenance(folder, step, roster) == fit, "training provenance")
    return fit


def contract_for(args):
    folder = args.run
    report = sha(folder / "run.json")
    record = read_json(folder / "run.json", report)
    contract = record["contract"]
    group = contract["group"]
    verify(
        record["complete"] is True and read_json(folder / "complete.json") == dict(run=report, group=group),
        "completed shared inverse receipt",
    )
    verify(
        contract["days"] == DAYS
        and contract["check_days"] == CHECK
        and record["prior"] is None
        and tuple(record["channels"]) == inverse.CHANNELS
        and tuple(record["obs"]) == OBS
        and tuple(record["parameter_names"]) == PARAMS
        and 0 < contract["limit"] <= 40,
        "inverse protocol",
    )
    np.testing.assert_array_equal(record["bounds"], [inverse.LOWER, inverse.UPPER])
    arms, noise = contract["arms"], contract["noise"]
    verify(
        arms
        and noise
        and len(set(arms)) == len(arms)
        and set(arms) <= set(inverse.HOLDOUTS)
        and len(set(noise)) == len(noise)
        and set(noise) <= {0.0, 1.0},
        "experiment options",
    )
    verify(contract["tags"] == shared_inverse.expected_tags(arms, noise), "experiment tags")
    candidate = contract["candidate"]
    verify(
        candidate["physics"] == record["physics"] and candidate["protocol"] == assess.protocol(), "candidate identity"
    )
    source_matches(candidate["source"])
    verify(contract["source"] == scripts(shared_inverse.SOURCES), "shared inversion source")
    if candidate["backend"] == "daily":
        verify(candidate["source"] == scripts(assess.Daily.sources), "daily forecast source")
    elif candidate["backend"] in ("rooted", "flux"):
        from . import inverse_backend

        verify(
            candidate["source"] == scripts(inverse_backend.BACKENDS[candidate["backend"]].sources),
            "alternate forecast source",
        )
    root = Path(contract["root"])
    if args.root is not None:
        verify(args.root.resolve() == root.resolve(), "input root changed")
    roster = contract["roster"]
    verify(roster["group"] == group, "cohort group")
    if group == "development":
        verify(
            args.panel is None and args.freeze is None and contract["panel"] is None and contract["freeze"] is None,
            "development isolation",
        )
        verify(
            all(row["status"] == "admitted" and row["site"] in ("109", "359") for row in roster["rows"]),
            "development cohort",
        )
    else:
        verify(
            group in ("validation", "test")
            and args.panel is not None
            and args.panel.resolve() == Path(contract["panel"]).resolve(),
            "explicit panel",
        )
        verify(
            arms == list(inverse.HOLDOUTS) and noise == [0.0, 1.0] and contract["limit"] == 40, "full group protocol"
        )
        # Check the frozen plan before opening this partition's label files.
        if group == "test":
            verify(args.freeze is not None, "test freeze required")
            frozen = read_json(args.freeze, contract["freeze"])
            verify(
                frozen["selection"] == data.SELECTION
                and frozen["protocol"] == assess.protocol()
                and candidate in frozen["authorized"],
                "frozen candidate",
            )
            source_matches(frozen["script"])
        verify(assess.guard(group, candidate, args.freeze) == contract["freeze"], "freeze receipt")
        verify(data.roster(args.panel, group) == roster, "panel roster changed")
    sites = [r["site"] for r in roster["rows"]]
    verify(len(sites) == len(set(sites)) and set(record["sites"]) <= set(sites), "cohort identities")
    verify(record["summary"] == shared_inverse.summary(roster, record["sites"], contract["tags"]), "run denominator")
    verify_fit(candidate, contract, args.panel)
    adapter = verify_adapter(folder, candidate, report)
    return record, contract, root, report, adapter


def case_and_labels(root, panel, row, entry, record):
    site = row["site"]
    if panel is None:
        compact = root / "outputs/research/monthly_coarse_graining/compact_20261219"
        case = compact / "cases" / site
        labels = compact / "daily/long" / site
    else:
        verify(re.fullmatch(r"\d{3}\.0-\d{3}\.0", site) is not None, "site identifier")
        case, labels = panel / "cases" / site, panel / "labels" / site
        verify(entry["case"] == row["case"], "panel case")
        receipt = read_json(panel / "receipts" / f"{site}.json", row["case_receipt"])
        verify(
            receipt["site"] == site
            and receipt["status"] == "admitted"
            and receipt["case_sha256"] == entry["case"]
            and receipt["initial_sha256"] == entry["initial"]
            and receipt["weather_sha256"] == entry["weather"]
            and receipt["selection_sha256"] == data.SELECTION,
            "panel admission",
        )
        np.testing.assert_array_equal(receipt["checks"]["parameters"], entry["baseline"])
    meta = read_json(case / "case.json", entry["case"])
    m = meta["bundle"]
    verify(
        meta["format"] == 1
        and m["site_code"] == site
        and m["physics"] == record["physics"]
        and m["package"] == record["runtime"]["source_sha256"]
        and meta["initial"] == entry["initial"]
        and meta["weather"] == entry["weather"],
        "case identity",
    )
    check_file(case / "initial.npz", entry["initial"])
    check_file(case / "used_run.def", m["deck"])
    weather = read_json(case / "weather/run.json", entry["weather"])
    verify(
        weather["format"] == 1 and weather["inputs"] == {k: m[k] for k in ("physics", "deck", "config", "start")},
        "weather identity",
    )
    check_file(case / "weather/atmosphere.npz", weather["forcing"])
    year, start = m["start"]["year"], m["start"]["initial_clock"]
    verify(
        year == entry["first_year"]
        and weather["counts"][:6] == [365] * 6
        and [x["year"] for x in weather["years"][:6]] == list(range(year, year + 6)),
        "six-year source calendar",
    )
    for i, forcing in enumerate(weather["years"][:6]):
        verify(
            forcing["first"] == start + 1 + i * 365 * 48 and forcing["last"] == start + (i + 1) * 365 * 48,
            "annual source clock",
        )
    params = np.asarray(entry["baseline"])
    np.testing.assert_array_equal(params, m["start"]["parameter_readback"])
    verify(params.shape == (4,) and np.isfinite(params).all() and np.all(params > 0), "baseline parameters")
    label_hash = entry["base_reference"]["report"]
    if panel is not None:
        verify(label_hash == row["report"] and weather["forcing"] == receipt["atmosphere_sha256"], "panel labels")
    label = read_json(labels / "run.json", label_hash)
    origin = dict(
        case=entry["case"],
        initial=entry["initial"],
        weather=entry["weather"],
        forcing=weather["forcing"],
        bundle=m,
        mode="control",
    )
    verify(
        label["format"] == 1
        and label["days"] >= CHECK
        and label["origin"] == origin
        and tuple(label["parameter_axes"]) == PARAMS,
        "label lineage",
    )
    verify(
        label["source"] == scripts(package.SOURCES + ("compact_run",))
        and label["script"] == scripts(("daily_labels",)),
        "physical target source",
    )
    if panel is not None:
        verify(
            label["panel"]
            == dict(
                selection=data.SELECTION,
                group=record["contract"]["group"],
                admission=row["case_receipt"],
                arms=["base", *inverse.HOLDOUTS],
            ),
            "label partition",
        )
        verify({k: v["sha"] for k, v in label["arms"].items()} == row["arms"], "panel label arms")
        verify(label["caller"] == scripts(("panel_labels",)), "panel label source")
    clock = start + 48 * np.arange(1, CHECK + 1)
    return labels, label, label_hash, clock, params


def reference(inputs, arm, proof):
    labels, label, label_hash, clock, params = inputs
    rec = label["arms"][arm]
    expected = params * np.asarray(ARMS[arm])
    np.testing.assert_array_equal(rec["multipliers"], ARMS[arm])
    np.testing.assert_array_equal(rec["parameters"], expected)
    verify(proof == dict(report=label_hash, daily=rec["sha"], name=arm, parameters=expected.tolist()), "label receipt")
    return read_daily(labels / f"{arm}.npz", rec["sha"], clock)


def duration(value):
    verify(set(value) >= {"cpu_s", "wall_s"}, "timing fields")
    result = {k: float(value[k]) for k in ("cpu_s", "wall_s")}
    verify(all(np.isfinite(v) and v >= 0 for v in result.values()), "nonfinite timing")
    return result


def sum_times(values):
    return {k: float(sum(t[k] for t in values)) for k in ("cpu_s", "wall_s")}


def difference_times(total, part):
    return {k: total[k] - part[k] for k in total}


def condition(value):
    s = np.asarray(value["singular"], dtype=np.float64)
    v = np.asarray(value["weakest_direction"], dtype=np.float64)
    verify(
        s.shape == v.shape == (4,)
        and np.isfinite(s).all()
        and np.isfinite(v).all()
        and np.all(s[:-1] >= s[1:])
        and s[-1] >= 0,
        "singular value record",
    )
    rank = int((s > s[0] * 78 * np.finfo(s.dtype).eps).sum())
    verify(
        value["rank"] == rank and np.isclose(np.linalg.norm(v), 1.0, atol=ATOL, rtol=RTOL), "Jacobian condition record"
    )
    if rank == 4:
        close(value["condition"], float(s[0] / s[-1]), "condition ratio")
        std = np.asarray(value["linearized_std"])
        verify(std.shape == (4,) and np.isfinite(std).all() and np.all(std > 0), "linearized uncertainty")
    else:
        verify(value["condition"] is None and value["linearized_std"] is None, "deficient Jacobian")
    return dict(rank=rank, condition=value["condition"])


def solver(entry, row, observations, sigma, limit):
    info = row["diagnostics"]
    history = info["history"]
    q = np.asarray(info["q"])
    verify(
        q.shape == (4,) and np.isfinite(q).all() and np.all(q >= inverse.LOWER) and np.all(q <= inverse.UPPER),
        "fitted multiplier",
    )
    verify(
        info["executions"] == len(history) > 0
        and 0 < info["residual_requests"] <= limit
        and 0 < info["jacobian_requests"] <= info["residual_requests"]
        and len(history) <= info["jacobian_requests"] + info["residual_requests"],
        "solver calls",
    )
    np.testing.assert_array_equal(history[0]["q"], np.ones(4))
    projection, jac = np.asarray(entry["initial_projection"]), np.asarray(entry["initial_jacobian"])
    verify(
        projection.shape == (78,) and jac.shape == (78, 4) and np.isfinite(projection).all() and np.isfinite(jac).all(),
        "initial inverse operands",
    )
    residual = (projection - observations) / sigma
    initial_j = jac / sigma[:, None]
    close(history[0]["cost"], float(residual @ residual / 2), "initial inverse loss")
    close(history[0]["grad_inf"], float(np.max(abs(initial_j.T @ residual))), "initial inverse gradient")
    initial = inverse.condition(initial_j)
    for name in ("singular", "rank", "condition", "linearized_std"):
        close(history[0]["diagnostic"][name], initial[name], f"initial Jacobian {name}")
    # A repeated smallest singular value has no unique singular vector.
    weakest = np.asarray(history[0]["diagnostic"]["weakest_direction"])
    close(float(np.linalg.norm(initial_j @ weakest)), initial["singular"][-1], "initial weakest direction")
    match = None
    for i, item in enumerate(history):
        trial = np.asarray(item["q"])
        verify(
            trial.shape == (4,)
            and np.isfinite(trial).all()
            and np.all(trial >= inverse.LOWER)
            and np.all(trial <= inverse.UPPER)
            and item["cost"] >= 0
            and item["grad_inf"] >= 0
            and np.isfinite([item["cost"], item["grad_inf"]]).all(),
            "solver trial",
        )
        condition(item["diagnostic"])
        if np.array_equal(trial, q):
            match = i
    verify(match is not None, "returned multiplier missing from actual evaluations")
    close(info["cost"], history[match]["cost"], "accepted inverse loss")
    status = info["status"]
    verify(
        type(status) is int
        and status in (-1, 0, 1, 2, 3, 4)
        and np.isfinite(info["optimality"])
        and info["optimality"] >= 0
        and (status != 0 or info["residual_requests"] == limit),
        "solver termination",
    )
    bound = np.asarray(info["at_bound"])
    verify(bound.shape == (4,) and set(bound.tolist()) <= {-1, 0, 1}, "active bound mask")
    lower, upper = q - inverse.LOWER, inverse.UPPER - q
    verify(np.all(lower[bound == -1] < 1e-7) and np.all(upper[bound == 1] < 1e-7), "active bound distance")
    calls = sum_times([duration(item) for item in history])
    close(info["evaluation_cpu_s"], calls["cpu_s"], "actual evaluation CPU time")
    elapsed = duration(info)
    overhead = difference_times(elapsed, calls)
    verify(min(overhead.values()) >= -ATOL, "optimizer timing decomposition")
    return dict(
        status=status,
        message=info["message"],
        optimality=info["optimality"],
        initial_cost=history[0]["cost"],
        final_cost=info["cost"],
        returned_history_index=match,
        last_history_index=len(history) - 1,
        condition_initial=condition(history[0]["diagnostic"]),
        condition_final=condition(history[match]["diagnostic"]),
        at_bound=bound.tolist(),
        lower_distance=lower.tolist(),
        upper_distance=upper.tolist(),
        residual_requests=info["residual_requests"],
        jacobian_requests=info["jacobian_requests"],
        executions=info["executions"],
        evaluation=calls,
        optimizer=elapsed,
        optimizer_overhead=overhead,
    )


def evaluate(entry, item, arm, noise, seed, params, baseline, truth, actual, limit):
    verify(
        item["arm"] == arm and item["noise"] == noise and item["seed"] == seed + inverse.HOLDOUTS.index(arm),
        "arm/noise/seed identity",
    )
    expected = np.asarray(ARMS[arm])
    q = np.asarray(item["diagnostics"]["q"])
    np.testing.assert_array_equal(item["expected"], expected)
    np.testing.assert_array_equal(item["physical_parameters"], q * params)
    error = (q / expected - 1) * 100
    np.testing.assert_array_equal(item["relative_error_percent"], error)
    clean = project(truth[:DAYS])
    sigma = inverse.normalize(clean)
    observations = clean + np.random.default_rng(item["seed"]).normal(size=clean.shape) * sigma * noise
    verify(np.shape(item["sigma"]) == np.shape(item["observations"]) == clean.shape == (78,), "observation schema")
    np.testing.assert_allclose(item["sigma"], sigma, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(item["observations"], observations, atol=ATOL, rtol=RTOL)
    base_score = physical(baseline, truth, clean, sigma)
    fitted_score = physical(actual, truth, clean, sigma)
    fitted_noisy, _ = objective(actual, observations, sigma)
    close(item["baseline_physical"], base_score, "baseline physical score")
    close(item["fitted_physical"], fitted_score, "fitted physical score")
    close(item["fitted_physical_noisy_cost"], fitted_noisy, "noisy physical replay loss")
    # Recompute optimizer diagnostics against the exact solver inputs recorded
    # rather than the independently projected clean truth's roundoff.
    opt = solver(entry, item, np.asarray(item["observations"]), np.asarray(item["sigma"]), limit)
    b, f = base_score["objective"], fitted_score["objective"]
    return dict(
        expected=expected.tolist(),
        q=q.tolist(),
        physical_parameters=item["physical_parameters"],
        relative_parameter_error=error.tolist(),
        baseline=base_score,
        fitted=fitted_score,
        fitted_noisy_cost=fitted_noisy,
        delta=f - b,
        relative_delta_percent=None if b == 0 else (f - b) / b * 100,
        loss_ratio=None if b == 0 else f / b,
        improvement=direction(b, f),
        solver=opt,
        replay=duration(item["replay_cost"]),
        archive=item["archive"],
        reference=item["reference"],
    )


def direction(before, after):
    if np.isclose(before, after, atol=ATOL, rtol=RTOL):
        return "same"
    return "improved" if after < before else "degraded"


def named_summary(rows, value):
    usable = [(r, value(r)) for r in rows]
    usable = [(r, v) for r, v in usable if v is not None]
    if not usable:
        return dict(n=0, missing=len(rows), median=None, p90=None, p95=None, worst_absolute=None)
    x = np.array([v for _, v in usable], dtype=float)
    verify(np.isfinite(x).all(), "nonfinite statistic")
    worst = int(np.argmax(abs(x)))
    r, v = usable[worst]
    return dict(
        n=len(x),
        missing=len(rows) - len(x),
        mean=float(x.mean()),
        median=float(np.median(x)),
        p90=float(np.percentile(x, 90)),
        p95=float(np.percentile(x, 95)),
        min=float(x.min()),
        max=float(x.max()),
        worst_absolute=dict(site=r["site"], tag=r["tag"], value=float(v)),
    )


def count_directions(pairs):
    counts = Counter(direction(a, b) for a, b in pairs)
    return {k: counts[k] for k in ("improved", "same", "degraded")}


def summarize(rows):
    successes = [r for r in rows if r["status"] == "ok"]
    admitted = [r for r in rows if r["status"] != "physical_unavailable"]
    sites = {r["site"] for r in admitted}
    counts = Counter(r["status"] for r in rows)
    result = dict(
        scheduled_sites=len({r["site"] for r in rows}),
        admitted_sites=len(sites),
        physical_unavailable_sites=len({r["site"] for r in rows if r["status"] == "physical_unavailable"}),
        expected=len(admitted),
        attempted=counts["ok"] + counts["failed"],
        successful=counts["ok"],
        failed=counts["failed"],
        missing=counts["missing"],
        complete_sites=sum(all(r["status"] == "ok" for r in admitted if r["site"] == site) for site in sites),
        improvement=count_directions((r["baseline"]["objective"], r["fitted"]["objective"]) for r in successes),
    )
    result["objective"] = {
        "baseline": named_summary(successes, lambda r: r["baseline"]["objective"]),
        "fitted": named_summary(successes, lambda r: r["fitted"]["objective"]),
        "delta": named_summary(successes, lambda r: r["delta"]),
        "relative_delta_percent": named_summary(successes, lambda r: r["relative_delta_percent"]),
        "loss_ratio": named_summary(successes, lambda r: r["loss_ratio"]),
    }
    holdout = {}
    for field in OBS:

        def percent(r, key):
            return r[key]["later"]["metrics"][field]["percent"]

        def rmse(r, key):
            return r[key]["later"]["metrics"][field]["daily_rmse"]

        holdout[field] = dict(
            baseline_percent=named_summary(successes, lambda r: percent(r, "baseline")),
            fitted_percent=named_summary(successes, lambda r: percent(r, "fitted")),
            baseline_abs_percent=named_summary(
                successes, lambda r: None if percent(r, "baseline") is None else abs(percent(r, "baseline"))
            ),
            fitted_abs_percent=named_summary(
                successes, lambda r: None if percent(r, "fitted") is None else abs(percent(r, "fitted"))
            ),
            baseline_daily_rmse=named_summary(successes, lambda r: rmse(r, "baseline")),
            fitted_daily_rmse=named_summary(successes, lambda r: rmse(r, "fitted")),
            abs_percent_improvement=count_directions(
                (abs(percent(r, "baseline")), abs(percent(r, "fitted")))
                for r in successes
                if percent(r, "baseline") is not None and percent(r, "fitted") is not None
            ),
            daily_rmse_improvement=count_directions((rmse(r, "baseline"), rmse(r, "fitted")) for r in successes),
        )
    result["holdout"] = holdout
    parameters = {}
    for i, name in enumerate(PARAMS):
        parameters[name] = dict(
            signed_error_percent=named_summary(successes, lambda r: r["relative_parameter_error"][i]),
            abs_error_percent=named_summary(successes, lambda r: abs(r["relative_parameter_error"][i])),
            lower_active=sum(r["solver"]["at_bound"][i] == -1 for r in successes),
            upper_active=sum(r["solver"]["at_bound"][i] == 1 for r in successes),
            lower_near=int(
                sum(
                    r["solver"]["lower_distance"][i] <= NEAR_BOUND_FRACTION * (inverse.UPPER[i] - inverse.LOWER[i])
                    for r in successes
                )
            ),
            upper_near=int(
                sum(
                    r["solver"]["upper_distance"][i] <= NEAR_BOUND_FRACTION * (inverse.UPPER[i] - inverse.LOWER[i])
                    for r in successes
                )
            ),
            lower_distance=named_summary(successes, lambda r: r["solver"]["lower_distance"][i]),
            upper_distance=named_summary(successes, lambda r: r["solver"]["upper_distance"][i]),
        )
    result["parameters"] = parameters
    result["any_active_bound"] = sum(any(r["solver"]["at_bound"]) for r in successes)
    result["any_near_bound"] = int(
        sum(
            np.any(
                np.minimum(r["solver"]["lower_distance"], r["solver"]["upper_distance"])
                <= NEAR_BOUND_FRACTION * (inverse.UPPER - inverse.LOWER)
            )
            for r in successes
        )
    )
    result["max_parameter_abs_error_percent"] = named_summary(
        successes, lambda r: max(abs(x) for x in r["relative_parameter_error"])
    )
    result["solver"] = dict(
        positive_termination=sum(r["solver"]["status"] > 0 for r in successes),
        budget_exhausted=sum(r["solver"]["status"] == 0 for r in successes),
        other=sum(r["solver"]["status"] < 0 for r in successes),
        status=dict(Counter(str(r["solver"]["status"]) for r in successes)),
        initial_rank_deficient=sum(r["solver"]["condition_initial"]["rank"] < 4 for r in successes),
        final_rank_deficient=sum(r["solver"]["condition_final"]["rank"] < 4 for r in successes),
        initial_condition=named_summary(successes, lambda r: r["solver"]["condition_initial"]["condition"]),
        final_condition=named_summary(successes, lambda r: r["solver"]["condition_final"]["condition"]),
        initial_cost=named_summary(successes, lambda r: r["solver"]["initial_cost"]),
        final_cost=named_summary(successes, lambda r: r["solver"]["final_cost"]),
        optimality=named_summary(successes, lambda r: r["solver"]["optimality"]),
        actual_calls=named_summary(successes, lambda r: r["solver"]["executions"]),
        residual_requests=named_summary(successes, lambda r: r["solver"]["residual_requests"]),
        jacobian_requests=named_summary(successes, lambda r: r["solver"]["jacobian_requests"]),
        total_actual_calls=sum(r["solver"]["executions"] for r in successes),
        total_residual_requests=sum(r["solver"]["residual_requests"] for r in successes),
        total_jacobian_requests=sum(r["solver"]["jacobian_requests"] for r in successes),
    )
    result["cost"] = {
        key: sum_times([r["solver"][key] for r in successes])
        for key in ("evaluation", "optimizer", "optimizer_overhead")
    }
    result["cost"]["replay"] = sum_times([r["replay"] for r in successes])
    # Site-median statistics keep sites equal even if some have fewer successful experiments.
    equal_site = []
    names = ("fit", "delta", "max_parameter", "GPP", "NPP", "AGB", "BGB")
    for site in sorted(sites):
        available = [r for r in successes if r["site"] == site]
        row = dict(site=site, tag="site_median", **dict.fromkeys(names))
        if available:
            for k, extract in (
                ("fit", lambda r: r["fitted"]["objective"]),
                ("delta", lambda r: r["delta"]),
                ("max_parameter", lambda r: max(abs(x) for x in r["relative_parameter_error"])),
            ):
                row[k] = float(np.median([extract(r) for r in available]))
            for field in ("GPP", "NPP", "AGB", "BGB"):
                pct = [r["fitted"]["later"]["metrics"][field]["percent"] for r in available]
                pct = [abs(p) for p in pct if p is not None]
                row[field] = float(np.median(pct)) if pct else None
        equal_site.append(row)
    result["equal_site_medians"] = {k: named_summary(equal_site, lambda r: r[k]) for k in names}
    return result


def groups(rows, contract):
    return dict(
        all=summarize(rows),
        noise={f"noise{noise:g}": summarize([r for r in rows if r["noise"] == noise]) for noise in contract["noise"]},
        arm={name: summarize([r for r in rows if r["arm"] == name]) for name in contract["arms"]},
        combination={tag: summarize([r for r in rows if r["tag"] == tag]) for tag in contract["tags"]},
    )


def site_timing(entry):
    timings = {}
    prepare = entry.get("model_prepare", {})
    for name, build in (
        ("weather", prepare.get("weather_build")),
        ("inverse", prepare.get("inverse_build")),
        ("replay", entry.get("replay_build")),
    ):
        if build is not None:
            verify(type(build["reused"]) is bool, "compiled cache record")
            timings[name + "_cache_reused"] = build["reused"]
            if not build["reused"]:
                timings[name + "_lower"] = duration(build["lower"])
                timings[name + "_compile"] = duration(build["compile"])
    for name, value in (
        ("weather_encode", prepare.get("weather")),
        ("initial_JVP", entry.get("first_call")),
        ("physical_baseline", entry.get("initial_physical_cost")),
    ):
        if value is not None:
            timings[name] = duration(value)
    return timings


def peak_bytes(proc):
    info = proc.memory_info()
    return getattr(info, "peak_wset", info.rss)


def run(args):
    t, c = perf_counter(), process_time()
    verify(shared_inverse.available_virtual() > 5 * 2**30, "need 5 GiB available system commit")
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    record, contract, root, receipt, adapter = contract_for(args)
    outcomes, site_times = [], {}
    for scheduled in contract["roster"]["rows"]:
        verify(peak_bytes(proc) < MEMORY_LIMIT, "statistics memory budget")
        site = scheduled["site"]
        entry = record["sites"].get(site, {})
        site_times[site] = site_timing(entry)
        actual_rows = entry.get("results", {})
        verify(set(actual_rows) <= set(contract["tags"]), "unregistered experiment")
        inputs, baseline, truths = None, None, {}
        for arm in contract["arms"]:
            for noise in contract["noise"]:
                tag = f"{arm}-noise{noise:g}"
                result = dict(site=site, tag=tag, arm=arm, noise=noise)
                row = actual_rows.get(tag)
                if scheduled["status"] != "admitted":
                    verify(not actual_rows, "physical-unavailable site has experiment results")
                    result.update(
                        status="physical_unavailable",
                        reason=scheduled.get("reason"),
                        physical_status=scheduled["status"],
                    )
                elif row is None:
                    result.update(status="missing", reason=entry.get("reason"), site_status=entry.get("status"))
                elif row["status"] == "failed":
                    result.update(
                        status="failed",
                        reason=row["reason"],
                        site_status=entry["status"],
                        unverified_replay=(args.run / site / f"{tag}.npz").exists(),
                    )
                else:
                    verify(row["status"] == "ok", "unknown experiment status")
                    if inputs is None:
                        inputs = case_and_labels(root, args.panel, scheduled, entry, record)
                        baseline = reference(inputs, "base", entry["base_reference"])
                    if arm not in truths:
                        truths[arm] = reference(inputs, arm, row["reference"])
                    else:
                        # The same physical truth is shared by both noise realizations.
                        verify(
                            row["reference"]
                            == dict(
                                report=inputs[2],
                                daily=inputs[1]["arms"][arm]["sha"],
                                name=arm,
                                parameters=(inputs[4] * np.asarray(ARMS[arm])).tolist(),
                            ),
                            "repeated label receipt",
                        )
                    replay = read_daily(args.run / site / f"{tag}.npz", row["archive"], inputs[3], replay=True)
                    result.update(
                        status="ok",
                        **evaluate(
                            entry,
                            row,
                            arm,
                            noise,
                            contract["seed"],
                            inputs[4],
                            baseline,
                            truths[arm],
                            replay,
                            contract["limit"],
                        ),
                    )
                outcomes.append(result)
        print(site, entry.get("status"), sum(r["status"] == "ok" for r in outcomes if r["site"] == site), flush=True)
    summary = groups(outcomes, contract)
    by_site = {s: groups([r for r in outcomes if r["site"] == s], contract) for s in site_times}
    prepare_cost = {}
    for name in sorted({k for t in site_times.values() for k in t}):
        values = [t[name] for t in site_times.values() if name in t]
        if name.endswith("_cache_reused"):
            prepare_cost[name] = dict(reused=sum(values), built=len(values) - sum(values), recorded=len(values))
        else:
            prepare_cost[name] = sum_times(values)
            prepare_cost[name]["recorded_sites"] = len(values)
    # The optimizer total already includes its JVP calls. Count it once.
    experiment_cost = summary["all"]["cost"]
    known = sum_times(
        [value for name, value in prepare_cost.items() if not name.endswith("_cache_reused")]
        + [experiment_cost["optimizer"], experiment_cost["replay"]]
    )
    run_total = duration(record)
    peak = peak_bytes(proc)
    verify(peak < MEMORY_LIMIT, "statistics memory budget")
    report = dict(
        contract=contract,
        inverse_run=receipt,
        inverse_run_path=str(args.run.resolve()),
        adapter=adapter,
        source=dict(
            audit=sha(Path(__file__)),
            command=sys.argv,
            python=sys.executable,
            numpy=np.__version__,
            cpu=args.cpu,
            affinity=proc.cpu_affinity(),
        ),
        verified=record["summary"],
        summary=summary,
        by_site=by_site,
        experiments=outcomes,
        timings=dict(
            run=run_total,
            run_peak_mib=record["peak_mib"],
            site_preparation=site_times,
            preparation_totals=prepare_cost,
            experiment_totals=experiment_cost,
            known_components=known,
            run_minus_known=difference_times(run_total, known),
        ),
        audit_cpu_s=process_time() - c,
        audit_wall_s=perf_counter() - t,
        audit_peak_mib=peak / 2**20,
    )
    verify(sha(args.run / "run.json") == receipt, "run changed during audit")
    args.output.mkdir(parents=True, exist_ok=False)
    report_file = args.output / "report.json"
    write(report_file, report)
    peak = peak_bytes(proc)
    verify(peak < MEMORY_LIMIT, "statistics memory budget after serialization")
    report.update(audit_peak_mib=peak / 2**20, audit_cpu_s=process_time() - c, audit_wall_s=perf_counter() - t)
    write(report_file, report)
    print(summary["all"]["improvement"], summary["all"]["solver"]["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("root", "panel", "freeze"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--cpu", type=int, default=18)
    run(parser.parse_args())
