"""Post-estimation physical transfer check using previously sealed six-year tables."""

import argparse
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import confirm_inverse, confirm_labels, confirm_protocol, confirm_summary, error_compare, shared_data
from . import daily_inverse as inverse
from . import shared_inverse as shared
from . import shared_transfer as transfer
from .compact_audit import read_json, sha
from .compact_run import OBS, PARAMS
from .compact_score import metrics
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

FIRST_AUDIT = "1f6dad95c604642e5a2db0cd945d604548cb63cc3097345499940cb1ba65cdc0"
# scipy.stats.chi2.ppf(0.95, 78), frozen for both rounds and methods.
THRESHOLD = 99.61692732428385
SIZE = 78
CAL = shared.CALIBRATION_DAYS
CLOCK = confirm_summary.CLOCK
METHODS = ("main", "metric")
SOURCES = (
    "transfer_check",
    "shared_transfer",
    "confirm_summary",
    "error_compare",
    "daily_inverse",
    "compact_score",
    "shared_data",
    "confirm_labels",
    "confirm_protocol",
    "confirm_inverse",
)
MEMORY_LIMIT = 2**30


def vector(value):
    result = np.asarray(value)
    verify(result.shape == (SIZE,) and result.dtype.kind in "fiu", "expected 78 real observations")
    result = result.astype(np.float64, copy=False)
    verify(np.isfinite(result).all(), "nonfinite decision vector")
    return result


def decide(base, candidate, observed, sigma):
    """The fixed deployable check has only four visible observation-space operands."""
    base, candidate, observed, sigma = map(vector, (base, candidate, observed, sigma))
    verify(np.all(sigma > 0), "positive nominal observation scale")

    def squared(values):
        residual = (values - observed) / sigma
        result = float(residual @ residual)
        verify(np.isfinite(result), "nonfinite standardized sum of squares")
        return result

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        b, c = squared(base), squared(candidate)
    above = transfer.direction(THRESHOLD, b) == "degraded"
    lower = transfer.direction(b, c) == "improved"
    return dict(
        accepted=bool(above and lower),
        S_base=b,
        S_candidate=c,
        threshold=THRESHOLD,
        baseline_above_threshold=above,
        candidate_lower=lower,
        reason="base_within_threshold" if not above else "candidate_not_lower" if not lower else "accepted",
    )


def completed(folder, block, group):
    """Require the exact original run referenced by the completed independent audit."""
    digest = block["run"]
    record = read_json(folder / "run.json", digest)
    verify(
        record["complete"] is True and read_json(folder / "complete.json") == dict(run=digest, group=group),
        "completed inverse receipt",
    )
    verify(record["contract"] == block["contract"], "audited inverse contract")
    verify(
        record["physics"] == confirm_protocol.PHYSICS
        and tuple(record["channels"]) == inverse.CHANNELS
        and tuple(record["parameter_names"]) == PARAMS
        and record["runtime"]["backend"] == "cpu"
        and record["runtime"]["x64"] is True,
        "physical inverse identity",
    )
    transfer.close(block["run_time"], transfer.duration(record), "original run time")
    transfer.close(block["run_peak_mib"], record["peak_mib"], "original run peak")
    rows = {(row["site"], row["tag"]): row for row in block["experiments"]}
    verify(len(rows) == len(block["experiments"]), "duplicate audit target")
    return dict(folder=folder, digest=digest, record=record, block=block, rows=rows)


def cohort(args, audit, methods):
    main, metric = (methods[k]["record"] for k in METHODS)
    a, b = main["contract"], metric["contract"]
    verify(
        a["roster"] == b["roster"]
        and a["candidate"] == b["candidate"] == audit["candidate"]
        and a["freeze"] == b["freeze"] == confirm_protocol.FREEZE
        and main["runtime"]["source_sha256"] == metric["runtime"]["source_sha256"],
        "shared physical cohort",
    )
    verify(
        a["candidate"]["fit"]["weights"] == confirm_protocol.WEIGHTS and a["candidate"]["fit"]["step"] == 730,
        "frozen estimator",
    )
    for contract in (a, b):
        verify(
            Path(contract["panel"]).resolve() == args.panel.resolve()
            and contract["days"] == CAL
            and contract["check_days"] == len(CLOCK),
            "panel and calendar identity",
        )
    if args.round == "first":
        arms = inverse.HOLDOUTS
        roster = shared_data.roster(args.panel, "test")
        verify(
            a["group"] == "test"
            and a["roster"] == roster
            and a["arms"] == list(arms)
            and a["noise"] == [0, 1]
            and a["limit"] == b["budget"] == 40
            and a["seed"] == b["seed"]
            and a["fit_path"] == b["fit"]
            and audit["winner"] == b["winner"] == "roots_joint"
            and audit["freeze"] == a["freeze"]
            and b["method"] == "metric"
            and audit["moment"]["run"] == b["metric"] == confirm_protocol.MOMENT,
            "first-round audit and scope",
        )
        verify(main["prior"] is None and tuple(main["obs"]) == OBS, "original primary estimator")
        plan = None
    else:
        arms = confirm_protocol.ARMS
        plan = read_json(args.panel / "selection.json", confirm_inverse.SELECTION)
        inventory, labels = confirm_labels.roster(args.panel)
        roster = dict(group="confirm", rows=list(inventory["sites"].values()))
        verify(audit["source"]["scripts"] == scripts(confirm_summary.SOURCES), "confirmation audit source")
        verify(
            a["group"] == b["group"] == "confirm"
            and a["roster"] == roster
            and a["method"] == "main"
            and b["method"] == "metric"
            and a["winner"] == b["winner"] == "roots_joint"
            and a["selection"] == audit["selection"] == confirm_inverse.SELECTION
            and a["labels"] == audit["labels"] == labels
            and a["inputs"] == inventory["inputs"] == audit["inputs"]
            and a["trials"] == audit["plan"] == plan["trials"]
            and a["protocol"] == plan["protocol"]
            and audit["frozen"] == a["freeze"]
            and audit["metric"] == b["metric"] == confirm_protocol.MOMENT
            and a["prior"] is None
            and b["prior"] == plan["prior"]
            and a["budget"] == b["budget"] == 40,
            "confirmation audit and scope",
        )
        verify(
            {k: v for k, v in a.items() if k not in ("method", "prior", "cpu")}
            == {k: v for k, v in b.items() if k not in ("method", "prior", "cpu")},
            "confirmation operands",
        )
        verify([r["site"] for r in roster["rows"]] == plan["groups"]["confirm"], "confirmation site order")
    tags = shared.expected_tags(arms, (0, 1))
    rows = roster["rows"]
    sites = [r["site"] for r in rows]
    admitted = [r["site"] for r in rows if r["status"] == "admitted"]
    verify(
        len(set(sites)) == len(sites) and a["tags"] == b["tags"] == tags and b["sites"] == admitted,
        "original target denominator",
    )
    if args.round == "first":
        verify(all(methods[k]["block"]["scope"] == admitted for k in METHODS), "first-round admitted scope")
    else:
        verify(
            a["sites"] == admitted
            and audit["physical"]["admitted_sites"] == len(admitted)
            and audit["physical"]["scheduled_sites"] == len(rows),
            "confirmation admitted scope",
        )
    keys = {(site, tag) for site in sites for tag in tags}
    for method in methods.values():
        record, block = method["record"], method["block"]
        verify(set(record["sites"]) <= set(sites) and set(method["rows"]) == keys, "audit/run target roster")
        for site in sites:
            entry = record["sites"].get(site, {})
            verify(set(entry.get("results", {})) <= set(tags), "unregistered original target")
            transfer.close(block["site_times"][site], transfer.site_timing(entry), "site preparation time")
    return rows, arms, plan


def original_target(method, site, tag):
    return method["record"]["sites"].get(site, {}).get("results", {}).get(tag)


def proof(row, arm, params, expected, round_name):
    return dict(
        report=row["report"] if round_name == "first" else row["run"],
        daily=row["arms"][arm],
        name=arm,
        parameters=(params * expected).tolist(),
    )


def site_data(args, methods, row, plan):
    """Read only verified reference arrays; numbers are never supplied as hidden inputs to decide."""
    if args.round == "confirm":
        arrays, origin, params = confirm_summary.site_labels(args.panel, row, plan["trials"][row["site"]])
        return arrays, origin, params
    for method in methods.values():
        record = method["record"]
        entry = record["sites"].get(row["site"], {})
        if not any(r["status"] == "ok" for r in entry.get("results", {}).values()):
            continue
        source = dict(record, contract=dict(record["contract"], group="test"))
        inputs = transfer.case_and_labels(
            Path(methods["main"]["record"]["contract"]["root"]), args.panel, row, dict(entry, first_year=1963), source
        )
        _, meta, _, clock, params = inputs
        np.testing.assert_array_equal(clock, CLOCK)
        arrays = {
            arm: transfer.reference(inputs, arm, proof(row, arm, params, np.asarray(ARMS[arm]), "first"))
            for arm in ("base", *inverse.HOLDOUTS)
        }
        return arrays, meta["origin"], params
    return {}, None, None


def check_origin(entry, row, origin, params, round_name):
    verify(
        origin is not None
        and entry["case"] == origin["case"] == row["case"]
        and entry["initial"] == origin["initial"]
        and entry["weather"] == origin["weather"],
        "inverse site origin",
    )
    np.testing.assert_array_equal(entry["baseline"], params)
    verify(entry["base_reference"] == proof(row, "base", params, np.ones(4), round_name), "physical base receipt")


def cost(item, audited, *, failed=False):
    """Preserve actual optimizer/replay costs. A missing execution has no imputed duration."""
    result = {}
    solver = audited.get("failed_optimizer" if failed else "solver")
    if solver is not None:
        info = item["diagnostics"]
        history = info["history"]
        evaluation = transfer.sum_times([transfer.duration(x) for x in history])
        optimizer = transfer.duration(info)
        verify(
            solver["executions"] == info["executions"] == len(history) and len(history) > 0,
            "audited actual optimizer calls",
        )
        for k in ("residual_requests", "jacobian_requests", "status"):
            verify(solver[k] == info[k], "audit optimizer count/status")
        transfer.close(info["evaluation_cpu_s"], evaluation["cpu_s"], "actual evaluation CPU time")
        transfer.close(solver["evaluation"], evaluation, "audited evaluation time")
        transfer.close(solver["optimizer"], optimizer, "audited optimizer time")
        transfer.close(solver["initial_cost"], history[0]["cost"], "audited initial optimizer objective")
        transfer.close(solver["final_cost"], info["cost"], "audited final optimizer objective")
        result.update(
            optimizer=optimizer,
            evaluation=evaluation,
            actual_calls=info["executions"],
            internal_initial_loss=solver["initial_cost"],
            internal_final_loss=solver["final_cost"],
        )
    elif item is not None and "diagnostics" in item:
        result["unverified_optimizer_calls"] = item["diagnostics"]["executions"]
    if not failed:
        replay = transfer.duration(item["replay_cost"])
        transfer.close(audited["replay"], replay, "actual six-year replay time")
        result["six_year_candidate_replay"] = replay
    elif item is not None and "replay_cost" in item:
        result["unverified_six_year_candidate_replay"] = transfer.duration(item["replay_cost"])
    return result


def scientifically_score(item, audited, base, candidate, truth, params, expected, clean, sigma, decision):
    """Only called after decide. Check the saved original scientific scores before choosing one."""
    q = np.asarray(item["diagnostics"]["q"])
    verify(
        q.shape == (4,) and np.isfinite(q).all() and np.all(q >= inverse.LOWER) and np.all(q <= inverse.UPPER),
        "fitted multipliers",
    )
    error = (q / expected - 1) * 100
    for raw_name, audit_name, actual in (
        ("expected", "expected", expected),
        ("physical_parameters", "physical_parameters", q * params),
        ("relative_error_percent", "relative_parameter_error", error),
    ):
        np.testing.assert_array_equal(item[raw_name], actual)
        np.testing.assert_array_equal(audited[audit_name], actual)
    np.testing.assert_array_equal(audited["q"], q)
    baseline, original = (transfer.physical(x, truth, clean, sigma) for x in (base, candidate))
    for raw_name, audit_name, score in (
        ("baseline_physical", "baseline", baseline),
        ("fitted_physical", "fitted", original),
    ):
        transfer.close(item[raw_name], score, "original three-/six-year physical score")
        transfer.close(audited[audit_name], score, "audited three-/six-year physical score")
    transfer.close(item["fitted_physical_noisy_cost"], decision["S_candidate"] / 2, "original noisy candidate cost")
    transfer.close(audited["fitted_noisy_cost"], decision["S_candidate"] / 2, "audited noisy candidate cost")
    b, f = baseline["objective"], original["objective"]
    before_direction = transfer.direction(b, f)
    transfer.close(audited["delta"], f - b, "audited clean delta")
    if b != 0:
        transfer.close(audited["relative_delta_percent"], (f - b) / b * 100, "audited clean relative delta")
        transfer.close(audited["loss_ratio"], f / b, "audited clean ratio")
    else:
        verify(audited["relative_delta_percent"] is None and audited["loss_ratio"] is None, "zero baseline denominator")
    verify(
        audited["improvement"] == (None if np.array_equal(expected, np.ones(4)) else before_direction),
        "audited clean direction",
    )
    final = original if decision["accepted"] else baseline
    final_q = q if decision["accepted"] else np.ones(4)
    full_base, full_original = metrics(truth, base), metrics(truth, candidate)
    return dict(
        expected=expected.tolist(),
        original_multipliers=q.tolist(),
        selected_multipliers=final_q.tolist(),
        parameters_base=params.tolist(),
        parameters_original=(params * q).tolist(),
        parameters_selected=(params * final_q).tolist(),
        parameter_error_base=((1 / expected - 1) * 100).tolist(),
        parameter_error_original=error.tolist(),
        parameter_error_selected=((final_q / expected - 1) * 100).tolist(),
        baseline=baseline,
        original=original,
        selected=final,
        full_six_year=dict(
            baseline=full_base, original=full_original, selected=full_original if decision["accepted"] else full_base
        ),
        original_improvement=before_direction,
        selected_improvement=transfer.direction(b, final["objective"]),
        rejected_beneficial=not decision["accepted"] and before_direction == "improved",
        blocked_degradation=not decision["accepted"] and before_direction == "degraded",
    )


def target(method, args, row, arm, noise, arrays, origin, params, plan, seed):
    site, tag = row["site"], f"{arm}-noise{noise}"
    audited = method["rows"][site, tag]
    verify(
        all(audited[k] == v for k, v in dict(site=site, tag=tag, arm=arm, noise=noise).items()), "audit target identity"
    )
    item = original_target(method, site, tag)
    entry = method["record"]["sites"].get(site, {})
    status = audited["status"]
    result = dict(site=site, tag=tag, arm=arm, noise=noise, status=status, decision=None)
    if row["status"] != "admitted":
        verify(
            status == "physical_unavailable"
            and item is None
            and not entry.get("results")
            and audited.get("reason") == row["reason"],
            "physical failure denominator",
        )
        result.update(reason=row["reason"], physical_status=row["status"], cost={})
        return result
    if status != "ok":
        if item is None:
            verify(status == "missing", "missing original target")
        else:
            verify(
                status == item["status"] == "failed" and audited["reason"] == item["reason"], "original failed target"
            )
        result.update(reason=audited.get("reason"), cost=cost(item, audited, failed=True))
        return result
    verify(
        item is not None
        and item["status"] == "ok"
        and item["archive"] == audited["archive"]
        and item["reference"] == audited["reference"],
        "successful inverse receipt",
    )
    check_origin(entry, row, origin, params, args.round)
    q = np.asarray(item["diagnostics"]["q"])
    archive = method["folder"] / site / (tag + ".npz")
    if args.round == "first":
        candidate = transfer.read_daily(archive, item["archive"], CLOCK, replay=True)
        expected = np.asarray(ARMS[arm])
    else:
        candidate = confirm_summary.read_daily(
            archive,
            item["archive"],
            replay=dict(physical_parameters=item["physical_parameters"], multipliers=q.tolist()),
        )
        expected = np.asarray(plan["trials"][site]["multipliers"][arm])
    base = arrays["base"]
    decision = decide(
        transfer.project(base[:CAL]), transfer.project(candidate[:CAL]), item["observations"], item["sigma"]
    )
    # Post-decision identity audit and scientific scoring may now inspect the synthetic truth and noise.
    truth = arrays[arm]
    verify(item["reference"] == proof(row, arm, params, expected, args.round), "truth parameter/file receipt")
    if args.round == "first":
        clean, sigma, _ = error_compare.target_inputs(item, arm, noise, seed, truth)
    else:
        clean, sigma, _ = confirm_summary.target_inputs(item, plan["trials"][site], arm, noise, truth)
    result.update(
        decision=decision,
        archive=item["archive"],
        reference=item["reference"],
        base_reference=entry["base_reference"],
        cost=cost(item, audited),
        **scientifically_score(item, audited, base, candidate, truth, params, expected, clean, sigma, decision),
    )
    return result


def known_cost(rows):
    result = {}
    for name in ("optimizer", "evaluation", "six_year_candidate_replay", "unverified_six_year_candidate_replay"):
        values = [r["cost"][name] for r in rows if name in r["cost"]]
        result[name] = dict(recorded=len(values), **transfer.sum_times(values))
    result["actual_optimizer_calls"] = sum(r["cost"].get("actual_calls", 0) for r in rows)
    result["unverified_optimizer_calls"] = sum(r["cost"].get("unverified_optimizer_calls", 0) for r in rows)
    return result


def summary(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    stat = transfer.named_summary
    output = dict(
        planned_targets=len(rows),
        planned_sites=len({r["site"] for r in rows}),
        status=dict(Counter(r["status"] for r in rows)),
        successful=len(ok),
        missing=len(rows) - len(ok),
        accepted=sum(r["decision"]["accepted"] for r in ok),
        rejected=sum(not r["decision"]["accepted"] for r in ok),
        retained_original_parameters=sum(r["selected_multipliers"] == [1.0] * 4 for r in ok),
        decision_reasons=dict(Counter(r["decision"]["reason"] for r in ok)),
        rejected_beneficial=sum(r["rejected_beneficial"] for r in ok),
        blocked_degradation=sum(r["blocked_degradation"] for r in ok),
        cost=known_cost(rows),
        parameters={},
        later={},
        objective={},
    )
    for variant in ("baseline", "original", "selected"):
        output["objective"][variant] = stat(ok, lambda r: r[variant]["objective"])
    for variant in ("original", "selected"):
        output[variant + "_improvement"] = {
            k: sum(r[variant + "_improvement"] == k for r in ok) for k in ("improved", "same", "degraded")
        }
    for i, name in enumerate(PARAMS):
        output["parameters"][name] = {
            variant: stat(ok, lambda r: abs(r["parameter_error_" + variant][i]))
            for variant in ("base", "original", "selected")
        }
    output["maximum_absolute_parameter_error"] = {
        variant: stat(ok, lambda r: max(abs(v) for v in r["parameter_error_" + variant]))
        for variant in ("base", "original", "selected")
    }
    for name in OBS:
        row = {}
        for stat_name in ("abs_percent", "daily_rmse"):

            def value(r, variant):
                field = r[variant]["later"]["metrics"][name]
                if stat_name == "daily_rmse":
                    return field["daily_rmse"]
                return None if field["percent"] is None else abs(field["percent"])

            row[stat_name] = {
                variant: stat(ok, lambda r: value(r, variant)) for variant in ("baseline", "original", "selected")
            }
            for variant in ("original", "selected"):
                pairs = [(value(r, "baseline"), value(r, variant)) for r in ok]
                pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                row[stat_name][variant + "_change"] = dict(n=len(pairs), **transfer.count_directions(pairs))
        output["later"][name] = row
    return output


def groups(rows):
    result = {}
    for group in ("all", "changed", "no_change"):
        subset = [r for r in rows if group == "all" or (r["arm"] == "base") == (group == "no_change")]
        result[group] = dict(
            all=summary(subset), noise={f"noise{n}": summary([r for r in subset if r["noise"] == n]) for n in (0, 1)}
        )
    return result


def paired(main, metric):
    verify(len(main) == len(metric), "paired target count")
    pairs = []
    for a, b in zip(main, metric, strict=True):
        verify(all(a[k] == b[k] for k in ("site", "tag", "arm", "noise")), "paired original target order")
        result = {k: a[k] for k in ("site", "tag", "arm", "noise")}
        for key, r in zip(METHODS, (a, b), strict=True):
            result[key] = dict(
                status=r["status"],
                accepted=None if r["decision"] is None else r["decision"]["accepted"],
                original=None if r["status"] != "ok" else r["original"]["objective"],
                selected=None if r["status"] != "ok" else r["selected"]["objective"],
            )
        pairs.append(result)
    site_rows = {}
    for p in pairs:
        site_rows.setdefault(p["site"], []).append(p)
    stations = {}
    for site, rows in site_rows.items():
        groups_for_site = {}
        for group in ("changed", "no_change"):
            subset = [r for r in rows if (r["arm"] == "base") == (group == "no_change")]
            by_noise = {}
            for noise in (None, 0, 1):
                scheduled = [r for r in subset if noise is None or r["noise"] == noise]
                common = [r for r in scheduled if all(r[k]["status"] == "ok" for k in METHODS)]
                by_noise["all" if noise is None else f"noise{noise}"] = dict(
                    expected=len(scheduled),
                    common=len(common),
                    complete=bool(scheduled) and len(common) == len(scheduled),
                    **{
                        k: {
                            variant: float(np.median([r[k][variant] for r in common])) if common else None
                            for variant in ("original", "selected")
                        }
                        for k in METHODS
                    },
                )
            groups_for_site[group] = by_noise
        stations[site] = groups_for_site
    aggregate = {}
    for group in ("changed", "no_change"):
        aggregate[group] = {}
        for noise in ("all", "noise0", "noise1"):
            station_rows = [
                dict(site=site, tag="station_median", **groups[group][noise])
                for site, groups in stations.items()
                if groups[group][noise]["expected"]
            ]
            complete = [r for r in station_rows if r["complete"]]
            aggregate[group][noise] = dict(
                expected_sites=len(station_rows),
                complete_sites=len(complete),
                partial_sites=sum(0 < r["common"] < r["expected"] for r in station_rows),
                no_common_target_sites=sum(r["common"] == 0 for r in station_rows),
                **{
                    variant: dict(
                        main=transfer.named_summary(complete, lambda r: r["main"][variant]),
                        metric=transfer.named_summary(complete, lambda r: r["metric"][variant]),
                        difference=transfer.named_summary(
                            complete, lambda r: r["metric"][variant] - r["main"][variant]
                        ),
                        comparison=transfer.count_directions(
                            (r["main"][variant], r["metric"][variant]) for r in complete
                        ),
                    )
                    for variant in ("original", "selected")
                },
            )
    return dict(targets=pairs, stations=stations, equal_site_medians=aggregate)


def run(args):
    start, cpu = perf_counter(), process_time()
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    verify(shared.available_virtual() > 5 * 2**30, "available system commit")
    verify(not args.output.exists(), "output directory already exists")
    audit_hash = FIRST_AUDIT if args.round == "first" else sha(args.audit)
    audit = read_json(args.audit, audit_hash)
    transfer.duration(audit)
    verify(np.isfinite(audit["peak_mib"]) and audit["peak_mib"] > 0, "completed audit resource receipt")
    source = scripts(SOURCES)
    group = "test" if args.round == "first" else "confirm"
    blocks = (
        (audit["primary"], audit["methods"]["metric"])
        if args.round == "first"
        else (audit["main"], audit["metric_estimator"])
    )
    methods = {
        k: completed(folder, block, group)
        for k, folder, block in zip(METHODS, (args.main, args.weighted), blocks, strict=True)
    }
    rows, arms, plan = cohort(args, audit, methods)
    seed = methods["main"]["record"]["contract"].get("seed")
    experiments = {k: [] for k in METHODS}
    for row in rows:
        verify(transfer.peak_bytes(proc) < MEMORY_LIMIT, "statistics memory budget")
        site = row["site"]
        arrays, origin, params = site_data(args, methods, row, plan)
        for arm in arms:
            for noise in (0, 1):
                tag = f"{arm}-noise{noise}"
                raw = [original_target(methods[k], site, tag) for k in METHODS]
                if all(r is not None and "observations" in r for r in raw):
                    verify(raw[0]["reference"] == raw[1]["reference"], "paired original reference")
                    for key in ("seed", "sigma", "observations"):
                        np.testing.assert_array_equal(raw[0][key], raw[1][key])
                for k in METHODS:
                    experiments[k].append(target(methods[k], args, row, arm, noise, arrays, origin, params, plan, seed))
        print(site, row["status"], flush=True)
    result = dict(
        round=args.round,
        audit=audit_hash,
        original_audit=str(args.audit.resolve()),
        panel=str(args.panel.resolve()),
        threshold=THRESHOLD,
        planned_sites=len(rows),
        source=dict(
            scripts=source,
            command=sys.argv,
            python=sys.executable,
            numpy=np.__version__,
            affinity=proc.cpu_affinity(),
        ),
        methods={},
        paired=paired(*(experiments[k] for k in METHODS)),
    )
    for k, m in methods.items():
        record, block = m["record"], m["block"]
        times = block["site_times"]
        transfer.close(block["preparation"], error_compare.preparation_totals(times), "audited original preparation")
        bases = [t["physical_baseline"] for t in times.values() if "physical_baseline" in t]
        result["methods"][k] = dict(
            run=m["digest"],
            original_run=str(m["folder"].resolve()),
            experiments=experiments[k],
            groups=groups(experiments[k]),
            actual_original_cost=dict(
                site_times=times,
                preparation=error_compare.preparation_totals(times),
                six_year_baseline_replay=dict(recorded_sites=len(bases), **transfer.sum_times(bases)),
                all_targets=known_cost(experiments[k]),
                run=transfer.duration(record),
            ),
        )
        verify(sha(m["folder"] / "run.json") == m["digest"], "original inverse changed")
    verify(sha(args.audit) == audit_hash and source == scripts(SOURCES), "original audit or source changed")
    verify(transfer.peak_bytes(proc) < MEMORY_LIMIT, "statistics memory budget")
    args.output.mkdir(parents=True, exist_ok=False)
    result.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=transfer.peak_bytes(proc) / 2**20)
    write(args.output / "report.json", result)
    result.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=transfer.peak_bytes(proc) / 2**20)
    verify(transfer.peak_bytes(proc) < MEMORY_LIMIT, "statistics memory budget after serialization")
    write(args.output / "report.json", result)
    write(args.output / "complete.json", dict(report=sha(args.output / "report.json"), round=args.round))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=("first", "confirm"), required=True)
    for name in ("panel", "audit", "main", "weighted", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=18)
    run(parser.parse_args())
