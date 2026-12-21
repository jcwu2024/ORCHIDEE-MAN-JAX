"""The B5 summary respects completeness and the additional replacement gates."""

import copy

import pytest

from research.monthly_coarse_graining import bridge_fit_summary as fit


def metrics(value):
    return {m: dict.fromkeys(fit.registered(m), value) for m in fit.METRICS}


def pair_result(a, b):
    header = dict(objective="both", aggregation="seed", seed=43, backend="strict")
    counts = [{m: dict.fromkeys(side[m], 1) for m in fit.METRICS} for side in (a, b)]
    return header, fit.pair_rows(header, a, b, counts)[2]


def base_counts(common=7, before=2, after=2):
    return [
        dict(
            band="all7",
            truth="base",
            method="own",
            common=common,
            before_wrong_move=before,
            after_wrong_move=after,
        )
    ]


def test_endpoint_mae_and_original_parameter_moves_are_additional_gates():
    a, b = metrics(1.0), metrics(0.9)
    header, result = pair_result(a, b)
    assert fit.gate(header, result, base_counts())["full_eligible"]
    assert not fit.gate(header, result, base_counts(after=3))["full_eligible"]
    assert not fit.gate(header, result, base_counts(common=6))["base_move_eligible"]

    b["AGB"] = metrics(1.01)["AGB"]
    header, result = pair_result(a, b)
    gate = fit.gate(header, result, base_counts())
    assert gate["dev_eligible"] and gate["time_eligible"]
    assert not gate["AGB_mae_nonincrease"] and gate["BGB_mae_nonincrease"]
    assert not gate["full_eligible"]


def test_missing_site_never_passes_endpoint_condition():
    a, b = metrics(1.0), metrics(0.9)
    del b["BGB"][fit.MAIN[0]]
    header, result = pair_result(a, b)
    row = fit.gate(header, result, base_counts())
    assert row["time_eligible"]
    assert not row["BGB_complete"] and not row["endpoints_eligible"]


def test_two_seed_means_require_both_values_and_keep_partial_availability():
    case43 = (metrics(2.0), metrics(3.0))
    case71 = (metrics(4.0), metrics(5.0))
    site = fit.MAIN[0]
    del case71[1]["T"][site]
    sides, counts = fit.average_metrics({43: case43, 71: case71})
    assert sides[0]["T"][site] == 3.0
    assert site not in sides[1]["T"] and counts[1]["T"][site] == 1
    header = dict(objective="both", aggregation="two_seed_site_mean", seed=None, backend="strict")
    pairs, stations, _ = fit.pair_rows(header, *sides, counts)
    row = next(r for r in stations if r["metric"] == "T" and r["site"] == site)
    assert row["status"] == "reference_only"
    assert row["before_seed_count"] == 2 and row["after_seed_count"] == 1
    t = next(r for r in pairs if r["metric"] == "T")
    assert t["n"] == 7 and t["expected"] == 8 and t["delta_mean"] == 1


def test_factorial_interaction_requires_all_four_conditions_and_both_seeds():
    histories = {
        obj: {s: {b: (metrics(5), metrics(v)) for b in fit.BACKENDS} for s in fit.SEEDS}
        for obj, v in (("water", 4), ("humidity", 3), ("both", 1))
    }
    site = fit.MAIN[0]
    del histories["humidity"][71]["strict"][1]["T"][site]
    rows = fit.interaction_rows(histories)
    x = next(
        r
        for r in rows
        if (r["aggregation"], r["backend"], r["metric"], r["site"]) == ("two_seed_site_mean", "strict", "T", site)
    )
    assert x["n"] == 1 and x["interaction"] is None
    means = fit.interaction_means(rows)
    g = next(r for r in means if (r["aggregation"], r["backend"], r["metric"]) == ("two_seed_site_mean", "strict", "T"))
    assert g["expected"] == 8 and g["n"] == 7 and g["mean"] == -1
    wrong = copy.deepcopy(histories)
    wrong["water"][43]["signed"][0]["D"][fit.DEV[0]] = 6
    with pytest.raises(ValueError, match="different historical"):
        fit.interaction_rows(wrong)


def test_complete_attempts_keep_original_physical_failures():
    rows = []
    for objective in ("historical", "water"):
        for backend in fit.BACKENDS:
            for domain, sites, arms, clock in (
                ("development", fit.DEV, fit.assess.dev.ARMS, 140160),
                ("long", fit.LONG, ("base",), 876000),
            ):
                for site in sites:
                    for arm in arms:
                        failed = site in (fit.assess.DEV_FAILURE, fit.assess.long.OLD_FAILURE)
                        rows.append(
                            dict(
                                objective=objective,
                                backend=backend,
                                domain=domain,
                                site=site,
                                arm=arm,
                                status="physical_failed" if failed else "ok",
                                last_clock="" if failed else str(clock),
                                reason="existing failure" if failed else "",
                            )
                        )
    fit.check_attempts(dict(attempts=rows), ("historical", "water"))
    assert len(rows) == 136
    with pytest.raises(ValueError, match="grid"):
        fit.check_attempts(dict(attempts=rows[:-1]), ("historical", "water"))


def test_single_objective_and_all_cli_selection():
    base = ["--base", "base", "--output", "aggregate"]
    assert fit.options(base).objective == "all"
    assert fit.options(base + ["--objective", "humidity"]).objective == "humidity"
    with pytest.raises(SystemExit):
        fit.options(base + ["--objective", "control"])
