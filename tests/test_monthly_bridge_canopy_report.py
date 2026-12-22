from itertools import product

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_canopy_report as r


def packet():
    n = r.DAYS
    data = {k: np.zeros(n) for k in r.FIELDS}
    data.update(
        clock=r.CLOCKS.copy(),
        lai=np.ones(n),
        physical_lai=np.ones(n),
        layers=np.full(n, 4),
        physical_layers=np.full(n, 4),
        gpp=np.full(n, 2.0),
        changed_gpp=np.full(n, 1.0),
        physical_gpp=np.ones(n),
        active=np.full(n, 12),
        physical_active=np.full(n, 12),
        changed_active=np.full(n, 12),
        sun=np.full(n, 24),
        h_abs_sum=np.full(n, 1.0),
        q_abs_sum=np.full(n, 2.0),
        vcmax=np.full(n, 40.0),
        physical_vcmax=np.full(n, 41.0),
    )
    return data


def groups_fixture():
    return dict(
        diagnostic=[f"d{i}" for i in range(8)],
        legacy=[r.OLD_FAILURE, *(f"l{i}" for i in range(7))],
        training=[f"t{i}" for i in range(38)],
    )


def test_annual_absolute_errors_do_not_cancel_across_years():
    physical = np.ones(r.DAYS)
    before = physical + np.repeat([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], 365)
    after = physical + np.repeat([0.5, -0.5, 0.5, -0.5, 0.5, -0.5], 365)
    scores = r.score(physical, before, after)
    assert scores["full6"]["before_bias"] == scores["full6"]["after_bias"] == 0.0
    assert scores["full6"]["before_mae"] == 365.0 and scores["full6"]["after_mae"] == 182.5
    assert scores["first3"]["before_daily_mae"] == 1.0 and scores["last3"]["after_daily_mae"] == 0.5
    assert scores["1964"]["before_bias"] == -365.0 and scores["1964"]["after_bias"] == -182.5
    assert scores["full6"]["zero_mae"] is None


def test_alloc_response_uses_full_positive_minus_negative_and_zero_baseline():
    minus, plus = packet(), packet()
    plus["physical_gpp"] += 0.5
    plus["gpp"] += 2.0
    plus["changed_gpp"] += 1.0
    rows = r.arm_scores(dict(alloc_minus=minus, alloc_plus=plus))
    assert set(rows) == {"alloc_response"}
    score = rows["alloc_response"]["full6"]
    assert score["physical_annual_gpp"] == 182.5
    assert score["before_annual_gpp"] == 730.0 and score["after_annual_gpp"] == 365.0
    assert score["before_mae"] == 547.5 and score["after_mae"] == 182.5
    assert score["zero_mae"] == 182.5 and score["zero_daily_mae"] == 0.5


def test_layer_run_light_weight_and_activity_effect_partition():
    data = packet()
    data["layers"][[364, 365, 366]] = 5
    data["lai"][[364, 365, 366]] = 1.1
    data["active_changes"][365] = 2
    data["sun"][0] = 12
    data["h_abs_sum"][0] = 2.0
    r.check_packet(data)
    rows = r.diagnostics(data)
    full = rows["full6"]
    assert full["first_wrong_year"] == 1963 and full["first_wrong_day"] == 365
    assert full["longest_wrong_days"] == 3 and rows["1963"]["longest_wrong_days"] == 1
    assert full["layer_wrong_rate"] == 3 / r.DAYS
    assert full["wrong_layer_before_gpp_share"] == 3 / r.DAYS
    assert full["wrong_layer_after_gpp_share"] is None
    assert full["h_mae"] == pytest.approx((r.DAYS + 1) / (24 * r.DAYS - 12))
    assert full["layer_wrong_no_activity_change_days"] == 2 and full["activity_change_days"] == 1
    assert full["layer_wrong_no_activity_change_direct_gpp"] == -2.0
    assert full["activity_change_direct_gpp"] == -1.0
    assert full["layer_same_no_activity_change_direct_gpp"] == -(r.DAYS - 3)


def test_bad_daily_packet_and_original_strict_failure():
    data = packet()
    data["active_changes"][0] = 1
    data["changed_active"][0] = 15
    with pytest.raises(ValueError, match="activity XOR"):
        r.check_packet(data)
    item = dict(
        status="ok",
        strict_status="failed",
        strict_reason="GPP threshold",
        control_activity=True,
        control_max_abs=0.0,
        control_c3=1e-9,
        control_gs=0.2,
        sha="hash",
    )
    row = r.attempt_row(("joint", 43), "training", "t1", "base", dict(status="ok"), item)
    assert row["strict_status"] == "failed" and row["strict_reason"] == "GPP threshold" and row["status"] == "ok"
    with pytest.raises(ValueError, match="unchanged-C3"):
        r.attempt_row(("joint", 43), "training", "t1", "base", dict(status="ok"), dict(item, control_c3=0.1))


def synthetic_scores(groups):
    scores = {}
    for kind, seed, group, name in product(r.KINDS, r.SEEDS, r.GROUPS, r.TYPES):
        for i, site in enumerate(groups[group]):
            if site == r.OLD_FAILURE:
                continue
            delta = -1.0 if group == "training" and i < 20 and name == "base" else 0.0
            row = dict.fromkeys(r.SCORE_METRICS, 2.0)
            row["after_mae"] = 2.0 + delta
            row["delta_mae"] = delta
            if name == "base":
                row.update(zero_mae=None, zero_daily_mae=None)
            scores[kind, seed, group, site, name] = {period: row.copy() for period in r.PERIODS}
    return scores


def test_same_site_seed_intersection_gate_and_leave_one_out():
    groups = groups_fixture()
    scores = synthetic_scores(groups)
    del scores["joint", 71, "training", "t37", "base"]
    summary, sites, leave = r.summarize(scores, groups)
    row = next(
        x
        for x in summary
        if (x["kind"], x["seed"], x["group"], x["metric"], x["period"])
        == ("joint", "both", "training", "base", "full6")
    )
    assert row["n"] == 37 and row["improved"] == 20 and row["missing"] == "t37"
    legacy = next(
        x
        for x in summary
        if (x["kind"], x["seed"], x["group"], x["metric"], x["period"]) == ("joint", 43, "legacy", "base", "full6")
    )
    assert legacy["planned"] == 8 and legacy["n"] == 7 and legacy["missing"] == r.OLD_FAILURE
    gate, stable = r.gates(summary)
    assert stable == dict(base=True, alloc_response=False, either=True)
    left = next(
        x
        for x in leave
        if (x["kind"], x["seed"], x["group"], x["metric"], x["period"], x["omitted"])
        == ("joint", 43, "training", "base", "full6", "t0")
    )
    assert left["n"] == 37 and left["improved"] == 19 and left["omission_effect"] > 0
    missing = next(
        x
        for x in sites
        if (x["kind"], x["seed"], x["group"], x["metric"], x["period"], x["site"])
        == ("joint", "both", "training", "base", "full6", "t37")
    )
    assert not missing["complete"]
    assert all(x["minimum_improved"] == 20 for x in gate)


def test_strict_summary_keeps_original_upstream_and_no_signed_substitution():
    groups = groups_fixture()
    attempts = []
    for kind, seed, group, arm in product(r.KINDS, r.SEEDS, r.GROUPS, r.ARMS):
        for site in groups[group]:
            upstream = site == r.OLD_FAILURE
            strict = "upstream_failed" if upstream else "failed" if site == "l0" and arm == "base" else "ok"
            attempts.append(
                dict(
                    kind=kind,
                    seed=seed,
                    group=group,
                    arm=arm,
                    site=site,
                    status="upstream_failed" if upstream else "ok",
                    strict_status=strict,
                )
            )
    rows = r.strict_summary(attempts)
    item = next(x for x in rows if (x["kind"], x["seed"], x["group"], x["arm"]) == ("joint", 43, "legacy", "base"))
    assert item["planned"] == 8 and item["upstream_failed"] == 1
    assert item["signed_ok"] == 7 and item["strict_ok"] == 6 and item["strict_failed"] == 1
