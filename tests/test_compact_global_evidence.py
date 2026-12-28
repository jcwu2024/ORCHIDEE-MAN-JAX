"""Lightweight, synthetic checks of the separation between research and release gates."""

import csv
import gzip
import io
import tarfile

import numpy as np
import pytest

from research.compact_physics.global_validation import (
    archive,
    budget,
    compare,
    evidence,
    history,
    ledger,
    oracle,
    secondary,
    synthesis,
    visuals,
)


def test_fortran_field_and_trend_both_required():
    ref = np.zeros((50, 4))
    assert oracle.original_score(ref, ref)["passed"]
    trial = ref.copy()
    trial[0, 0] = 1.0e-6
    result = oracle.original_score(trial, ref)
    assert (result["annual"], result["series"], result["passed"]) == (200, 3, False)
    ref[:] = 1.0
    trial = ref.copy()
    trial[-1, -1] += 0.0011
    r = oracle.original_score(trial, ref)
    assert (r["annual"], r["series"], r["first"], r["passed"]) == (199, 4, 2010, False)
    with pytest.raises(ValueError):
        oracle.original_score(ref[:-1], ref)


def test_daily_mean_order_and_first_annual_increment():
    daily = np.zeros((18250, 6))
    daily[0] = [1, 2, 3, 4, 5, 6]
    daily[-1] = [7, 8, 9, 10, 11, 12]
    means = oracle.year_means(daily)
    assert means.shape == (50, 4)
    np.testing.assert_allclose(means[0], np.array([3, 4, 1, 2]) / 365)
    np.testing.assert_allclose(means[-1], np.array([9, 10, 7, 8]) / 365)
    obs = daily.copy()
    obs[364:, 2:4] += [2.0, 3.0]
    obs[12775:, 2:4] -= [1.0, 2.0]
    control = secondary.compare_six(daily, obs)
    assert control["daily"]["first_failed_day"] == 365
    assert control["growth"] == [2.0, 3.0]
    assert control["end"] == [1.0, 1.0] and control["net15"] == [-1.0, -2.0]
    assert control["first_zero_flip"] is None
    # Day 1 of 2004 is 43 * 365 + 1, not a Gregorian date.
    obs[43 * 365, 0] = 1.0e-15
    z = secondary.compare_six(daily, obs)
    assert z["first_zero_flip"] == 43 * 365 + 1
    assert z["year2004"]["zero_mismatch"] == 1


def test_two_sided_daily_gate_and_incomplete_reference():
    ref = np.zeros((365, 6))
    obs = np.zeros((365, 10))
    obs[0, 2] = 1.0e-8
    assert compare.six_fields(ref, obs)["passed"] is True
    obs[1, 0] = -1.0e-15
    q = compare.six_fields(ref, obs)
    assert (q["passed"], q["first_failed_day"], q["over_days"], q["zero_mismatch"]) == (False, 2, 0, 1)
    obs[1, 0] = np.nan
    with pytest.raises(ValueError):
        compare.six_fields(ref, obs)
    with pytest.raises(ValueError):
        compare.six_fields(ref, ref[:-1])
    row = dict(status="completed", match=dict(strict=None, research=None))
    assert ledger.research(row) == "partial_pair"
    assert ledger.scores(dict(status="physical_exit"))["full_strict"] is None


def test_handoff_and_paper_gates_are_independent():
    a = dict(status="completed", paper=dict(passed=True))
    assert ledger.research(a) == "no_current_full"
    a["match"] = dict(
        strict=False, daily_rmse=[0.0, 0.0], cumulative=[0.0, 0.0], research=dict(biomass=True, processes=True)
    )
    assert ledger.research(a) == "D7_only"
    a["match"]["research"]["processes"] = False
    assert ledger.research(a) == "D7_biomass_only"
    a["match"]["research"]["biomass"] = False
    assert ledger.research(a) == "divergence"
    assert ledger.scores(a)["paper_annual"] and not ledger.scores(a)["full_strict"]
    a["match"]["strict"] = True
    a["paper"]["passed"] = False
    assert ledger.research(a) == "strict"
    assert not ledger.scores(a)["paper_annual"] and ledger.scores(a)["full_strict"]


def test_no_point_clock_for_daily_extrema():
    r = dict(
        stop=dict(
            reason="soil_at_or_below_zero", from_k=17521, to_k=17568, year=1962, day=1, details=dict(minimum_K=273.11)
        )
    )
    out = ledger.tail(r, dict(route="new"))
    assert (out["observed"], out["first_step"], out["stop_value"]) == ("day", None, 273.11)
    q = dict(stop=dict(reason="leaf_floor", from_k=17568, to_k=17568, year=1962, day=1, leaf=0.2e-8))
    t = ledger.tail(q, dict(route="new"))
    assert t["first_step"] == 48 and t["leaf_after"] == 0.2e-8
    r["stop"]["year"] = 1961
    with pytest.raises(ValueError):
        ledger.tail(r, dict(route="new"))
    a = ledger.tail(dict(stop=dict(reason="checked_kernel_exit", from_k=17521, to_k=35040)), dict(route="new"))
    assert (a["observed"], a["first_year"], a["first_day"]) == ("segment", 1962, None)


def test_cannot_mark_an_interrupted_or_unverified_trial_as_pass():
    assert ledger.disposition("new", {}, None, None) == "not_started"
    assert ledger.disposition("new", {}, dict(rank=0), None) == "started_no_terminal"
    assert ledger.disposition("new", {}, dict(rank=0), "completed") == "sealed_awaiting_checks"
    with pytest.raises(ValueError):
        ledger.disposition("new", dict(job=ledger.JOB, status="completed"), dict(rank=1), "physical_exit")
    with pytest.raises(ValueError):
        ledger.disposition("forcing_excluded", {}, dict(rank=1), "completed")
    with pytest.raises(ValueError):
        ledger.disposition("reuse", {}, None, None)


def test_interleaved_log_requires_single_owner_and_known_scope():
    queue = ["alpha", "beta"]
    lines = (
        "BEGIN 0 alpha 1 20000 200\nBEGIN 1 beta 1 20000 202\nEND 1 beta physical_exit\nFINISH 1 1 5 queue exhausted\n"
    )
    starts, ended, fin = ledger.watch(lines, queue)
    assert set(starts) == set(queue) and ended == dict(beta="physical_exit") and fin == {1: "queue exhausted"}
    for bad in (
        "BEGIN 0 alpha 4 20000 200",
        "END 0 beta completed",
        "END 2 alpha completed",
        "FINISH 0 2 8 queue exhausted",
        "BEGIN 3 gamma 2 20000 200",
        "END 0 alpha",
        "END 0 alpha unverified",
    ):
        with pytest.raises(ValueError):
            ledger.watch(lines + bad, queue)


def test_tar_member_set_and_single_role():
    def entry(path):
        x = tarfile.TarInfo(path)
        return x

    good = [entry("train/001.0-071.0/" + k) for k in sorted(archive.REQUIRED)]
    assert set(archive.contents(good, "train")) == {"001.0-071.0"}
    for t in (
        [good[0]],
        good + [good[0]],
        good + [entry("train/../../x")],
        good + [entry("dev/003.0-077.0/start.json")],
    ):
        with pytest.raises(ValueError):
            archive.contents(t, "train")
    with pytest.raises(ValueError):
        archive.contents(good, "test")
    fake = tarfile.TarInfo("train/001.0-071.0")
    fake.type = tarfile.SYMTYPE
    with pytest.raises(ValueError):
        archive.contents(good + [fake], "train")


def test_append_only_and_no_unapproved_independent_read(tmp_path):
    target = tmp_path / "receipt"
    assert evidence.write_once(target, b"pinned") == evidence.write_once(target, b"pinned")
    with pytest.raises(ValueError):
        evidence.write_once(target, b"different")
    assert target.read_bytes() == b"pinned"
    with pytest.raises(ValueError):
        secondary.authorised({}, dict(isolation="test", paper={}))
    tab = ledger.table([dict(a="α", b=1), dict(a="β", c=2)])
    assert io.StringIO(tab.decode()).read().splitlines() == ["a\tb\tc", "α\t1\t", "β\t\t2"]


def test_first_failed_field_can_be_a_mask_with_small_residuals():
    r = dict(
        first_daily=dict(day=17, column=1, delta=[1e-19, 1e-9, 0.0, 0.0, 0.0, 0.0], triggered=True),
        first_zero=17,
        daily=dict(first_failed_day=17),
    )
    x = synthesis.first_failure(r)
    assert x == dict(daily_first_largest_field="NPP", daily_first_excess_fields="", daily_first_zero_toggle=True)
    r["first_zero"] = 19
    with pytest.raises(ValueError):
        synthesis.first_failure(r)
    r["first_daily"]["delta"][1] = -1.1e-8
    r["first_daily"]["delta"][2] = 1.02e-8
    assert synthesis.first_failure(r)["daily_first_excess_fields"] == "NPP AGB"


def test_year_panel_keeps_four_sources_separate_and_never_fills_missing_endpoints():
    trial = np.column_stack((np.arange(1, 51), np.arange(1, 51) * -2.0))
    means = np.full((50, 4), 41.0)
    compact = dict(means=means, ends=trial, annual_flux=means * 365)
    paper = ("train", means + 2, np.array([[3.0, 10.0], [5.0, 7.0]]), True)
    old = ("train", means - 9, trial + 1, "older")
    full = dict(means=means * 4, end=trial * 2, flux=means * 365 * 4)

    def tsv(c, o, n):
        panel = synthesis.series("a", "train", c, paper, o, n)
        t = gzip.decompress(synthesis.year_file(panel)).decode()
        return list(csv.DictReader(t.splitlines(), delimiter="\t"))

    r = tsv(compact, old, full)
    assert len(r) == 50 and int(r[-1]["clock"]) == 876000 and int(r[34]["clock"]) == 613200
    assert [float(r[0][x + "_mean_AGB"]) for x in ("paper", "compact", "C108", "full")] == [43, 41, 32, 164]
    assert r[0]["paper_end_AGB"] == r[-2]["paper_growth_BGB"] == ""
    assert [float(r[-1][x + "_end_AGB"]) for x in ("paper", "compact", "C108", "full")] == [5, 50, 51, 100]
    assert [float(r[-1][x + "_growth_BGB"]) for x in ("paper", "compact", "C108", "full")] == [-3, -2, -2, -4]
    assert float(r[0]["compact_growth_BGB"]) == -2 and float(r[4]["compact_rolling5_BGB"]) == -10
    assert float(r[-1]["compact_total_GPP"]) == 41 * 365
    no_reference = tsv({}, None, {})[-1]
    assert not any(v for k, v in no_reference.items() if k.startswith(("full_", "C108_", "compact_")))
    assert float(no_reference["paper_growth_BGB"]) == -3


def test_delta_scan_excludes_establishment_from_adjacent_signs():
    x = np.zeros((50, 2))
    y = x.copy()
    y[:, 0] = 1.0
    y[34, 1] = 5.0
    a = synthesis.delta_scan(y, x)
    np.testing.assert_array_equal(a["annual_flips"], [0, 2])
    np.testing.assert_array_equal(a["net15"], [0, -5])
    np.testing.assert_array_equal(a["peak_inc"], [1, 5])
    np.testing.assert_array_equal(a["net49"], [0, 0])
    np.testing.assert_array_equal(a["year_peak_end"], [1961, 1995])
    assert a["net15_flipped"].tolist() == [False, True]
    with pytest.raises(ValueError):
        synthesis.delta_scan(y[:-1], x)
    assert synthesis.quantiles([]) == {"n": 0}
    assert synthesis.quantiles([1, 4])["p50"] == 2.5
    with pytest.raises(ValueError):
        synthesis.quantiles([np.nan])


def test_provenance_blocks_old_physics_as_current_or_holdout_input():
    p = {"a": dict(isolation="test")}
    assert not history.allowed(p, [dict(site="a", access="physical_audit_only")])
    with pytest.raises(ValueError):
        history.allowed(p, [dict(site="a", access="compare_only")])
    p["a"]["isolation"] = "dev"
    with pytest.raises(ValueError):
        history.allowed(p, [dict(site="a", access="physical_audit_only")])
    p["a"]["paper"] = {}
    with pytest.raises(ValueError):
        history.allowed(p, [dict(site="a", access="compare_only", trajectory="natural", physics="wrong")])


def test_visual_and_scientific_categories_have_distinct_denominators():
    a = dict(status="completed", first_reason="", paper_annual="True", pairs="no_current_full")
    assert visuals.groups(a) == ("ran", "pass", "na")
    assert synthesis.use(dict(a, paper_annual=True)) == "paper_only"
    a.update(paper_annual="False", pairs="strict")
    assert visuals.groups(a) == ("ran", "miss", "strict")
    assert synthesis.use(dict(a, paper_annual=False)) == "paper_disagrees"
    a.update(paper_annual="True", pairs="partial_pair")
    assert visuals.groups(a) == ("ran", "pass", "partial")
    assert synthesis.use(dict(a, paper_annual=True, daily_ok=True, bad_dec=0, bad_phase=1)) == "partial_disagrees"
    a.update(status="physical_exit", first_reason="leaf_floor", paper_annual="")
    with pytest.raises(ValueError):
        visuals.groups(a)
    assert visuals.groups(dict(a, pairs="")) == ("leaf", "na", "na")
    for reason, tag in (("soil_balance", "water"), ("icy_year_boundary", "ice"), ("soil_at_or_below_zero", "soil")):
        assert visuals.groups(dict(a, pairs="", first_reason=reason)) == (tag, "na", "na")


def test_bill_includes_the_idle_tail_when_all_slots_are_reserved():
    q = budget.quote(25, 2.0, 24)
    assert q["equal_waves_core_hours"] == 96 and q["equal_waves_hours"] == 4
    assert q["allocated_core_hours"] == 50 and q["cny"] == 2.5
    assert q["equal_waves_cny"] == pytest.approx(4.80)
    assert budget.quote(0, 1, 24)["cny"] == 0
    for args in ((3, 0, 3), (1, 1, 0), (-1, 2, 2)):
        with pytest.raises(ValueError):
            budget.quote(*args)
