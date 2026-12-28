"""Lightweight, synthetic checks of the separation between research and release gates."""

import io
import tarfile

import numpy as np
import pytest

from research.compact_physics.global_validation import archive, compare, evidence, ledger, oracle, secondary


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
