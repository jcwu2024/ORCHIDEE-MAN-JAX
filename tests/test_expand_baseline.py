"""No station files or JAX execution. Exercise checked failure and synthetic annual stocks."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import expand_baseline as base


def test_d6_scope_and_pair_identity():
    scope = {"first": 7, "second": 2, "blocked": 1}.__getitem__
    assert base.selection(["first", "second"], ["first"], scope) == {"first": "pairs-02", "second": "pairs-01"}
    for sites, retries in ((["blocked"], []), (["first"] * 2, []), (["second"], ["first"])):
        with pytest.raises(ValueError):
            base.selection(sites, retries, scope)
    pair = dict(
        passed=True,
        full=True,
        through=2010,
        native_match=True,
        trace_and_regression=True,
        invalid_years=[],
        annual={str(y): dict(passed=True) for y in range(1961, 2011)},
    )
    base.admit(pair)
    for update in (dict(passed=False), dict(through=1995), dict(annual={}), dict(invalid_years=[1997])):
        with pytest.raises(ValueError):
            base.admit({**pair, **update})


def test_window_opening_is_previous_december():
    stocks = np.zeros((50, 2))
    stocks[:35] = (1, 3)
    stocks[35:] = (4, -2)
    errors = base.errors(stocks, np.zeros_like(stocks))
    assert errors["full"]["net_change_abs"] == [4, 2]
    assert errors["early"]["net_change_abs"] == [1, 3]
    assert errors["late"]["net_change_abs"] == [3, 5]
    assert errors["late"]["mae"] == [4, 2]
    assert errors["full"]["end_bias"] == [4, -2]


class Synthetic:
    def forecast(self, case, *, signed):
        call = dict(parameters=case.params.tolist(), signed=signed, days=base.DAYS, initial_clock=0)
        if not signed:
            call.update(
                status="failed",
                phase="checked",
                reason="synthetic rejection",
                last_clock=None,
                first_failure_clock=96,
                first_invalid_carbon_clock=96,
                carbon_valid_prefix_days=1,
            )
            return call, None, None
        obs = np.zeros((base.DAYS, 6))
        obs[1, :2] = -0.125
        obs[364::365, 2:4] = [10, 20]
        call.update(
            status="ok",
            first_day_clock=48,
            last_clock=48 * base.DAYS,
            negative_days=1,
            carbon_valid_prefix_days=base.DAYS,
            closure=dict(npp_gC=0.0),
            terminal=dict(AGB=10.0, BGB=20.0),
        )
        return call, obs, np.zeros((base.DAYS, 1))


def test_failed_strict_has_no_scores_or_arrays(tmp_path):
    row = {}
    case = SimpleNamespace(params=np.ones(4))
    base.evaluate(tmp_path, Synthetic(), case, np.zeros((base.DAYS, 6)), np.ones((50, 2)), row, Synthetic())
    strict, signed = row["modes"].values()
    assert strict["checksum"] is None and "errors_vs_native" not in strict
    assert not (tmp_path / "strict.npz").exists()
    assert signed["errors_vs_native"]["full"]["mae"] == [9, 19]
    with np.load(tmp_path / "signed.npz", allow_pickle=False) as fields:
        assert fields["annual"][0, 2] == fields["obs"][1, 0] == -0.125
        np.testing.assert_array_equal(fields["annual"][0, :2], [10, 20])
    groups = base.summarize({"one": row}, {"one": 2, "two": 2, "other": 7}, ("strict", "signed"))
    old = groups["old_training"]
    assert old["registered"] == ["one", "two"] and old["attempted"] == ["one"]
    assert old["modes"]["strict"]["failures"] == {"one": "synthetic rejection"}
    assert old["modes"]["signed"]["station_means"]["full"]["mae"] == [9, 19]


def test_pins_follow_completed_attempts(tmp_path):
    from research.monthly_coarse_graining.teacher50_store import seal

    def attempt(i):
        folder = tmp_path / f"native-{i:02}"
        folder.mkdir()
        return folder

    old, current = map(attempt, (1, 2))
    attempt(3)
    first = seal(old, dict(through=1965))
    final = seal(current, dict(through=2010))
    assert [(p, h) for p, _, h in base.attempts(tmp_path, "native")] == [(current, final), (old, first)]
