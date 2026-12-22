"""Test B23 paired weather, scheduled exposure, and controls without any external data."""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_enrich_control as control
from research.monthly_coarse_graining import bridge_enrich_fit as fit

BAD = (ValueError, AssertionError)


def roster(seed):
    sites = [f"s{i}" for i in range(58)]
    years = {s: 24 if i < 8 else 6 for i, s in enumerate(sites)}
    tasks = fit.pair.obj.schedule(years, seed)
    groups = dict(fit=sites[20:], diagnostic=sites[:20], long=sites[:8])
    rows = {
        s: dict(
            site=s,
            status="admitted",
            role="fit",
            group="fit",
            zero_control=True,
            arms={"1.2": dict.fromkeys(fit.SLOTS, "sha")},
        )
        if i >= 20
        else dict(role="diagnostic")
        for i, s in enumerate(sites)
    }
    return tasks, years, groups, rows


@pytest.mark.parametrize("seed", [43, 71])
def test_shift_two_of_four_independent_of_shuffle(seed):
    tasks, years, groups, rows = roster(seed)
    shifts, extra = fit.exposure(tasks, years, groups, rows)
    assert list(extra) == groups["fit"]
    assert sum(f == 1.2 for e, s, f in shifts) == 76
    assert sum(5 * years[s] for e, s, f in shifts) == 9840
    for (e, s, f), (epoch, keys) in zip(shifts, tasks, strict=True):
        assert e == epoch and keys == [(s, k) for k in fit.SLOTS]
        assert f == (1.2 if s in extra and (groups["fit"].index(s) + e) % 2 == 1 else 1.0)
    controls = control.comparisons(tasks, dict(years=years, rotated_sites=list(extra)))
    for i in range(5):
        assert controls[f"step_{i + 1}"] == (i + 1, tasks[i][1][0][0], 1.0)
    assert {years[s] for _, s, f in controls.values() if f == 1.0} == {6, 24}
    assert controls["high"] == (0, groups["fit"][0], 1.2)


def test_failure_does_not_collapse_the_station_ordinal():
    tasks, years, groups, rows = roster(43)
    original, _ = fit.exposure(tasks, years, groups, rows)
    rows["s21"]["status"] = "physical_failed"
    shifts, extra = fit.exposure(tasks, years, groups, rows)
    assert len(extra) == 37
    assert shifts == [(e, s, 1.0 if s == "s21" else f) for e, s, f in original]
    rows["s20"]["zero_control"] = False
    with pytest.raises(BAD):
        fit.exposure(tasks, years, groups, rows)
    for s in groups["fit"][:9]:
        rows[s]["status"] = "physical_failed"
    with pytest.raises(BAD):
        fit.exposure(tasks, years, groups, rows)


def test_ineligible_or_intermediate_condition_never_reaches_labels():
    source = SimpleNamespace(years={"a": 6, "b": 6, "c": 24}, extra={"a": 1, "c": 1}, cpu=1, kernels={})
    for s, f in (("a", 1.1), ("a", True), ("b", 1.2), ("c", 1.2)):
        with pytest.raises(BAD):
            fit.Exposure(source, s, f)


def operands():
    air = namedtuple("Air", "ccanopy qair")
    days = namedtuple("Days", "met air new_year end_clock")
    n = 2190
    met = np.ones((n, 48, 12))
    cc = np.repeat(np.arange(318.0, 324.0), 365 * 48).reshape(n, 48)
    q = np.full_like(cc, 0.014)
    forcing = days(met, air(cc, q), np.arange(n) % 365 == 0, 35040 + 48 * np.arange(1, n + 1))
    return SimpleNamespace(days=forcing, params=np.array([30.0, 0.5, 0.25, 30.0]), state=1, site=2)


def test_five_arms_share_new_forcing_and_labels(monkeypatch):
    case = operands()
    _, _, _, records = roster(71)
    code = "s20"
    expect = case.days.air.ccanopy * 1.2
    source = SimpleNamespace(
        root=None,
        years={code: 6},
        extra={code: records[code]},
        cpu=1,
        kernels={},
        dataset=SimpleNamespace(case=lambda s, n: case),
    )
    seen = []

    def load(root, row, c, factor, arm):
        assert c is case and row["site"] == code and factor == 1.2
        seen.append(arm)
        return c.params * np.asarray(fit.shared_data.ARMS[arm]), {
            "clock": c.days.end_clock,
            "obs": np.full((2190, 6), float(len(seen))),
            "carbon.valid": np.ones(2190, bool),
            "carbon.balance": np.zeros(2190),
        }

    def sample(site, state, days, z):
        np.testing.assert_array_equal(days.air.ccanopy, expect)
        assert days.met is case.days.met and days.air.qair is case.days.air.qair
        return SimpleNamespace(weather=days.air.ccanopy[..., None], target=1, moisture=2, roots=3)

    def station(view, p, norm, s, mode):
        items = [view.get(s, arm) for arm in fit.SLOTS]
        assert mode == "joint" and [i[-1].obs[0, 0] for i in items] == [1, 2, 3, 4, 5]
        return {"examples": [{"key": [s, k]} for k in fit.SLOTS], "epoch": 1}, None, None

    monkeypatch.setattr(fit.teacher, "read", load)
    monkeypatch.setattr(fit.shared_data.fit, "sample", sample)
    monkeypatch.setattr(fit.pair.Source, "station", station)
    row, _, _ = fit.Exposure(source, code, 1.2).evaluate(None, None)
    assert tuple(seen) == fit.SLOTS
    assert not np.array_equal(case.days.air.ccanopy, expect)
    fit.check_concentration(row, (1, code, 1.2), source.years)
    with pytest.raises(BAD):
        fit.check_concentration(row, (1, code, 1.0), source.years)
    row["co2"]["actual"][2] += 0.001
    with pytest.raises(BAD):
        fit.check_concentration(row, (1, code, 1.2), source.years)


def test_frozen_control_ignores_timings_only():
    from copy import deepcopy

    row = dict.fromkeys(control.ROW, 1.0)
    row.update(
        step=1,
        epoch=1,
        examples=[dict(dict.fromkeys(control.SAMPLE, 2.0), stats=[1.0] * 9, key=["s", arm]) for arm in fit.SLOTS],
    )
    other = deepcopy(row)
    other["wall_s"] = 99.0
    assert control.history_error(other, row) == 0.0
    other["examples"][1]["stats"][4] += 1e-10
    with pytest.raises(BAD):
        control.history_error(other, row)
    other = deepcopy(row)
    other["norm"] += 1e-6
    with pytest.raises(BAD):
        control.history_error(other, row)
