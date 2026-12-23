"""D1 saved-output readback: retain failures, original denominators and calendar split."""

from collections import defaultdict

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_origin_figure as figure
from research.monthly_coarse_graining import bridge_origin_report as report


def test_parameter_choice_denominators_and_missing_attempt():
    tables = defaultdict(list)
    for k, site in enumerate(report.data.SITES):
        obs = {arm: np.full((2190, 6), 10.0 + i) for i, arm in enumerate(report.NAMES)}
        forecast = obs.copy()
        if k == 1:
            del forecast["mixed_hi"]
        report.diagnose(tables, "cold", "strict", site, obs, forecast)
    assert len(tables["choices"]) == 9
    assert report.decision(tables["choices"])["own"] == dict(
        base_judged=2, false_moves=0, changed_judged=4, correct=4, future_better=4, future_worse=0
    )
    assert all(r["D"] is None for r in tables["choices"][3:6])
    with pytest.raises(ValueError, match="denominator"):
        report.decision(tables["choices"][:-1])


def test_calendar_pairing_shows_drift_and_no_signed_fill():
    tables = defaultdict(list)
    for site in report.data.SITES:
        refs = {"cold": dict(obs=np.full((50 * 365, 6), 8.0)), "warm": dict(obs=np.full((48 * 365, 6), 10.0))}
        report.yearly(tables, "physical", "control", site, "cold", refs["cold"]["obs"])
        for group in report.data.START:
            cold = refs["cold"]["obs"].copy()
            cold[: 25 * 365] += 5.0
            cold[25 * 365 :, 2:4] += 2.0 if group == "cold" else -1.0
            obs = {"cold": cold, "warm": refs["warm"]["obs"].copy()}
            report.pair(tables, group, "signed", site, obs, refs)
            if group == "cold" and site == report.data.SITES[2]:
                del obs["cold"]
            report.pair(tables, group, "strict", site, obs, refs)
    rows = figure.extract(tables["annual"], tables["scores"])
    assert len(rows) == 300
    assert rows[24][-2:] == (5.0, 5.0)
    assert rows[25][-2:] == (-1.0, 2.0)
    assert rows[-1][-2:] == (-1.0, None)
    r = next(r for r in tables["gaps"] if r["first"] == 1986 and r["variable"] == "AGB" and r["group"] == "cold")
    assert r["abs_model_gap"] == 0 and r["abs_physics_gap"] == r["abs_excess_gap"] == 2
    with pytest.raises(ValueError, match="incomplete"):
        figure.extract(tables["annual"][1:], tables["scores"])


def test_failure_receipt_is_not_replaced(tmp_path):
    ev = report.ev
    site = report.data.SITES[0]
    row = dict(site=site, mode="strict", origin="cold", years=50, arm="base", status="failed", error="invalid")
    row["parameters"] = [ev.t.locked(site)["params"][k] for k in ev.compact_run.PARAMS]
    key = ev.name(site, "strict", "cold", 50, "base")
    assert report.audit.result(tmp_path, row, key) is None
    (tmp_path / (key + ".npz")).write_bytes(b"")
    with pytest.raises(ValueError, match="filled"):
        report.audit.result(tmp_path, row, key)
