"""Small, synthetic denominator and annual-growth controls for the D10 evaluator."""

import numpy as np
import pytest

from research.monthly_coarse_graining import forge_eval as ev
from research.monthly_coarse_graining import forge_score as scores


def series(slope):
    x = np.zeros((50, 6), dtype=float)
    x[:, :2] = np.arange(1, 51)[:, None] * slope
    return x


def test_zero_start_46_windows_and_late_net():
    r = scores.errors(series(1.0), series(0.5))
    assert r["mae_AGB"] == 12.75
    assert r["end_bias_BGB"] == -25
    assert r["net5_mae_AGB"] == 2.5
    assert r["net5_bias_BGB"] == -2.5
    assert r["late_net_abs_AGB"] == 7.5
    assert r["late_net_bias_BGB"] == -7.5


def test_separate_historical_and_current_denominators():
    names = (*scores.ENDPOINTS, scores.HISTORIC)
    rows = {}
    for s in ("shared", "only_current", "no_reference", "invalid"):
        ref = dict(reason="missing") if s == "no_reference" else dict(annual=series(1))
        models = {}
        for n in names:
            missing = (s == "invalid" and n == "m96-P") or (s == "only_current" and n == scores.HISTORIC)
            result = dict(reason="unsupported") if missing else dict(annual=series(2), negative_days=0, wall=1)
            models[n] = dict.fromkeys(ev.MODES, result)
        rows[s] = dict(soil=2, block=(0, 1), compact=ref, native=ref, models=models)
    groups, files = scores.tables(rows)
    current = groups["D10/compact/signed"]
    assert current["common"] == ["shared", "only_current"]
    assert current["models"]["m96-P"]["paired"] == 2
    assert current["models"]["m96-J"]["success"] == 4
    assert current["reference"] == 3 and current["total"] == 4
    assert groups["history/compact/signed"]["common"] == ["shared"]
    assert len(files["stations"]) == 4 * len(names) * 2 * 2
    for scope in ("F", "probe"):
        with pytest.raises(ValueError):
            ev.home(None, "m96", scope)
