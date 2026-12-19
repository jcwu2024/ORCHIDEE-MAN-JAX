"""Check fixed-horizon annual/period stock and flux accounting and replay gates."""

import numpy as np
import pytest

from research.monthly_coarse_graining import long_shared as assess


def test_period_flux_sum_stock_endpoint_and_zero_day_errors():
    real = np.ones((365, 6))
    predicted = real.copy()
    real[:2, 0] = 0.0
    predicted[0, 0] = 0.0
    predicted[2:4, 0] = 0.0
    predicted[:, 1] = 2.0
    predicted[-1, 2] = 10.0
    predicted[-1, 3] = 20.0
    out = assess.period_summary(real, predicted, 1963, 1963)
    assert out["physical"]["NPP"] == 365.0
    assert out["predicted"]["NPP"] == 730.0
    assert out["error"]["NPP"] == 365.0
    assert out["predicted"]["AGB"] == 10.0 and out["predicted"]["BGB"] == 20.0
    assert out["zero"] == dict(
        physical=2, predicted=3, difference=1, mismatches=3, false_zero=2, missed_zero=1, denominator=365
    )


def test_fixed_period_boundaries_and_annual_rows():
    a = np.arange(7300 * 6, dtype=float).reshape(7300, 6)
    out = assess.summaries(a, a)
    assert out["first6"]["first_year"] == 1963 and out["first6"]["last_year"] == 1968
    assert out["year7_onward"]["first_year"] == 1969 and out["year7_onward"]["last_year"] == 1982
    assert out["last6"]["first_year"] == 1977 and out["last6"]["last_year"] == 1982
    assert len(out["annual"]) == 20 and out["annual"][-1]["predicted"]["AGB"] == a[-1, 2]
    assert out["full"]["error"] == dict.fromkeys(assess.OBS, 0.0)
    with pytest.raises(ValueError, match="admitted physical horizon"):
        assess.summaries(a[:365], a[:365])


def test_prefix_exact_discrete_and_zero_gate_even_if_float_tolerance_passes():
    n = 2190
    reference = dict(obs=np.ones((n, 6)), active=np.ones(n, dtype=np.int64), supplied=np.ones(n, dtype=np.int64))
    reference["obs"][0, 0] = 0.0
    predicted = {k: np.concatenate((x, x), axis=0) for k, x in reference.items()}
    predicted["obs"][0, 0] = 1e-10
    out = assess.prefix_compare(reference, predicted)
    assert out["mismatch"] == 0 and not out["gate_pass"] and not out["pass_all"]
    assert out["gates"]["zero_gpp"]["mismatch"] == 1
    predicted["obs"][0, 0] = 0.0
    assert assess.prefix_compare(reference, predicted)["pass_all"]
