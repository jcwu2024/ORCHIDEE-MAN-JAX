import numpy as np

from research.monthly_coarse_graining import growth_timing as t


def test_pure_rescaling_is_not_a_phase_shift():
    x = np.maximum(np.arange(50) - 20, 0.0)
    assert t.shift(10 * x, x)["phase"] == "aligned"
    late = np.maximum(np.arange(50) - 25, 0.0)
    assert t.shift(late, x)["phase"] == "later"
    assert t.shift(x, late)["phase"] == "earlier"
    assert t.shift(x, late)["max_shift"] == -5
    assert t.shift(np.zeros_like(x), x)["phase"] == "unresolved"
    assert t.shift(np.arange(50), x)["phase"] == "left_censored"


def test_widened_and_same_sign_differ_from_reversal():
    target = np.arange(1, 51, dtype=float) * 3
    x = t.diagnostic(2 * target, target)
    assert x["offset"] == 105 and x["growth"] == 45 and x["terminal"] == 150
    assert x["same_and_wider"] and x["late_blocks"] == "high" and x["positive_years"] == 15
    prediction = target.copy() + 1
    prediction[35:] -= np.arange(1, 16)
    y = t.diagnostic(prediction, target)
    assert y["widened"] and not y["same_and_wider"] and not y["reinforces"]
    assert y["late_blocks"] == "low" and y["after_founding"] == "mixed"
    assert y["net_bias_to_2010"] == -5
