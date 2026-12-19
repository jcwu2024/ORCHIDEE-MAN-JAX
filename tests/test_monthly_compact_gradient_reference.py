import numpy as np
import pytest

from research.monthly_coarse_graining.compact_gradient_reference import compare_decks, comparison
from research.monthly_coarse_graining.compact_local import compare


def test_only_numeric_format_of_four_parameters_can_change():
    ref = b"CONFIG = 1\nVCMAX25__00014 = 6.301E+01\n"
    assert compare_decks(ref, b"CONFIG = 1\nVCMAX25__00014 = 63.01\n") == ["VCMAX25__00014"]
    for candidate in (ref.replace(b"6.301", b"6.302"), ref.replace(b"= 1", b"= 1.00"), ref + b"x=1\n"):
        with pytest.raises(ValueError):
            compare_decks(ref, candidate)


def test_same_means_cannot_hide_daily_mismatches_or_sign_changes():
    y = np.zeros((365, 6))
    g = np.ones((4, 6))
    ref = y.copy()
    ref[0, 0], ref[1, 0] = 0.01, -0.01
    refg = g.copy()
    refg[2, 4] = -1.0
    out = comparison(y, g, ref, refg)
    assert not out["daily_pass"] and not out["close"]
    assert out["changed_sign"] == [[2, 4]]
    assert out["mean_bias"][0] == 0


def test_one_sided_disagreement_retained_even_if_central_slope_matches():
    mask = np.zeros((3, 14))
    report = compare("VCMAX25", 0.01, np.ones(6), (np.ones(6), mask), (np.ones(6), mask), (np.full(6, 1.02), mask))
    assert report["central_gap"]["misses"] == 0
    assert report["lower_gap"]["misses"] == report["upper_gap"]["misses"] == 6
