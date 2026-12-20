import numpy as np
import pytest

from research.monthly_coarse_graining import timing_figure as view


def test_onsets_preserve_nondetections_in_denominator():
    a = np.zeros((4, 100))
    a[0, :] = 0.02
    a[1, 40:] = 0.02
    a[2, -1] = 50.0
    days = view.first_hits(a)
    np.testing.assert_array_equal(days, [30, 48, 0, 0])
    y = view.occurrence(days, 100)
    np.testing.assert_array_equal(y[[0, 29, 30, 47, 48, 100]], [0, 0, 25, 25, 50, 50])
    with pytest.raises(ValueError):
        view.occurrence(np.array([-10, 20]), 100)


def test_59_days_are_required_to_confirm_first_possible_event():
    with pytest.raises(ValueError):
        view.first_hits(np.ones((3, 58)))
    np.testing.assert_array_equal(view.first_hits(np.ones((3, 59))), [30, 30, 30])
    np.testing.assert_array_equal(view.first_hits(np.zeros((3, 59))), [0, 0, 0])
