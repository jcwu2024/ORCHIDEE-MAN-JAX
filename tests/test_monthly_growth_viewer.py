import numpy as np
import pytest

from research.monthly_coarse_graining import growth_viewer as view


def test_viewer_requires_full_years_and_correct_stock_columns():
    rows = [dict(year=1961+i, AGB=i, BGB=2*i, ref_AGB=i*3, ref_BGB=i*4) for i in range(50)]
    ref, pred = view.one_series(rows)
    np.testing.assert_array_equal(ref[:, -1], [147, 196])
    np.testing.assert_array_equal(pred[:, -1], [49, 98])
    with pytest.raises(ValueError, match="order"):
        view.one_series(rows[1:])


def test_failed_rows_cannot_contribute_to_an_interactive_average():
    key = dict(group="dev", mode="strict", model="m48", site="failure")
    with pytest.raises(ValueError, match="admission"):
        view.pack([dict(key, status="reference_failed")], [key], [], [], [], ("m48",))
