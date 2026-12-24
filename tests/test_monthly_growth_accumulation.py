import numpy as np
import pytest

from research.monthly_coarse_graining import growth_accumulation as assess


def test_accumulation_uses_the_common_physical_endpoint_and_own_offsets():
    ref = np.full((2, 16, 2), 4.)
    ref[0, 0] = (2, 1)
    ref[1, 0] = (4, 5)
    pred = ref + 7
    pred[:, -1] += [[1, 0], [3, -1]]
    ratio, vals = assess.describe(ref, pred)
    np.testing.assert_allclose(ratio, [5/8, -1/8])
    np.testing.assert_allclose(vals["offset"], 7)
    np.testing.assert_allclose(vals["net"], [[1, 0], [3, 1]])
    a, b = assess.aggregate(vals, np.array([True, True]))
    assert a["net_over_physical"] == 2 and b["net_over_physical"] == .25
    assert assess.aggregate(vals, ratio > .5)[0]["fraction_of_error"] == .25


def test_zero_net_does_not_induce_infinite_ratios():
    x = np.ones((1, 16, 2))
    ratios, values = assess.describe(x, x)
    row = assess.aggregate(values, ratios < .5)[0]
    assert row["net_over_physical"] is None and row["fraction_of_error"] is None
    with pytest.raises(ValueError, match="period"):
        assess.describe(x[:, 1:], x[:, 1:])
