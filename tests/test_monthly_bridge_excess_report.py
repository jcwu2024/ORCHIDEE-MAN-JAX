import numpy as np

from research.monthly_coarse_graining.bridge_excess_report import numpy_predict, pair_row


def test_independent_head_masks_and_direct_amount():
    p = dict(w0=np.zeros((46, 24)), b0=np.zeros(24), w1=np.zeros((24, 2)), b1=np.zeros(2))
    p["w0"][14, 0] = 1
    p["w0"][25, 0] = 1
    p["w1"][0, 1] = 1
    x = np.zeros((2, 46))
    x[1, 14] = 1
    x[1, 25] = 1
    constant = np.log(2) / 2
    np.testing.assert_allclose(numpy_predict(p, x, "weather"), constant)
    canopy = numpy_predict(p, x, "canopy")
    coupled = numpy_predict(p, x, "coupled")
    assert canopy[0] == coupled[0] == constant
    assert constant < canopy[1] < coupled[1]
    np.testing.assert_allclose(numpy_predict(p, x, "physical"), coupled)
    np.testing.assert_allclose(numpy_predict(p, x, "direct"), coupled * 2)


def test_station_paired_comparison_preserves_equal_counts():
    row = pair_row(43, "coupled", "old", "response_mae", [1, 2, 3], [2, 2, 1])
    assert row["sites"] == 3
    assert row["lower"] == row["higher"] == row["equal"] == 1
    assert row["delta"] == 1 / 3
