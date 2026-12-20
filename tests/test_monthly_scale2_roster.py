import numpy as np
import pytest

from research.monthly_coarse_graining import scale2_roster as roster


def test_half_hour_amount_and_noleap_month_climatology():
    data = {
        "temp_air": np.full((2190, 48), 290.0, dtype=np.float64),
        "precip_rain": np.ones((2190, 48), dtype=np.float64),
        "swdown": np.full((2190, 48), 100.0, dtype=np.float64),
    }
    np.testing.assert_allclose(roster.climate(data), [290.0, 0.0, 17520.0, 0.0, 100.0], rtol=0, atol=1e-12)
    data["precip_rain"][:] = 0
    with pytest.raises(ValueError, match="annual rain"):
        roster.climate(data)


def test_greedy_max_min_and_deterministic_order():
    features = {k: np.full(5, v) for k, v in [("d", 3.0), ("c", 2.0), ("b", 1.0), ("a", 0.0)]}
    order, distance, mean, std, z = roster.rank(features, ["a"], 2)
    assert order == ["d", "b"]
    assert distance["d"] > distance["b"]
    assert len(z) == 4
    np.testing.assert_array_equal(mean, np.full(5, 1.5))
    np.testing.assert_allclose(std, np.full(5, np.sqrt(1.25)))
    assert roster.rank(dict(reversed(tuple(features.items()))), ["a"], 2)[0] == order
