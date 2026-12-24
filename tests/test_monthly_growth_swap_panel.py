"""Equal-site weights, frozen denominator and single-site omission."""

import numpy as np

from research.monthly_coarse_graining.growth_swap_panel import paired_metric


def test_paired_gain_retains_population_and_single_site_exclusions():
    result = paired_metric(
        ("site-1", "site-2", "site-3"), [[4, 7], [6, 8], [8, 9]], [[2, 7], [7, 7], [5, 11]],
        signed=False, total=4,
    )
    assert result["pairs"] == 3 and result["total"] == 4
    assert result["improved"] == [2, 1] and result["worsened"] == [1, 1] and result["tied"] == [0, 1]
    assert result["both_improved"] == 0
    np.testing.assert_allclose(result["improvement"], [4 / 3, -1 / 3])
    np.testing.assert_allclose(result["loo_min"], [0.5, -1])
    assert result["loo_min_excluded"] == ["site-3", "site-2"]
    np.testing.assert_allclose(result["loo_max"], [2.5, 0.5])
    assert result["loo_max_excluded"] == ["site-2", "site-3"]
