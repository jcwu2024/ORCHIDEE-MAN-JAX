import numpy as np
import pytest

from research.monthly_coarse_graining import canopy_readback as c


def test_counterfactual_groups_are_disjoint_and_complete():
    single = [c.mask(1 << i) for i in range(3)]
    np.testing.assert_array_equal(np.sum(single, axis=0), np.ones(len(c.tr.FACTORS)))
    assert not any(c.mask(0)) and c.mask(7).all()
    np.testing.assert_array_equal(c.mask(2), c.tr.mask_of(["area"]))


def test_attribution_splits_a_shared_interaction_and_retains_negative_contributions():
    # The two interacting components jointly remove 3. Adding the last component worsens error by 1.
    got = c.decompose([4, 4, 4, 1, 5, 5, 5, 2])
    np.testing.assert_allclose(list(got["reduction"].values()), [1.5, 1.5, -1.0])
    with pytest.raises(ValueError, match="eight"):
        c.decompose([0] * 7)


def test_response_subtracts_shared_prediction_bias_before_norm():
    matrix = np.zeros((8, 72))
    matrix[0] = 0.5
    matrix[1] = 0.25
    gaps = dict(base=matrix, arm=matrix.copy())
    score = dict(
        scale={"GPP": 2}, trajectory={"base": {"GPP": 0.25}, "arm": {"GPP": 0.25}}, response={"arm": {"GPP": 0.0}}
    )
    got = c.scores(gaps, score)
    np.testing.assert_array_equal(got["D_GPP"]["errors"], np.zeros(8))
    assert got["A_GPP"]["errors"][0] == 0.25
    np.testing.assert_array_equal(c.monthly(np.repeat([1.0, 2.0], 365)), np.repeat([1.0, 2.0], 12))
