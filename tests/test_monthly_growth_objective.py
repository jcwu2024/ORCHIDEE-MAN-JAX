import numpy as np
import pytest

from research.monthly_coarse_graining import growth_objective as check


def test_fixed_window_does_not_use_incorrect_record_length():
    y = np.zeros((365 * 6, 6))
    np.testing.assert_array_equal(check.direct(y, y), np.zeros(5))
    x = y.copy()
    x[364::365, 2] = .5
    loss = check.direct(x, y)
    np.testing.assert_allclose(loss, [0, 0, 0, .75 / 365, .75])
    with pytest.raises(ValueError, match="window"):
        check.direct(x[365:], y[365:])


def test_unbalanced_parameter_visits_get_one_vote_per_configuration():
    cases = ["base"] + ["a", "b", "c", "d"]*2
    history = []
    for arm in cases:
        loss = int(arm == "base")
        history.append(dict(key=(4, "station", arm), terms=[loss]*5+[0]*10, loss=loss))
    table = check.visits(history)
    assert table["station"] == dict(visit_base=1., visit_alternatives=0., visit_all=.2)
