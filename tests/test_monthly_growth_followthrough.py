import numpy as np
import pytest

from research.monthly_coarse_graining import growth_followthrough as track


def test_compensation_can_mask_larger_errors_in_growth():
    baseline = np.tile(np.array([-4., 4.]), (16, 1))
    candidate = baseline.copy()
    candidate[1:] = [1., 2.]
    left, right = (track.components(x) for x in (baseline, candidate))
    np.testing.assert_allclose(right[:5], [[4, 4], [5, 2], [8, 4], [1, 2], [5, 2]])
    rows, joint = track.contrast(left[None], right[None])
    assert joint[0, 3] and not joint[0, 4]
    assert rows[0]["gain_stock"] == 3 and rows[0]["gain_cancellation"] == 8
    assert rows[0]["gain_path"] == -5 and rows[0]["stock_improved_net_worse"] == 1
    assert rows[1]["stock_and_net"] == 0


def test_late_reversal_and_zero_offset():
    e = np.zeros((16, 2))
    e[1:15] = (1, -1)
    x = track.components(e)
    np.testing.assert_allclose(x[:, 0], [0, 14/15, 0, 14/15, 0, 2/15])
    np.testing.assert_allclose(x[:, 0], x[:, 1])
    with pytest.raises(ValueError, match="errors"):
        track.components(e[1:])


def test_process_denominators_for_cross_site():
    keys = {k + "_" + f: 1. for k in ("mae", "persistent") for f in track.FLUX}
    after = dict(keys, persistent_NPP=.5)
    common = np.ones((1, 6), dtype=bool)
    result = track.processes([keys], [after], common, "dev")
    assert len(result) == 8 and sum(r["improved"] for r in result) == 1
    assert sum(r["also_stock_both"] for r in result) == 1
