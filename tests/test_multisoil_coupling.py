import numpy as np
import pytest

from research.monthly_coarse_graining.multisoil_coupling import partition


def test_nonexclusive_explanations_but_disjoint_totals():
    ref = np.zeros((5, 6))
    out = np.zeros_like(ref)
    ref[:, 0] = [0, 3, 0, 2, 1]
    out[:, 0] = [0, 0, 7, 3, 2]
    out[:, 1] = [-2, -1, 0, 3, -4]
    rows = partition(ref, out, np.array([0, 0, 12, 4, 24]), np.array([1, 1, 1, 8, 10]))
    assert len(rows) == 8
    total = rows[0]
    assert total["days"] == 5 and total["zero_disagreements"] == 2 and total["one_root_days"] == 3
    assert total["GPP_gap"] == 6 and total["GPP_absolute_sum"] == 12
    for p in ("supply", "gpp"):
        for k in ("GPP_gap", "NPP_gap", "zero_disagreements", "days", "one_root_days", "GPP_absolute_sum"):
            assert sum(x[k] for x in rows if x["partition"] == p) == total[k]
    lookup = {r["group"]: r for r in rows}
    assert lookup["only_native_zero"]["GPP_gap"] == 7
    assert lookup["only_compact_zero"]["GPP_gap"] == -3
    assert lookup["both_nonzero"]["days"] == 2


def test_empty_group_and_counter():
    ref = np.ones((1, 6))
    rows = partition(ref, ref, np.array([20]), np.array([10]))
    assert rows[-1]["days"] == 0 and rows[-1]["AGB_daily_mae"] == ""
    with pytest.raises(ValueError, match="supply counter"):
        partition(ref, ref, np.array([49]), np.array([1]))
