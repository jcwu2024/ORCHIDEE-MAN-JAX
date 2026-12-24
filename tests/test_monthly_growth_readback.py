"""Independent endpoint and lost-site checks on synthetic D4 records."""

import numpy as np
import pytest

from research.monthly_coarse_graining import growth_readback as check


def test_retain_own_1995_and_initial_zero():
    a, b = np.zeros((50, 2)), np.zeros((50, 2))
    a[34, :] = -2, 1
    a[35:, :] = 1, 1
    late = check.direct_metrics(a, b, "late")
    np.testing.assert_array_equal(late["net_growth_abs"], [3, 0])
    np.testing.assert_array_equal(late["mae"], [1, 1])
    a[0] = 10
    np.testing.assert_allclose(check.direct_metrics(a, b, "full")["annual_growth_mae"], [.5, .42])


def test_losing_a_station_blocks_a_mean_win():
    keys = {("dev", "strict", a, s): "ok" for a in ("old", "new") for s in "abc"}
    keys["dev", "strict", "new", "c"] = "failed"
    outcomes = {k: {"late": {"mae": np.array([2, 2]) if k[2] == "old" else np.array([1, 1])}}
                for k, status in keys.items() if status == "ok"}
    row = dict(group="dev", mode="strict", before="old", after="new", panel="paired", paired=2, n=2,
               period="late", metric="mae", lost="c", regained="", stable="False", no_worse="False")
    for pool in check.POOLS:
        for field in ("before", "after", "gain", "min_loo", "max_loo"):
            row[field + "_" + pool] = "2" if field == "before" else "1"
    check.compare([row], keys, outcomes)
    with pytest.raises(ValueError, match="lost site"):
        check.compare([dict(row, lost="")], keys, outcomes)
    with pytest.raises(ValueError, match="unstable"):
        check.compare([dict(row, stable="True")], keys, outcomes)


def test_day_file_pin_and_annual_shape(tmp_path):
    arr = np.zeros((18250, 6))
    arr[:, 2] = np.arange(1, 18251)
    src = tmp_path / "data.npz"
    np.savez(src, obs=arr)
    expected = check.digest(src)
    y = check.locked(src, expected)
    assert y.shape == (50, 2) and y[34, 0] == 12775 and y[-1, 0] == 18250
    np.savez(src, obs=arr[1:])
    with pytest.raises(ValueError):
        check.locked(src, expected)
    with pytest.raises(ValueError, match="outputs"):
        check.locked(src, check.digest(src))
