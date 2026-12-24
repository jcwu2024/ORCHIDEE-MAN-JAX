import pytest

from research.monthly_coarse_graining import growth_tables as t


def test_absolute_stock_and_late_increment_windows_are_distinct():
    rows = {}
    for idx, period in enumerate(t.read.WINDOWS):
        rows[period] = {
            key + "_" + p: (idx, key, p) for key in ("mae", "annual_growth_mae", "net_growth_abs", "ref")
            for p in t.read.POOLS
        }
    result = t.stock(rows)
    assert result["full_BGB"] == rows["full"]["mae_BGB"]
    assert result["annual_AGB"] == rows["late"]["annual_growth_mae_AGB"]
    assert result["net_BGB"] == rows["late"]["net_growth_abs_BGB"]
    assert result["physical_end_AGB"] == rows["end"]["ref_AGB"]
    assert not t.stock(None)
    del rows["early"]
    with pytest.raises(ValueError, match="periods"):
        t.stock(rows)


def test_duplicate_period_is_not_silently_discarded():
    row = dict(group="long", mode="strict", model="m96", period="late")
    with pytest.raises(ValueError, match="duplicate"):
        t.collapse([row, row], "group mode model")
