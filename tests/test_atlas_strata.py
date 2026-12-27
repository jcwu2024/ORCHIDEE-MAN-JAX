import pytest

from research.monthly_coarse_graining import atlas_strata as strata


def test_reweight_and_delete_one_whole_block():
    v = strata.spatial(dict(a=2, b=8, c=-8), dict(a="w", b="w", c="e"))
    assert v["site_mean"] == pytest.approx(2 / 3)
    assert v["block_mean"] == -1.5 and v["improved_blocks"] == 1
    assert v["without"] == dict(w=-8, e=5)
    assert (v["low"], v["high"]) == (-8, 5)
    y = strata.spatial(dict(a=2), dict(a="w"))
    assert y["without"] == {} and y["low"] is y["high"] is None
    with pytest.raises(ValueError, match="matched"):
        strata.spatial(dict(a=1), dict(b=2))


def test_scope_and_denominators():
    p = strata.plan
    assert len(strata.profile(p.TRAIN)["blocks"]) == 73
    assert len(strata.profile(p.DEV)["blocks"]) == 10
    assert strata.profile([]) == dict(count=0)
    with pytest.raises(ValueError, match="training or development"):
        strata.profile(list(set(p.ROWS) - set(p.SITES)))
