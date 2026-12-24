import pytest

from research.monthly_coarse_graining import multisoil_budget as budget
from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_roster as roster


def test_two_batches_one_restore_and_headroom():
    raw = cache = budget.GIB
    overhead = budget.WORK + budget.RESERVE
    n = budget.N_RESERVE + 100 * raw
    assert budget.bounds(raw, cache, overhead + 6 * raw - 1, n)["rolling_limit"] == 0
    assert budget.bounds(raw, cache, overhead + 6 * raw, n)["rolling_limit"] == 1
    assert budget.bounds(raw, cache, overhead + 300 * raw, n)["rolling_limit"] == 16
    assert budget.bounds(raw, cache, overhead + 300 * raw, budget.N_RESERVE)["rolling_limit"] == 0
    with pytest.raises(ValueError):
        budget.bounds(raw, 0, overhead, n)


def test_one_cost_proxy_per_soil_and_no_spatial_test_cost():
    rows = [dict(site=site, usda=k) for site, k in common.SITES.items()]
    proposal = roster.load_roster()
    pairs = budget.weighted(rows, proposal)
    assert len(pairs) == 451
    assert all(a["candidate_split"] == "train" and int(a["njsc"]) == b["usda"] for a, b in pairs)
    with pytest.raises(ValueError):
        budget.weighted(rows[:-1], proposal)
    with pytest.raises(ValueError):
        budget.weighted(rows + rows[-1:], proposal)
    with pytest.raises(ValueError):
        budget.stages([])
