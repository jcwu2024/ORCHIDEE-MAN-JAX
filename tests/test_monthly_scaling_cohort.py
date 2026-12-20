from copy import deepcopy

import pytest

from research.monthly_coarse_graining import scaling_cohort as sets


def stations():
    core = [
        dict(
            site=f"c{i}",
            block=[i, 0],
            status="admitted",
            rank=i,
            small_subset="A" if i <= 10 else "B" if i <= 20 else "",
        )
        for i in range(1, 30)
    ]
    extra = [dict(site=f"e{i}", block=[i, 0], status="admitted", rank=i) for i in range(1, 17)]
    return core, extra


def test_nested_sets_preserve_blocks_and_original_order_with_admissions():
    core, extra = stations()
    a = sets.groups(core[::-1], extra[::-1])
    assert a["10A"]["sites"] == a["10B"]["sites"] == 10
    assert not set(a["10A"]["ordered_sites"]) & set(a["10B"]["ordered_sites"])
    assert a["expanded"]["sites"] == 45 and a["expanded"]["trajectories"] == 225
    assert a["expanded"]["blocks"] == 29
    assert a["expanded"]["ordered_sites"][:29] == a["core29"]["ordered_sites"]
    assert a["different_blocks"]["sites"] == a["dense_A"]["sites"] == a["dense_B"]["sites"] == 16
    assert a["dense_A"]["blocks"] == a["dense_B"]["blocks"] == 8
    assert set(a["dense_A"]["ordered_sites"]).isdisjoint(a["dense_B"]["ordered_sites"])
    assert a["dense_A"]["ordered_sites"][:2] == ["c1", "e1"]


def test_failure_preserved_only_successful_pairs_in_equal_count_sets():
    core, extra = stations()
    extra[1]["status"] = "physical_failed"
    a = sets.groups(core, extra)
    assert a["different_blocks"]["sites"] == a["dense_B"]["sites"] == 14
    assert a["expanded"]["sites"] == 44 and "e2" not in a["expanded"]["ordered_sites"]
    extra.append(dict(site="e17", block=[2, 0], rank=17, status="admitted"))
    b = sets.groups(core, extra)
    assert b["different_blocks"]["sites"] == 16
    assert b["dense_B"]["ordered_sites"][-2:] == ["c2", "e17"]
    assert sets.groups(core, [])["expanded"] == b["core29"]


def test_reject_new_block_unfinished_and_collisions():
    core, extra = stations()
    for change in ({"block": [55, 0]}, {"status": "pending"}, {"site": "c1"}):
        other = deepcopy(extra)
        other[0].update(change)
        with pytest.raises(ValueError):
            sets.groups(core, other)
