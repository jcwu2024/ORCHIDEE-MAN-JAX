"""The same station and parameter configuration must occur more than once in the same phase."""

import pytest

from research.monthly_coarse_graining import large_repeats as repeats


def test_matches_are_averaged_within_site_and_singles_do_not_enter():
    records = []

    def add(site, arm, water, carbon):
        records.append(dict(step=len(records) + 1, key=(1, site, arm), terms=[carbon] * 5 + [water] * 10))

    add("a", "base", 8, 40)
    add("b", "base", 2, 20)
    add("c", "base", 900, 900)
    add("a", "vc90", 4, 4)
    add("a", "base", 200, 200)
    add("b", "base", 3, 10)
    add("a", "base", 4, 20)
    add("a", "vc90", 2, 2)
    metrics = {r["measure"]: r for r in repeats.paired_updates(records, "joint")}
    water = metrics["water"]
    assert (water["eligible_sites"], water["paired_sites"], water["paired_arms"]) == (3, 2, 3)
    assert (water["first"], water["last"], water["improved"]) == (4, 3, 1)
    assert (water["loo_min"], water["loo_max"]) == (-3, 1)
    assert metrics["carbon"]["first"] == 21 and metrics["carbon"]["last"] == 10.5
    with pytest.raises(ValueError, match="history"):
        list(repeats.paired_updates(records, "conditional"))
    with pytest.raises(ValueError, match="insufficient"):
        list(repeats.paired_updates(records[:5], "joint"))
