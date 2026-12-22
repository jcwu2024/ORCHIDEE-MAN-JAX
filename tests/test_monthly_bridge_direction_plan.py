"""B18 disjoint training exposure by stable station-name hashes."""

from hashlib import sha256

import pytest

from research.monthly_coarse_graining import bridge_direction_plan as p


def test_registered_partitions_are_order_independent_and_do_not_consult_results():
    sites = [f"{i:03}.0-109.0" for i in range(58)]
    legacy = sites[5:12]
    a = p.split(sites, sites[:8], legacy)
    b = p.split(sites[::-1], sites[:8][::-1], legacy)
    expected = sorted(sites[12:], key=lambda s: sha256(("ORCHIDEE-MAN-B18-v1/" + s).encode()).hexdigest())
    assert a == b and a["diagnostic"] == expected[:8] and a["fit"] == expected[8:]
    assert len(a["new"]) == 46 and not set(a["fit"]) & set(a["diagnostic"])
    assert p.sha(p.PLAN) == p.PLAN_SHA
    assert tuple(k for k in p.native.ARMS if k not in p.native.LINKED) == p.ARMS


def test_missing_or_different_overlap_does_not_recruit_new_stations():
    sites = list(map(str, range(58)))
    with pytest.raises((ValueError, AssertionError)):
        p.split(sites[:-1], sites[:8], sites[5:12])
    with pytest.raises((ValueError, AssertionError)):
        p.split(sites, sites[:8], sites[6:13])
