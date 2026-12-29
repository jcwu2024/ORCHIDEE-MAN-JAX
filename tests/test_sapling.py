"""Metadata-only tests; numerical checks run on the remote devices."""

import pytest

from research.monthly_coarse_graining import sapling_plan as plan
from research.monthly_coarse_graining.sapling_probe import parse


def test_clocks_and_roster():
    assert plan.pool.digest(plan.pool.HERE / "SAPLING_PROTOCOL.md") == plan.PROTOCOL
    assert [s.opportunities for s in plan.curriculum()] == [2300] * 3 + [91, 910, 91, 91]
    permutations = set()
    for s in plan.curriculum():
        groups = s.order()
        assert sorted(sum(groups, [])) == sorted(plan.pool.pool())
        assert len(groups[-1]) == 3 and all(len(g) == s.batch for g in groups[:-1])
        if s.phase != "A":
            assert (s.shuffle, groups) == plan.pool.groups(s.phase, s.epoch - 1)
        assert s.shuffle not in permutations
        permutations.add(s.shuffle)
        assert s.step_years * 365 % s.detach_days == 0
    assert plan.sample("F", 3, True) == plan.pool.groups("F")[1][-1]
    assert len(plan.sample("A", 4)) == 4
    assert not set(plan.sample("F", 16)).intersection(plan.d13.data.plan.DEV)


def test_growth_budget():
    for phase in ("A", "F"):
        weights = [plan.strength(phase, year, True) for year in range(1, 51)]
        assert weights == [0, 0, 0, 0, 1] * 10
        assert sum(weights) / 50 == 0.2
        assert not any(plan.strength(phase, y, False) for y in range(1, 51))
    assert plan.strength("J", 2, True) == 0


@pytest.mark.parametrize(
    "bad",
    [
        "--seeds 17 71",
        "--arm wideatt",
        "--years 6",
        "--phase F --growth --years 2",
        "--strict",
        "--mapping vmap --seeds 17 17",
        "--sites 90",
        "--phase A --mapping original",
    ],
)
def test_small_probe_bounds(bad):
    with pytest.raises(SystemExit):
        parse(["demo", "measure", *bad.split()])


def test_passage_and_actual_update_bounds():
    assert parse("pair cycle --phase P --origin random --passage --years 10 --growth --prefetch".split()).repeat == 0
    assert parse("long cycle --phase F --years 50".split()).phase == "F"
    for args in (
        "--phase J --years 1",
        "--phase F --years 5",
        "--phase A --years 50 --sites 8",
        "--phase P --years 5 --passage",
        "--phase A --years 4 --growth",
    ):
        with pytest.raises(SystemExit):
            parse(["fail", "cycle", *args.split()])
