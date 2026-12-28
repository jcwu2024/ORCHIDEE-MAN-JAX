"""Small contract checks. No original driver, target, station state or model run."""

import pytest

from research.compact_physics.supply import protocol


def test_fixed_panel_and_joint_anchors():
    assert len(protocol.EIGHT) == 8
    assert len(protocol.SIX) == 6
    assert len(set(protocol.STATIONS)) == 14
    assert "273.0-103.0" in protocol.SIX
    assert "273.0-101.0" not in protocol.STATIONS
    assert set(protocol.STATIONS) <= protocol.source.roster().keys()
    for s in protocol.EIGHT:
        use, rows = protocol.archived(s)
        assert rows["native"]["receipt"] == use["native"]
        assert len({v["receipt"] for v in rows.values()}) == 4


def test_outside_panel_fails_before_read():
    with pytest.raises(ValueError, match="not in the declared panel"):
        protocol.origin(None, None, "273.0-101.0")


@pytest.mark.parametrize(
    ("old", "main", "method", "expected"),
    [
        ("full_daily", "full_biomass_reference", False, "daily_only"),
        ("full_daily", "full_biomass_reference", True, "research_only"),
        ("full_daily", "isolate_full_outside", True, "isolate"),
        ("pending", "isolate_open_legacy", False, "isolate"),
        ("pending", "needs_full_check", False, "pending"),
        ("pending", "old_reference_only", False, "pending"),
        ("compact_labels", "full_biomass_reference", False, "strict_view"),
    ],
)
def test_joint_advice_keeps_both_gates(old, main, method, expected):
    from research.compact_physics.supply.sample import purpose

    assert purpose(old, main, method) == expected


def test_uptake_caps_and_area_are_distinct_from_dynamic_cover():
    import numpy as np

    from research.compact_physics.supply import water

    h = np.array([0.0, 1e-8, 1.0, 1.0])
    us = np.zeros((4, 11))
    us[:, 1] = h * 0.75
    us[:, 2] = h * 0.25
    area = np.array([1.0, 1.0, 0.5, 0.0])
    v = np.array([0.0, 0.0, 0.125, 0.0])
    q = water.allocation(v, us, h, area)
    np.testing.assert_array_equal(q.sum(1), [0.0, 0.0, 0.25, 0.0])
    with pytest.raises(ValueError, match="non-unit"):
        water.partition(v, q, us, h, area)
    a = np.ones_like(h)
    result = water.partition(v, q / 2, us, h, a, roots=us[:, ::-1], compact=True)
    assert result["disabled"] == 2 and result["root_proxy"]["peak_mm"] > 0
    with pytest.raises(ValueError, match="ledger"):
        water.partition(v, q, us, h, a)


def test_signed_potential_is_not_actual():
    import numpy as np

    from research.compact_physics.supply import water

    a = np.array([-0.0, 0.0, 0.125])
    b = np.array([-0.2, 0.1, 0.25])
    read = water.factors(a, b, np.array([0.0, 0.0, 0.25]), np.array([0.2, 0.2, 0.5]), np.arange(1, 4))
    assert read["negative"] == 1 and read["distinct_at_zero"] == 2
    assert not water.same(a, abs(a))
    assert water.round_trip({"transpot": b, "transpir": a})["raw"] == 48
    with pytest.raises(ValueError, match="different ENERBIL"):
        water.factors(a, b, np.ones(3), np.ones(3), np.arange(1, 4))
