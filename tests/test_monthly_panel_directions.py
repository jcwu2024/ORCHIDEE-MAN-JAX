from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining.panel_directions import ARMS, LINKED, annual_delta, intervene, zero_readback


class Site(NamedTuple):
    arjv: object


def test_direction_plan_changes_only_one_parameter_and_linked_arjv():
    site = Site(np.asarray(2.42, dtype=np.float64))
    params = np.asarray([65.0, 0.004, 0.3, 50.0])
    expected = {
        "resp_minus": (1, 0.85),
        "resp_plus": (1, 1.15),
        "alloc_minus": (2, 0.9),
        "alloc_plus": (2, 1.1),
        "residence_minus": (3, 0.9),
        "residence_plus": (3, 1.1),
        "linked_minus": (0, 0.9),
        "linked_plus": (0, 1.1),
    }
    unchanged, base, receipt = intervene(site, params, "base")
    np.testing.assert_array_equal(base, params)
    assert unchanged.arjv == site.arjv == receipt["arjv"]
    for arm, (axis, multiplier) in expected.items():
        changed, actual, receipt = intervene(site, params, arm)
        multipliers = np.ones(4)
        multipliers[axis] = multiplier
        np.testing.assert_array_equal(actual, params * multipliers)
        np.testing.assert_array_equal(receipt["multipliers"], multipliers)
        np.testing.assert_array_equal(receipt["parameters"], actual)
        want = 100.0 / actual[0] + 0.875 if arm in LINKED else site.arjv
        assert changed.arjv == receipt["arjv"] == want
        assert changed.arjv.dtype == site.arjv.dtype
    assert tuple(ARMS) == ("base", *expected)
    np.testing.assert_array_equal(params, [65.0, 0.004, 0.3, 50.0])
    assert site.arjv == 2.42


def test_zero_readback_retains_absolute_and_discrete_failures():
    base = dict(gpp=np.array([[0.0, 1.0]]), obs=np.ones((1, 6)), active=np.array([[False, True]]), clock=np.array([48]))
    new = {k: v.copy() for k, v in base.items()}
    assert zero_readback(new, base)["exact"]
    new["gpp"][0, 0] = 1e-12
    result = zero_readback(new, base)
    assert result["failed"] == ["zero_gpp_steps"]
    assert result["fields"]["gpp"]["max_abs"] == 1e-12
    new["gpp"][0, 1] += 1e-5
    new["active"][0, 0] = True
    result = zero_readback(new, base)
    assert result["failed"] == ["gpp", "active", "zero_gpp_steps"]
    assert result["fields"]["active"]["mismatches"] == 1


def test_annual_delta_matches_corresponding_source_years():
    base = [
        dict(year=y, days=365, sums={"GPP": 2.0}, endpoint={"AGB": 3.0}, means={"NPP": 4.0}, zero_gpp=3)
        for y in range(1963, 1969)
    ]
    arms = [dict(row, sums={"GPP": 2.5}, endpoint={"AGB": 3.75}, means={"NPP": 4.125}, zero_gpp=1) for row in base]
    result = annual_delta(arms, base)
    assert len(result) == 6 and result[0] == dict(
        year=1963, sums={"GPP": 0.5}, endpoint={"AGB": 0.75}, means={"NPP": 0.125}, zero_gpp=-2
    )
    with pytest.raises(ValueError, match="six annual summaries"):
        annual_delta(arms[:5], base)
