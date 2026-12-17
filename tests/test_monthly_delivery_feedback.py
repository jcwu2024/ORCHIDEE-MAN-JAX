"""Tests for diagnostics on the short delivery run."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining.delivery_capture import digest_state
from research.monthly_coarse_graining.delivery_feedback import periods, variants
from research.monthly_coarse_graining.delivery_observer import Observer


def test_only_archived_pft1_placeholder_can_be_nonfinite():
    data = np.ones((1, 14))
    data[0, 0] = np.nan
    packet = SimpleNamespace(fields_by_component={"diffuco_previous_step_state": {"roughheight_pft": data}})
    original = digest_state(packet)
    data[0, 13] += 0.01
    assert original != digest_state(packet)
    data[0, 13] = np.nan
    with pytest.raises(ValueError):
        digest_state(packet)


def test_observer_rejects_duplicate_and_missing():
    o = Observer()
    o.record(0, dict(gpp=0.0))
    with pytest.raises(ValueError, match="duplicate"):
        o.record(0, dict(gpp=0.0))
    with pytest.raises(ValueError, match="clock"):
        o.finish(1, 48, {"GPP": 0.0})


def test_fixed_water_and_humidity_are_separate_interventions():
    keys = "t2m pb ca temp_growth rain swdown arjv control_salinity control_inudate qair istp".split()
    x = np.arange(96).reshape(2, 48) / 100
    fixed = {key: np.zeros_like(x) for key in keys}
    base = dict(fixed, humrel=x, qsurf=x / 10, vegstress=x / 2)
    changed = dict(base, humrel=1 - x, qsurf=x / 20)
    cases = {name: (w, q) for name, w, q in variants(base, changed)}
    np.testing.assert_array_equal(cases["fixed_water"][0], x)
    np.testing.assert_array_equal(cases["fixed_water"][1], changed["qsurf"])
    np.testing.assert_array_equal(cases["fixed_q"][0], 1 - x)
    np.testing.assert_array_equal(cases["fixed_q"][1], base["qsurf"])
    np.testing.assert_allclose(cases["mean12"][0].mean(1), changed["humrel"].mean(1))
    assert periods("109")[2] == ("Mar", 59, 90)
    with pytest.raises(AssertionError):
        list(variants(base, dict(changed, swdown=x)))
