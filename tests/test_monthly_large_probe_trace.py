"""Tests for the interpretation of day indices, the upper bin edge, and the daylight mask."""

import numpy as np
import pytest

from research.monthly_coarse_graining import large_probe_trace as trace


def test_activity_and_equal_lower_edge_select_a_whole_layer():
    active = np.ones((3, 48), bool)
    active[:, 0] = False
    n = trace.canopy_layers([0.49, 0.5, 1.5], [0, 0.5, 1.5], active)
    assert not n[:, 0].any() and n[:, 1].tolist() == [1, 2, 2]
    with pytest.raises(ValueError, match="alignment"):
        trace.canopy_layers([0.5], [0, 0.5], active)


def test_traced_indices_begin_after_the_empty_day():
    active = np.ones((2, 48), bool)
    active[1, 20:] = False

    def side(lai, loss):
        return dict(
            active=active,
            wet=active,
            root_support=active,
            supplied=active,
            lai=np.array([0.1, lai]),
            obs=np.asarray([[0.0], [0.7], [loss]]),
            loss=loss,
        )

    sides = (side(0.49, 1.0), side(0.5, 2.0), side(0.51, 3.0))
    r = trace.inspect(dict(h=0.1, slope=10.0), np.asarray([0, 0.5, 1.5]), sides)
    assert r["peak_gpp_day"] == 3
    (event,) = r["layer_events"]
    assert event["day"] == 3 and event["gpp"] == [1.0, 2.0, 3.0]
    assert event["layers"] == [1, 2, 2] and event["changed_half_hours"] == 20
    with pytest.raises(AssertionError):
        trace.inspect(dict(h=0.1, slope=3.0), np.asarray([0, 0.5, 1.5]), sides)
