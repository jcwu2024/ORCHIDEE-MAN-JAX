import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_control_run as c


def test_projection_requires_identical_old_state():
    f = c.model.FirstState(np.arange(48, dtype=float), np.array(0.4), np.array(0.012), np.arange(11, dtype=float) / 55)
    a = c.b.State(np.ones(32), f.roots)
    state = {
        "column.memory": np.asarray(c.model.pack(f, a)),
        "column.humrel": f.h,
        "column.qsurf": f.q,
        "column.roots": f.roots,
    }
    case = ({}, state, dict(status="ok"))
    projected = c.project(case)
    np.testing.assert_array_equal(projected[1]["column.memory"], f.memory)
    assert len(state["column.memory"]) == c.model.PACKED
    state["column.qsurf"] = np.array(0.015)
    with pytest.raises(AssertionError):
        c.project(case)


def test_tiny_error_still_checks_switches_and_counts():
    x = np.array([1.0e-8])
    y = x + 1.0e-12
    assert c.delta(x, y) < 1.0e-8
    with pytest.raises(AssertionError):
        c.delta(x, y, 1.0e-8)
    with pytest.raises(AssertionError):
        c.delta(np.array([4]), np.array([5]))
    with pytest.raises(ValueError):
        c.delta(x, y + 0.5)
