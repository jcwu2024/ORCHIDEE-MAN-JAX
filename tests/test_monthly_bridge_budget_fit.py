"""Small checks of B12 experiment accounting and control invariants."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_budget_fit as run

b = run.b


def measurements(mode):
    values = np.zeros((2, len(b.FIELDS)))
    ix = b.FIELDS.index
    values[:, 1:24] = 1.0
    values[:, ix("penalty")] = [2.0, 3.0]
    values[:, 0] = 1.0 + (values[:, ix("penalty")] / 23 if mode == "penalty" else 0.0)
    values[:, ix("raw_max")] = 1.0
    values[:, ix("raw_mae")] = 0.1
    if mode == "closed":
        values[:, ix("adjustment_mae")] = 0.11
    else:
        values[:, ix("final_max")] = 1.0
        values[:, ix("final_mae")] = 0.1
    values[:, -2] = [1.0, 1.5]
    return values


@pytest.mark.parametrize("mode", b.MODES)
def test_history_normalizes_each_objective_and_preserves_violations(mode):
    y = measurements(mode)
    stats = run.stats(y, mode)
    assert stats["clipped"] == 1 and stats["max_gradient"] == 1.5
    assert stats["worst"]["raw_max"] == 1.0 and stats["worst"]["final_max"] == int(mode != "closed")
    assert stats["total"] == pytest.approx(1.0 + (2.5 / 23 if mode == "penalty" else 0.0))
    y[0, 0] = 24 / 23
    with pytest.raises(AssertionError):
        run.stats(y, mode)
    for k in ("bound_max", "final_max" if mode == "closed" else "adjustment_mae"):
        y = measurements(mode)
        y[0, b.FIELDS.index(k)] = 1.0e-7
        with pytest.raises(ValueError):
            run.stats(y, mode)


def test_scale_and_initialization_roundtrip():
    scale = b.Scale(np.arange(1.0, 12.0), np.arange(1.0, 7.0) * 0.1, np.arange(1.0, 7.0), np.full(11, 0.1), 4.0)
    r = {"seed": 43, "scale": run.encoded(scale)}
    rebuilt = run.scale_of(r)
    for a, q in zip(scale, rebuilt, strict=True):
        np.testing.assert_array_equal(a, q)
    value = run.template(r)
    assert run.fit.fingerprint(value) == run.fit.fingerprint(run.initial(b.day.initialize(43), scale, 43))
    assert int(value[1][1][0].count) == 0
    assert np.all(value[0]["store_input"] == 0.0)
    r["scale"]["node_change"][-1] = 0.0
    with pytest.raises(ValueError):
        run.scale_of(r)


def test_controls_reject_crossing_while_admitting_small_roundoff():
    assert run.control.compare(np.array([1.0]), np.array([1.0 + 1.0e-10])) < 1.0e-8
    with pytest.raises(ValueError):
        run.control.compare(np.array([1.0]), np.array([1.0 + 1.0e-6]))
    with pytest.raises(ValueError):
        run.control.compare(np.array([1.0]), np.array([[1.0]]))
