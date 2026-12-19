import numpy as np
import pytest

from research.monthly_coarse_graining.compact_trace import comparison, previous, select, surface_heat_roundoff


def test_trace_comparison_preserves_clock_and_profile_location():
    clock = 1000 + np.arange(1, 97).reshape(2, 48)
    reference = np.ones((2, 48, 3))
    actual = reference.copy()
    actual[1, 0, 2] = 1.1
    result = comparison(actual, reference, clock, "K")
    assert result["nonmatching_frames"] == 1
    assert result["nonmatching_elements"] == 1
    assert result["worst"] == dict(day=2, half_hour=1, istp=1049, zero_based_subindex=[2], actual=1.1, reference=1.0)
    assert not result["passed"]
    with pytest.raises(ValueError, match="shape"):
        comparison(actual[..., 0], reference, clock, "K")


def test_gate_comparison_uses_exact_values_and_finite_arrays():
    reference = np.zeros((2, 48))
    clock = np.arange(96).reshape(2, 48)
    actual = reference.copy()
    actual[0, 0] = 1e-20
    assert comparison(actual, reference, clock, "1")["passed"]
    assert not comparison(actual, reference, clock, "boolean", discrete=True)["passed"]
    actual[0, 1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        comparison(actual, reference, clock, "1")


def test_trace_inlet_shift_crosses_day_without_reference_reset():
    after = np.arange(96 * 2).reshape(2, 48, 2)
    result = previous(np.array([-2, -1]), after)
    np.testing.assert_array_equal(result[0, 0], [-2, -1])
    np.testing.assert_array_equal(result[1, 0], after[0, -1])
    np.testing.assert_array_equal(result[1, -1], after[1, -2])
    native = {"ptn": np.arange(96 * 4 * 14).reshape(2, 48, 4, 14)}
    np.testing.assert_array_equal(select(native, "ptn", (slice(None), 13)), native["ptn"][..., 13])


def test_surface_heat_roundoff_follows_native_product():
    clock = np.arange(96).reshape(2, 48)
    cap = np.full(clock.shape, 10000.0)
    old = np.full(clock.shape, 300.0)
    new = np.full(clock.shape, 300.00001)
    actual_new = new + 1e-11
    reference = cap * (new - old)
    actual = cap * (actual_new - old)
    report = surface_heat_roundoff(cap, old, actual_new, actual, cap, old, new, reference, clock)
    assert len(report["generic_tolerance_exceptions"]) == 96
    assert report["all_frames_within_operand_bound"]
    assert report["maximum_source_formula_residual_compact_J_m2"] == 0.0
