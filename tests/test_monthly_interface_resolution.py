"""Synthetic tests for the offline C3 interface comparison."""

import numpy as np
import pytest

from research.monthly_coarse_graining.interface_carbon import treatments
from research.monthly_coarse_graining.interface_resolution import WIDTHS, alternatives, score


def project(w, b, width=12):
    return {key: v for key, _, v in alternatives(w, b, 1e-8, (width,))}


def test_support_and_integral_with_empty_blocks_and_exact_threshold():
    x = np.zeros((2, 48))
    x[0, 1:5] = [0.7, 1e-8, 0.1, 1e-10]
    x[1, 0:2] = [0.8, 0.2]
    variants = project(x, x)
    for name in ("mean", "gated"):
        np.testing.assert_allclose(variants[name].reshape(-1, 12).sum(1), x.reshape(-1, 12).sum(1))
    np.testing.assert_array_equal(variants["gated"] > 1e-8, x > 1e-8)
    np.testing.assert_allclose(variants["gated"][0, :5], [0, 0.4, 1e-8, 0.4, 1e-10])
    np.testing.assert_array_equal(variants["start"][0], 0)
    np.testing.assert_array_equal(variants["start"][1, :12], 0.8)
    np.testing.assert_array_equal(variants["delta"], x)
    assert variants["mean"][0, 0] > 1e-8


def test_block_entry_only_and_physical_limits():
    base = np.tile([0.5, 1, 0, 0.6], 12)[None, :]
    target = np.tile([0.7, 0.2, 0.8, 0.8, 0.3, 0.4, 0.4, 0.5], 6)[None, :]
    result = project(target, base, 4)
    np.testing.assert_allclose(result["delta"][0, :8], [0.7, 1, 0.2, 0.8, 0.3, 0.8, 0, 0.4])
    for value in project(target, base, 1).values():
        np.testing.assert_allclose(value, target)
    with pytest.raises(ValueError, match="width"):
        project(target, base, 7)
    with pytest.raises(ValueError, match="day shape"):
        project(target[:, :-1], base[:, :-1])


def test_response_is_paired_with_its_own_baseline():
    out = score(
        np.array([0.0, 0.5, 1.5]),
        np.array([0.4, 0.0, 1.6]),
        np.array([0.1, 0.3, 1.5]),
        np.array([0.2, 0.2, 1.5]),
    )
    assert out["lost_zero"] == out["added_zero"] == 1
    assert out["opposite"] == 2
    assert out["true_response"] == pytest.approx(out["response"])
    assert out["response_daily_abs"] == pytest.approx(0.8)
    assert out["response_daily_scale"] == pytest.approx(0.5)
    assert out["daily_abs"] == pytest.approx(1.0)


def test_crossed_zero_days_and_other_days_partition_the_discrepancy():
    ref = np.array([0, 1e-9, 1.2, 0.0])
    target = np.array([1e-9, 0, 1.6, 0.0])
    inputs = {(m, n): target for m in ("start", "mean", "gated") for n in WIDTHS}
    inputs["exact", 1] = ref
    outcomes = {(m, n): x for m, n, x in treatments(ref, inputs)}
    fixed = outcomes["repair_days", 12]
    only = outcomes["only_changed_days", 12]
    np.testing.assert_array_equal(fixed, [0, 1e-9, 1.6, 0])
    np.testing.assert_array_equal(only, [1e-9, 0, 1.2, 0])
    np.testing.assert_array_equal(fixed == 0, ref == 0)
    np.testing.assert_allclose((fixed - ref) + (only - ref), target - ref)
    with pytest.raises(ValueError, match="negative reference"):
        list(treatments(-ref, inputs))
