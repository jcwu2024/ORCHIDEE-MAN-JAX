import numpy as np
import pytest

from research.monthly_coarse_graining import bundle_compare as comparison


def test_bitwise_numeric_comparison_rejects_signed_zero_and_dtype():
    a = {"state": np.array([0.0, 1.0]), "mask": np.array([False])}
    assert comparison.exact(a, a, "test")["values"] == 3
    for wrong in (np.array([-0.0, 1.0]), np.array([0.0, 1.0], dtype=np.float32), np.array([[0.0, 1.0]])):
        with pytest.raises(ValueError, match="test state"):
            comparison.exact(a, dict(a, state=wrong), "test")
    with pytest.raises(ValueError, match="fields"):
        comparison.exact(a, {"state": a["state"]}, "test")
    with pytest.raises(ValueError, match="nan x"):
        b = {"x": np.array(np.nan)}
        comparison.exact(b, b, "nan")


def test_restart_chain_clocks_weights_and_receipts():
    full = dict(
        days=10,
        initial_clock=48,
        last_clock=528,
        offset=0,
        contract={"weights": "A"},
        origin={"site": "B"},
        multipliers=[1.0] * 4,
    )
    head = dict(full, days=3, last_clock=192)
    tail = dict(full, days=7, initial_clock=192, offset=3, previous="head")
    comparison.link(full, head, tail, "head", 10)
    for bad in (
        dict(previous="old"),
        dict(offset=4),
        dict(initial_clock=191),
        dict(contract={"weights": "B"}),
        dict(multipliers=[1.1] * 4),
    ):
        with pytest.raises(ValueError):
            comparison.link(full, head, dict(tail, **bad), "head", 10)
