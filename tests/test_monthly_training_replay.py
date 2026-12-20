"""Replay comparisons retain every diagnostic and require exact discrete counters."""

import numpy as np
import pytest

from research.monthly_coarse_graining import training_replay as replay


def row():
    return dict(
        step=73,
        epoch=1,
        loss=1.0,
        norm=0.4,
        update=0.1,
        examples=[dict(key=["site", "base"], loss=1.0, parts=[1.0] * 17, stats=[0.0] * 10)],
    )


def test_absolute_tolerance_and_exact_counts():
    a = row()
    b = row()
    b["examples"][0]["parts"][16] += 1.0e-9
    assert replay.compare_row(a, b, "checked")["pass_all"]
    b["examples"][0]["stats"][9] += 1.0e-9
    r = replay.compare_row(a, b, "checked")
    assert not r["pass_all"] and r["examples"][0]["fields"]["counts"]["mismatch"] == 1
    b["examples"][0]["stats"][9] = 0.0
    b["examples"][0]["parts"][16] += 2.0e-8
    assert not replay.compare_row(a, b, "checked")["pass_all"]


def test_replay_rejects_changed_order_and_missing_example():
    a, b = row(), row()
    b["examples"][0]["key"] = ["other", "base"]
    with pytest.raises(ValueError, match="sample order"):
        replay.compare_row(a, b, "checked")
    b["examples"] = []
    with pytest.raises(ValueError):
        replay.compare_row(a, b, "checked")


def test_tree_comparison_keeps_discrete_and_all_float_leaves():
    a = dict(weights=np.array([1.0, 2.0]), adam=(np.array(1, dtype=np.int32), np.array([0.1, 0.2])))
    b = dict(weights=np.array([1.0, 2.0]), adam=(np.array(2, dtype=np.int32), np.array([0.1, 0.2])))
    check = replay.compare_tree(a, b)
    assert check["leaves"] == 3 and check["count"] == 5 and check["mismatch"] == 1
    assert not check["pass_all"]
    b["weights"] = np.array([1.0, 2.0 + 2e-8])
    assert replay.compare_tree(a, b)["mismatch"] == 2
