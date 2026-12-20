"""Compute block-balanced, arm-balanced training statistics without new forecasts."""

from math import inf

import pytest

from research.monthly_coarse_graining import training_curves as curves


def batches():
    return [
        dict(
            examples=[dict(key=[site, k], years=6, parts=[x] * 5 + [0.2] * 10, loss=x + 0.2) for k in curves.ARMS],
            norm=x,
            cpu_s=x,
        )
        for site, x in (("a", 1), ("b", 2), ("c", 3))
    ]


def reduce(steps):
    return curves.epoch_stats(steps, "abc", {"a", "b"}, {"a": 0, "b": 1, "c": 1})


def test_unequal_block_density_and_equal_arms():
    r = reduce(batches())
    assert (r["examples"], r["clipped"], r["update_cpu_s"], r["blocks"]) == (15, 2, 6.0, 2)
    assert r["block_carbon"] == 1.75 and r["station_carbon"] == 2.0
    assert r["original_carbon"] == 1.5 and r["added_carbon"] == 3
    assert r["block_loss"] == pytest.approx(1.95)
    old = curves.epoch_stats(batches()[:2], "ab", {"a", "b"}, {"a": 0, "b": 1})
    assert old["station_loss"] == old["block_loss"] and old["added_loss"] is None


def test_incomplete_or_altered_inputs():
    for sample in (batches()[1:], batches() * 2):
        with pytest.raises(ValueError):
            reduce(sample)
    for edit in (dict(years=24), dict(parts=[inf] * 15), dict(loss=42), dict(key=["other", "base"])):
        rows = batches()
        rows[0]["examples"][0].update(edit)
        with pytest.raises(ValueError):
            reduce(rows)


def test_catalog_keeps_original_blocks():
    original, blocks = curves.geography()
    assert len(original) == len({blocks[s] for s in original}) == 29
