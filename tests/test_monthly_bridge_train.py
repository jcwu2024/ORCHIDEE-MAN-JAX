"""B5 must keep the original carbon guards and verify the added terms."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_train as fit


def example():
    return dict(
        key=["021", "base"],
        years=24,
        parts=[0.3] * 5 + [0.1] * 10 + [0.2, 0.4, 0.5],
        stats=[23.0, 8.2, 14.0, 5.0, 2, 1, 2, 1e-12, 4, 0.4],
        loss=0.48,
    )


def test_original_and_optimized_losses_are_both_checked():
    e = example()
    for mode, total in (("control", 0.4), ("water", 0.43), ("humidity", 0.45), ("both", 0.48)):
        e["loss"] = total
        view = fit.checked_example(e, ("021", "base"), 24, mode)
        assert view["loss"] == 0.4
        assert len(view["stats"]) == 9 and len(view["parts"]) == 15
        assert e["loss"] == total and len(e["parts"]) == 18


@pytest.mark.parametrize("field", ["carbon", "old", "count", "size", "extra", "nonfinite", "total"])
def test_invalid_sample_cannot_reach_an_update(field):
    e = example()
    if field == "carbon":
        e["stats"][7] = 1e-8
    elif field == "old":
        e["stats"][9] = 0.5
        e["loss"] = 0.58
    elif field == "count":
        e["stats"][5] = 3
    elif field == "size":
        e["parts"].pop()
    elif field == "extra":
        e["parts"][-1] = -0.01
    elif field == "nonfinite":
        e["parts"][-2] = np.nan
    else:
        e["loss"] = 0.4
    with pytest.raises(ValueError):
        fit.checked_example(e, ("021", "base"), 24, "both")


def test_batch_loss_cannot_be_replaced_by_the_historical_subtotal():
    e = example()
    c = dict(years={"021": 24}, objective="both")
    row = dict(examples=[e], loss=0.48, cpu_s=1.0, wall_s=1.2)
    task = (1, [("021", "base")])
    assert fit.original_row(row, task, c)["loss"] == 0.4
    row["loss"] = 0.4
    with pytest.raises(ValueError):
        fit.original_row(row, task, c)
