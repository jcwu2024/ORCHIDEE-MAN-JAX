"""Synthetic equality checks for the B12 cost comparison."""

import pytest

from research.monthly_coarse_graining import bridge_budget_cost as cost


def records():
    entries = []
    for mode in cost.b.MODES:
        rows = [
            dict(
                epoch=i,
                length=n,
                steps=len(order),
                order=cost.fit.fit.fingerprint(order),
                daily_exposures=n * order.size * len(cost.b.ARMS),
            )
            for i, (n, order) in enumerate(cost.b.schedule(43), 1)
        ]
        entries.append(
            dict(
                dict.fromkeys(cost.fit.TIED, "equal"),
                mode=mode,
                epochs=rows,
                pilot="pilot",
                fields=[],
                seed=43,
                parameters=16733,
                learning_rate=0.00025,
                physics="teacher",
            )
        )
    return entries


def test_require_matched_start_and_order_across_budget_variants():
    r = records()
    cost.check_group(r)
    for k in ("pilot", "initial", "scale", "seed", "water", "physics"):
        with pytest.raises(ValueError, match="mismatch"):
            cost.check_group([r[0], dict(r[1], **{k: "changed"}), r[2]])
    r[2]["epochs"][6]["order"] = "changed"
    with pytest.raises(ValueError, match="order"):
        cost.check_group(r)


def test_require_all_exposures_even_if_all_matched():
    r = records()
    for inp in r:
        inp["epochs"][0]["daily_exposures"] -= 1
    with pytest.raises(ValueError, match="exposure"):
        cost.check_group(r)
    with pytest.raises(ValueError, match="roster"):
        cost.check_group(r[:2])
