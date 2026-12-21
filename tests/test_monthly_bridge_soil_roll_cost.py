import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_soil_roll_cost as cost


def test_match_checks_same_inputs_and_orders():
    data = [
        dict(
            mode=m,
            seed=43,
            initial="start",
            parent="p",
            archive="a",
            runtime="cpu",
            source="code",
            protocol="plan",
            pilot="trial",
            learning_rate=0.00025,
            sites=["a"],
            arms=["b"],
            fields=["total"],
            epochs=[dict(epoch=1, length=20, steps=2117, daily_exposures=423400, order="perm")],
        )
        for m in cost.train.roll.MODES
    ]
    cost.matched(data)
    with pytest.raises(ValueError):
        cost.matched(data[1:])
    with pytest.raises(ValueError):
        cost.matched([dict(data[0], initial="other"), *data[1:]])
    data[0]["epochs"][0]["order"] = "changed"
    with pytest.raises(ValueError):
        cost.matched(data)


def test_gradient_percentiles_are_not_averaged_per_batch():
    q = cost.quantiles(np.arange(101.0))
    assert q == dict(grad_median=50.0, grad_p95=95.0, grad_p99=99.0)
    with pytest.raises(ValueError):
        cost.quantiles(np.array([1.0, np.nan]))
