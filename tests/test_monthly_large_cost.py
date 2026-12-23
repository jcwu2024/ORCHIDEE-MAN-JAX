"""Small analytic checks of the timing harness. Actual ecological checks run separately."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import large_check as checks
from research.monthly_coarse_graining import large_cost as cost
from research.monthly_coarse_graining.bridge_origin_data import Case
from research.monthly_coarse_graining.daily_fit import Sample
from research.monthly_coarse_graining.teacher50_data import Example


def test_prefix_preserves_start_and_cuts_all_targets():
    from collections import namedtuple

    days = namedtuple("Days", "end_clock new_year")(48 * np.arange(1, 1096), np.arange(1095) % 365 == 0)
    case = Case(None, None, np.ones(4), np.ones(21), days)
    x = np.arange(1095)
    sample = Sample(np.arange(47), x, x, x, {"state": x}, x, x)
    row = Example(case, np.ones(4), sample, x[:, None])
    short = checks.prefix(row, 2)
    assert short.case.seed is row.case.seed and short.sample.initial is sample.initial
    assert all(len(v) == 730 for v in jax.tree.leaves((short.obs, short.sample[1:], short.case.days)))
    assert short.case.days.end_clock[-1] == 35040 and short.case.days.new_year.sum() == 2
    with pytest.raises(ValueError):
        checks.prefix(row, 4)


@pytest.mark.parametrize("kind,n", [("conditional", 10), ("joint", 15)])
def test_actual_ad_and_optimizer_wrapper(monkeypatch, kind, n):
    def loss(p, norm, x):
        value = jnp.sum((p["w"] * x - norm) ** 2)
        return value, (jnp.repeat(value, n), jnp.zeros(2))

    monkeypatch.setattr(checks, "objective", lambda stage: loss)
    with jax.enable_x64():
        p = {"w": jnp.arange(3, dtype=jnp.float64)}
        args = p, jnp.ones(3), (jnp.arange(3, dtype=jnp.float64),), kind
        captures = []
        diagnostic = checks.compare(*args, capture=lambda *q: captures.append(q))
        assert len(captures) == 1 and diagnostic["grad_norm"] > 0
        assert min(f["relative_error"] for f in diagnostic["fd"]) < 1e-8
        record = {}
        checks.train_probe(*args, record)
        assert len(record["history"]) == 4 and record["median_wall_s"] > 0
        assert record["history"][-1]["loss"] < record["history"][0]["loss"]
        np.testing.assert_array_equal(p["w"], np.arange(3.0))


def test_cost_case_identity():
    assert cost.SITE == "021.0-111.0" and cost.SEED == 43
    assert cost.store.origin.verified(cost.bulk.HERE / "LARGE_COST_PROTOCOL.md", cost.PROTOCOL)
    assert tuple(cost.COUNTS.values()) == (34512, 75504, 261424, 343424)
