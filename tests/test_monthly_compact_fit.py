import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.compact_fit import Targets, terms
from research.monthly_coarse_graining.compact_score import metrics, resume


def test_multiyear_loss_separates_stocks_and_annual_flux_signs():
    y = Targets(jnp.ones((730, 6)), jnp.ones((730, 11)), jnp.ones(730), jnp.ones((730, 11)))
    np.testing.assert_array_equal(terms(y, y), np.zeros(6))
    stock = y._replace(obs=y.obs.at[-1, 3].add(1.0))
    assert np.flatnonzero(terms(stock, y)).tolist() == [2]
    offset = y._replace(obs=y.obs.at[:365, 0].add(0.1).at[365:, 0].add(-0.1))
    assert np.flatnonzero(terms(offset, y)).tolist() == [0, 1]
    g = jax.grad(lambda x: terms(x, y).sum())(offset)
    assert g.obs[0, 0] > 0 and g.obs[-1, 0] < 0


def test_score_preserves_sum_stock_and_bidirectional_zero_errors():
    x = np.ones((3, 6))
    x[0, 0] = 0
    y = x.copy()
    y[0, 0], y[1, 0] = 1, 0
    y[0, 2] = 10
    m = metrics(x, y)
    assert m["metrics"]["GPP"]["physical"] == 2
    assert m["metrics"]["AGB"]["difference"] == 0
    assert m["metrics"]["AGB"]["daily_rmse"] > 0
    assert m["false_zeros"] == m["missed_zeros"] == 1


def test_continuation_requires_matching_parent_and_every_daily_field():
    def part(a, b):
        return (
            dict(contract=1, offset=a, days=b - a, initial_clock=48 * a, last_clock=48 * b, previous="prev"),
            "prev",
            {"ledger.soil": np.arange(a, b)},
            {"end": b},
        )

    old = part(0, 2)
    new = part(2, 5)
    assert resume(part(0, 5), old, new)["exact"]
    new[0]["previous"] = "wrong"
    with pytest.raises(ValueError):
        resume(part(0, 5), old, new)
    new[0]["previous"] = "prev"
    new[2]["ledger.soil"][1] = 9
    with pytest.raises(AssertionError):
        resume(part(0, 5), old, new)
