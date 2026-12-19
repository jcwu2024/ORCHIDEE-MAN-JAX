import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import carbon_pilot as pilot
from research.monthly_coarse_graining import long_events as audit


def stock_at(age):
    return jnp.concatenate((jnp.full(12, 100.0), jnp.array([10.0, 20.0, age, 450.0, 600.0]), jnp.full(4, 0.25)))


def test_shadow_tracks_original_turnover_and_exact_strict_threshold():
    forcing = jnp.r_[10.0, jnp.full(12, 0.01), 0.8]
    params = jnp.array([0.3, 20.0])
    old = stock_at(365.0)
    for shift in (0.0, -1e-6, 1e-6):
        state = old.at[14].add(shift)
        end, ledger = pilot.day(state, forcing, params)
        shadow = audit.carbon_branches(state, forcing, params)
        np.testing.assert_allclose(shadow["turnover"], ledger.turnover, atol=1e-12, rtol=0)
        np.testing.assert_allclose(shadow["next_ages"], end[13:17], atol=1e-12, rtol=0)
        np.testing.assert_allclose(shadow["next_frac"], end[17:], atol=1e-12, rtol=0)
        assert bool(shadow["age_gate"][1]) == (shift > 0)
        assert bool(shadow["risk"][1] > 0) == (shift > 0)


def test_gate_and_daily_error_dates_are_noleap():
    a = dict(age_gate=np.zeros((730, 4), dtype=bool), age=np.ones((730, 4)))
    b = {k: v.copy() for k, v in a.items()}
    b["age_gate"][424, 2] = True
    assert audit.gate_changes(a, b)["age_gate"] == dict(
        changes=1, days=1, first_day=425, date="1964-03-01", indices=[[2]]
    )
    plus = np.zeros((730, 6))
    minus = np.zeros_like(plus)
    jac = np.zeros_like(plus)
    plus[424, 0] = 1e-3
    report = audit.daily_error(jac, minus, plus, np.ones(52), 1e-6)
    assert report["mean_GPP"]["first_day"] == 425
    assert report["mean_GPP"]["date"] == "1964-03-01"
    assert report["end_AGB"]["first_day"] is None
