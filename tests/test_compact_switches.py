"""Switch measurement tests on synthetic days, never on a model campaign."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.compact_physics.switches import brackets, cascade, inputs, metrics, readout, roots, sweep, weights
from research.monthly_coarse_graining import carbon_pilot, compact_carbon, large_model, root_replay


def test_one_based_vector_restart_and_invalid_time():
    state = {f"state.{k}": np.arange(3) for k in large_model.State._fields if k != "plant"}
    state.update({f"state.plant.{k}": np.arange(3) + 2 for k in compact_carbon.CompactCarbonState._fields})
    state["state.clock"] = 48 * np.arange(1, 4)
    np.testing.assert_array_equal(inputs.restore(state, [1, 3]).plant.lai, [2, 4])
    for days in ([], [0, 1], 1.0, [-1], 4):
        with pytest.raises(ValueError, match="clock"):
            inputs.restore(state, days)
    state["state.clock"][1] += 1
    with pytest.raises(ValueError, match="clock"):
        inputs.restore(state, [1, 2])


def test_criteria_keep_the_original_steps_and_daily_stock_endpoint():
    table, _ = inputs.eco_case.spec(inputs.WARM)
    assert list(sweep.STEPS[4:6]) == list(weights.STEPS[3:5]) == table["original_h"]
    y = np.arange(12.0).reshape(2, 6)
    np.testing.assert_array_equal(metrics.score(y), [3, 4, 8, 9, 7, 8])
    with pytest.raises(ValueError):
        metrics.score(y[:, :5])
    assert all(1 < start <= inputs.N - sweep.WIDTH + 1 for starts in sweep.START.values() for start in starts)
    with pytest.raises(ValueError, match="window"):
        sweep.window(None, {}, 1, 5)


def test_taylor_vector_remainder_never_drops_sign_or_fakes_orders():
    b = np.arange(12.0).reshape(2, 6)
    v = np.ones_like(b)
    hs = [0.25, 0.125, 0.0625]
    rows = [metrics.defect(b, v, b - h * v + h * h, b + h * v + h * h, h) for h in hs]
    for row in rows:
        np.testing.assert_array_equal(row["gap"], np.zeros(6))
    order, valid = metrics.orders(hs, [r["remainder"] for r in rows])
    np.testing.assert_allclose(order, 2.0)
    assert valid.all()
    _, valid = metrics.orders(hs, np.zeros(3))
    assert not valid.any()
    opposite = metrics.defect(b, v, b + v, b - v, 1.0)
    assert np.min(opposite["gap"]) > 1 and np.all(opposite["remainder"] > 0)
    with pytest.raises(ValueError, match="descending"):
        metrics.orders([0.1, 0.2], np.ones(2))


def test_first_mask_change_counts_all_slots():
    x = np.zeros((3, 48, 11), bool)
    y = x.copy()
    y[1, 43, 9] = y[2, 7, 10] = True
    assert metrics.changes({"wet": x}, {"wet": y}) == [dict(mask="wet", total=2, first=[2, 44, 10], base=0, side=1)]
    with pytest.raises(ValueError):
        metrics.changes({"wet": x}, {"wet": y[0]})


def test_brackets_handle_reversed_sign_and_equalities():
    lo, hi = brackets.locate(lambda x: x + 0.25, lambda x: x > 0, 0, -0.5)
    assert lo == -0.25 and hi - lo < 1.0e-9
    lo, hi = brackets.locate(lambda x: x - 0.25, lambda x: x >= 0, 0, 0.5)
    assert hi == 0.25 and hi - lo < 1.0e-9
    with pytest.raises(ValueError, match="bracket"):
        brackets.locate(lambda x: x, lambda x: x > 0, 0.1, 0.5)


def test_support_vs_normalization():
    wet = np.array([-1.0, 1.0, 1.0, 1.0] + [-1.0] * 7)
    a = np.array([0.1, 0.2, 0.3, 0.85] + [0.1] * 7)
    r = np.array([0.0, 0.25, 0.75] + [0.0] * 8)

    def forward(v):
        return root_replay._step(jnp.asarray(r), jnp.where(wet > 0, v, 0.0))[0]

    end = forward(a)
    n, t, j, k = roots.normalization(wet, a, r, np.asarray(end))
    assert n == 2 and t == pytest.approx(0.625)
    jac = np.asarray(jax.jacfwd(forward)(a))
    np.testing.assert_allclose(j, np.max(abs(jac), axis=0), atol=1.0e-6)
    for i in (1, 2, 3):
        base, derivative = roots.substep(r, wet, a, jnp.eye(11)[i], jnp.float64(0.0))
        np.testing.assert_allclose(base[:11], end)
        assert np.max(abs(derivative[:11])) == pytest.approx(k[i], abs=1.0e-6)


def test_root_simplex_keeps_a_tiny_positive_support():
    y = jnp.zeros(11).at[9].set(0.25).at[10].set(0.75)
    for ratio in (0.0, 1.0e-10, 0.75, 1.0, 1.01):
        x = cascade.redistribution(y, ratio)
        assert bool(x[9] > 0) == (ratio > 0)
        assert float(x.sum()) == pytest.approx(1.0)
    np.testing.assert_array_equal(cascade.redistribution(y, 1.0), y)


def test_wet_bias_is_one_parameter_across_a_day():
    p = {"out": (jnp.ones((5, 34)), jnp.zeros(34))}
    changed = weights.bias(p, 9, 0.125)
    np.testing.assert_array_equal(changed["out"][1], np.eye(34)[8] * 0.125)
    np.testing.assert_array_equal(p["out"][1], np.zeros(34))


def test_signed_reserve_charge_and_cohort_age_are_separate_events():
    stock = jnp.ones(12).at[7].set(0.0)
    parts = jnp.eye(12)[5] * 0.2

    def probe(gpp, age):
        x = jnp.concatenate((stock, jnp.array([5.0, age, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])))
        return readout.budget(x, jnp.asarray(gpp), parts, jnp.asarray(0.5), jnp.array([0.3, 10.0]))

    _, zero, _, _ = probe(0.0, 365.0)
    _, plus, _, _ = probe(1.0e-7, 365.0)
    _, minus, _, _ = probe(-1.0e-7, 365.0)
    assert zero.draw[7] > 0.19 and minus.draw[7] > 0.19 and plus.draw[7] == 0
    assert zero.credit[7] > 0.19 and plus.credit[7] == 0 and plus.npp < -0.19
    assert zero.turnover[0] == 0 and probe(0.0, 366.0)[1].turnover[0] > 0
    assert carbon_pilot.FLOOR == 1.0e-8
