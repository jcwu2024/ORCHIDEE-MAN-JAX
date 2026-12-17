"""Small algebraic checks for the conditional cost experiments, no external data."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.canopy_cost import reuse, with_derivative
from research.monthly_coarse_graining.carbon_pilot import simulate
from research.monthly_coarse_graining.feedback import feedback_day
from research.monthly_coarse_graining.month_cost import grid_check
from research.monthly_coarse_graining.pilot_blocks import blocked, terminal_loss


def test_layer_threshold_and_local_derivative():
    with jax.enable_x64():
        table = (
            jnp.array([0.0, 0.7, 1.2]),
            40.0,
            jnp.array([1.0, 2.0, 3.0]),
            jnp.array([0.1, 0.2, 0.3]),
            jnp.array([0.02, 0.04, 0.06]),
        )
        calc = with_derivative(reuse)
        value, deriv = calc(jnp.array([0.7, 42.0]), table)
        assert value == pytest.approx(3 + 0.3 * 2 + 0.5 * 0.06 * 4)
        assert deriv == pytest.approx(0.3 + 0.06 * 2)
        assert reuse(jnp.array([0.7 - 1e-8, 40.0]), table) == 1.0
        assert reuse(jnp.array([0.01, 40.0]), table) == 0.0
        assert reuse(jnp.array([0.7, 40.0]), table) == reuse(jnp.array([0.7, 40.0]), table[:4])


def test_feedback_blocked_gradient_matches_all_months():
    with jax.enable_x64():
        s = jnp.asarray(
            np.r_[
                [210.0, 170.0, 300.0, 380.0, 720.0, 100.0, 3.0, 0.0, 72.0, 14.0, 105.0, 21.0],
                2.9,
                [160.0, 330.0, 490.0, 835.0],
                [0.24, 0.22, 0.19, 0.35],
            ]
        )
        p = jnp.array([0.24, 15.0, 0.03])
        x = jnp.tile(jnp.array([3.0, 22.0, 24.0, 0.85, 1.0]), (2, 3, 1))

        def objective(a, b, c):
            _, m = simulate(a, b, c, daily_step=feedback_day)
            return terminal_loss(m)

        dx = jax.jit(jax.grad(objective, argnums=(0, 1, 2)))(s, p, x)
        function, _ = blocked(s, p, x, 1, daily_step=feedback_day)
        _, local = function()
        for whole, split in zip(dx, local, strict=True):
            np.testing.assert_allclose(whole, split, rtol=1e-10, atol=1e-10)
        assert local[1][2] != 0
        assert local[2][0, 0, 1] != 0


def test_grid_check_distinguishes_value_increment_and_replay_errors():
    grid = [-0.001, 0.0, 0.001]
    ref = [100.0, 101.0, 105.0]
    control = grid_check(grid, ref, ref, widths=[1])
    assert control["changed"] == control["max_replay_error_pct"] == 0
    shift = grid_check(grid, ref, [100.0, 104.0, 105.0], widths=[1, 2])
    assert shift["intervals"][1]["max_pct"] == pytest.approx(300)
    assert shift["intervals"][2]["max_pct"] == 0
    assert shift["max_error_pct"] == pytest.approx(300 / 101)
    assert shift["changed"] == 1
    assert shift["max_shift_pct_of_base"] == pytest.approx(0.1)
    assert shift["max_replay_error_pct"] == pytest.approx(100 / 101)
    with pytest.raises(ValueError, match="increasing"):
        grid_check(grid, [100, 100, 105], ref, widths=[1])
