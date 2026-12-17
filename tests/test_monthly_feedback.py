"""Synthetic PFT14 checks for state-dependent respiration and canopy readout."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.carbon_pilot import day, simulate
from research.monthly_coarse_graining.feedback import canopy, feedback_day, maintenance
from research.monthly_coarse_graining.pilot_data import Window


@pytest.fixture
def tree():
    with jax.enable_x64():
        yield jnp.asarray(
            np.r_[
                [180.0, 200.0, 340.0, 380.0, 720.0, 100.0, 3.0, 0.0, 72.0, 14.0, 105.0, 21.0],
                2.9,
                [160.0, 330.0, 490.0, 835.0],
                [0.24, 0.22, 0.19, 0.35],
            ]
        )


def test_organs_use_air_or_root_and_heartwood_zero(tree):
    demand = maintenance(tree[:12], 20.0, 30.0, 0.02)
    assert demand[1] == pytest.approx(200 * 0.000119 * 1.4)
    assert demand[5] == pytest.approx(100 * 0.00167 * 1.6)
    assert demand[9] == pytest.approx(14 * 0.000119 * 1.4)
    np.testing.assert_array_equal(demand[jnp.array([3, 4, 10, 11])], 0.0)
    assert maintenance(tree[:12].at[0].set(0.0), 20.0, 30.0, 0.02)[0] == 0


def test_solar_capacity_depends_on_age_and_lai_on_mass(tree):
    older = tree.at[13:17].set(730.0)
    lai, vc = canopy(older, 60.0)
    assert lai == pytest.approx(tree[0] * 0.0153)
    assert vc == pytest.approx(18.0)
    assert canopy(tree, 60.0)[1] > vc


def test_same_day_forward_but_different_response(tree):
    p = jnp.array([0.24, 15.0, 0.03])
    row = jnp.array([3.0, 22.0, 24.0, 0.85])
    raw = maintenance(tree[:12], 22.0, 24.0, p[2])

    def npp(mass, live):
        s = tree.at[5].set(mass)
        if live:
            return feedback_day(s, row, p)[1].npp
        return day(s, jnp.r_[3.0, raw, 0.85], p[:2])[1].npp

    assert npp(tree[5], True) == pytest.approx(npp(tree[5], False))
    assert jax.grad(npp)(tree[5], True) == pytest.approx(-0.72 * 0.00167 * (1 + 0.03 * 24))
    assert jax.grad(npp)(tree[5], False) == 0


def test_monthly_temperature_path_is_independent_of_pad(tree):
    p = jnp.array([0.24, 15.0, 0.03])
    w = Window(np.array([tree]), p, np.tile([3.0, 22.0, 24.0, 0.85], (28, 1)), {}, np.array([28]), [])
    s, p, x = w.inputs(1)

    def total(z):
        return simulate(s, p, z, daily_step=feedback_day)[1][0, 2]

    grad = jax.grad(total)(jnp.asarray(x))
    assert grad[0, 0, 1] < 0
    np.testing.assert_array_equal(grad[0, 28:], 0.0)
