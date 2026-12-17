"""Small synthetic PFT14 controls. No data archive or teacher execution required."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.carbon_pilot import day, fractions, simulate
from research.monthly_coarse_graining.pilot_blocks import blocked, terminal_loss
from research.monthly_coarse_graining.pilot_data import Window


@pytest.fixture
def tree():
    with jax.enable_x64():
        s = np.r_[
            [235.0, 200.0, 340.0, 380.0, 720.0, 100.0, 3.0, 0.0, 72.0, 14.0, 105.0, 21.0],
            2.9,
            [160.0, 330.0, 490.0, 835.0],
            [0.24, 0.22, 0.19, 0.35],
        ]
        p = np.array([0.23, 12.0])
        x = np.r_[2.0, 0.25, np.zeros(11), 0.72]
        yield jnp.array(s), jnp.array(p), jnp.array(x)


def test_shortfall_leaves_gross_tissue_growth_and_closes(tree):
    s, p, x = tree
    row = x.at[0].set(0.1)
    y, b = day(s, row, p)
    assert b.draw[0] == pytest.approx(0.17)
    assert b.growth == pytest.approx(0.28 * 0.02)
    np.testing.assert_allclose((y[:12] - s[:12]).sum() + b.dead.sum() + b.turnover.sum(), b.npp, rtol=0, atol=1e-12)
    assert y[17:].sum() == pytest.approx(1.0)


def test_zero_gpp_debits_reserve_then_offsets_maintenance(tree):
    s, p, x = tree
    y, b = day(s, x.at[0].set(0.0), p)
    assert b.credit[7] == pytest.approx(0.25 + 1e-8, abs=1e-13)
    assert b.npp == pytest.approx(1e-8, abs=1e-13)
    assert 0 < y[7] < 1e-8


def test_negative_root_erases_initial_root_sensitivity_only_on_hit(tree):
    s, p, x = tree
    s = s.at[0].set(340.0)
    x = x.at[-1].set(0.98)
    shares = fractions(s[0], s[12], x[-1], p[0])
    assert shares.sum() == pytest.approx(1.0)
    assert shares[5] < 0

    def root(r):
        return day(s.at[5].set(r), x, p)[0][5]

    assert jax.grad(root)(s[5]) > 0
    assert jax.grad(root)(1e-3) == 0


def test_padded_months_and_blocked_adjoint(tree):
    s, p, x = tree
    w = Window(np.array([s]), p, np.tile(x, (59, 1)), {}, np.array([31, 28]), [])
    _, _, months = w.inputs(2)
    assert months[1, :, -1].sum() == 28

    def objective(a, b, c):
        ends, y = simulate(a, b, c)
        return terminal_loss(y), (ends, y)

    full = jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2), has_aux=True))(s, p, jnp.array(months))
    call, _ = blocked(s, p, jnp.array(months), 1)
    for expected, actual in zip(jax.tree.leaves(full), jax.tree.leaves(call()), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    dx = full[1][2]
    assert dx[0, 0, 0] != 0
    np.testing.assert_array_equal(dx[1, 28:], 0.0)
    no_padding = jax.lax.scan(lambda a, c: (day(a, c, p)[0], None), s, jnp.array(w.forcing))[0]
    np.testing.assert_allclose(no_padding, full[0][1][0][-1], rtol=1e-12, atol=1e-12)
