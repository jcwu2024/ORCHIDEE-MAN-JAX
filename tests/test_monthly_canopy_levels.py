"""The auxiliary term sees pre-step LAI and never changes the flux calculation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import canopy_levels as optic
from research.monthly_coarse_graining import daily_reduced as model


def test_exact_lower_bound_and_last_boundary():
    with jax.enable_x64():
        grid = jnp.arange(21, dtype=float) / 10
        # Read the exact boundary bits. XLA's 19 / 10 can be one ULP above literal 1.9.
        lai = jnp.array([0.0, np.nextafter(float(grid[1]), 0.0), grid[1], grid[5], grid[19], grid[20], 90.0])
        np.testing.assert_array_equal(optic.counts(lai, grid), [1, 1, 2, 6, 20, 20, 20])
        terms, stats = optic.leaf_terms(lai, lai, grid)
        np.testing.assert_array_equal(terms, [0, 0])
        np.testing.assert_array_equal(stats, np.zeros(5))
        gradients = jax.jacrev(lambda a: optic.leaf_terms(a, lai, grid)[0])(lai)
        np.testing.assert_allclose(gradients, 0.0, rtol=0.0, atol=1e-14)


def test_wrong_layer_derivative_both_directions_and_widths():
    with jax.enable_x64():
        grid = jnp.array([0.0, 0.1, 0.23, 0.7, 1.1])
        pred = jnp.array([0.03, 0.699, 0.231])
        truth = jnp.array([0.03, 0.714, 0.226])
        terms, stats = optic.leaf_terms(pred, truth, grid)
        assert (terms > 0.0).all()
        np.testing.assert_array_equal(stats[1:], [2, 1, 1, 2])
        np.testing.assert_allclose(terms[0], (0.5 * (0.015 / 0.4) ** 2 + 0.5 * (0.005 / 0.13) ** 2) / 3)

        def objective(a):
            return optic.leaf_terms(a, truth, grid)[0]

        grad = jax.jacrev(objective)(pred)
        assert (grad[:, 1] < 0.0).all() and (grad[:, 2] > 0.0).all()
        for i in range(len(pred)):
            h = 1e-6
            fd = (objective(pred.at[i].add(h)) - objective(pred.at[i].add(-h))) / (2 * h)
            np.testing.assert_allclose(grad[:, i], fd, rtol=1e-7, atol=1e-10)
        with pytest.raises(ValueError, match="paired entry"):
            optic.leaf_terms(pred[:, None], truth, grid)


class Plant(NamedTuple):
    lai: object


class Carry(NamedTuple):
    plant: Plant


class Balance(NamedTuple):
    balance: object


class Daily(NamedTuple):
    obs: object
    carbon: Balance


class Days(NamedTuple):
    end_clock: object


def test_pre_step_series_and_across_block_gradient(monkeypatch):
    def advance(site, old, params, inputs, p, norm, *, trace):
        assert trace
        new = old.plant.lai + p * inputs
        return Carry(Plant(new)), (Daily(new, Balance(0 * new)), 3 * new, None)

    monkeypatch.setattr(model, "advance", advance)
    monkeypatch.setattr(model, "begin", lambda p, col: Carry(Plant(p * col)))
    monkeypatch.setattr(model, "encode", lambda p, n, d: d.end_clock)

    def run(p, block=2):
        return optic.trajectory(p, None, None, 10.0, None, Days(jnp.arange(1.0, 7.0)), block=block)

    with jax.enable_x64():
        end, (obs, bal, pred, lai) = run(1.0)
        assert end.plant.lai == 31
        np.testing.assert_array_equal(obs, [11, 13, 16, 20, 25, 31])
        np.testing.assert_array_equal(lai, [10, 11, 13, 16, 20, 25])
        np.testing.assert_array_equal(bal, 0.0)
        np.testing.assert_array_equal(pred, 3 * obs)
        np.testing.assert_array_equal(jax.jacrev(lambda p: run(p)[1][-1])(1.0), lai)
        with pytest.raises(ValueError, match="incomplete time block"):
            run(1.0, 4)
