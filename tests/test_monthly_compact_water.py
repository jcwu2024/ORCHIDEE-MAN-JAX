import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.compact_water import (
    WaterExchange,
    WaterState,
    build_config,
    split_evaporation,
    step,
)


def test_split_evaporation_previous_tile_and_bare_fraction_gates():
    state = WaterState(None, 0.0, 0.0, 0.0)
    assert split_evaporation(state, 0.2, 0.0) == 0.0
    assert split_evaporation(state._replace(limit=0.1), 0.2, 0.0) == 0.0
    np.testing.assert_allclose(split_evaporation(state, 0.2, 0.3), 0.2)
    np.testing.assert_allclose(split_evaporation(state._replace(ae=0.03), -0.01, 0.0), -0.01)
    np.testing.assert_allclose(split_evaporation(state._replace(ae=-0.03), 0.2, 0.0), -0.03)


def test_compact_live_water_carries_and_balances():
    dz = jnp.asarray([0.0, 10, 20, 30, 50, 90, 150, 250, 350, 450, 600], dtype=jnp.float64)
    config = build_config(dz, dz.cumsum())
    roots = jnp.asarray([0.0] + [0.1] * 10)
    state = WaterState(Soil(jnp.full((11,), 0.25), roots, roots), 0.0, 0.4, 0.01)
    exchange = WaterExchange(0.6, -0.01, 0.03, 0.04, 0.2, 0.2, 0.8, 2.0)
    sequence = jax.tree.map(lambda x: jnp.repeat(jnp.asarray(x)[None], 3), exchange)

    def scan(initial):
        return jax.lax.scan(lambda s, x: step(config, s, x), initial, sequence)

    final, output = jax.jit(scan)(state)
    np.testing.assert_allclose(final.store, 0.16, atol=1e-12)
    np.testing.assert_allclose(output.canopy_balance, 0, atol=1e-12)
    np.testing.assert_allclose(output.balance, 0, atol=1e-8)
    np.testing.assert_allclose(output.transpiration, 0.04, atol=1e-12)
    assert np.all(output.feasible)
    assert output.soilmoist.shape == (3, 11)
    assert output.shumdiag.shape == (3, 11)
    assert np.all((output.shumdiag_perma >= 0) & (output.shumdiag_perma <= 1))
    assert np.all(output.mcl_layh <= output.mc_layh)
    assert np.all(np.isfinite(final.soil.us))


def test_proposal_is_differentiable_through_next_water_and_moisture():
    dz = jnp.asarray([0.0, 10, 20, 30, 50, 90, 150, 250, 350, 450, 600], dtype=jnp.float64)
    config = build_config(dz, dz.cumsum())
    roots = jnp.asarray([0.0] + [0.1] * 10)
    state = WaterState(Soil(jnp.full((11,), 0.25), roots, roots), 0.0, 0.4, 0.01)
    exchange = WaterExchange(0.6, 0.01, 0.03, 0.04, 0.2, 0.2, 0.8, 2.0)
    proposal = jnp.asarray([0.5] + [0.0] * 10 + [0.01, 0.3])

    def objective(p):
        after, out = step(config, state, exchange, p)
        return after.limit + out.growth + jnp.dot(out.mc_layh, jnp.arange(11.0))

    value, gradient = jax.jit(jax.value_and_grad(objective))(proposal)
    assert np.isfinite(value)
    assert np.all(np.isfinite(gradient))
    assert gradient[-1] > 0.0
    assert np.any(gradient[1:11] != 0.0)
