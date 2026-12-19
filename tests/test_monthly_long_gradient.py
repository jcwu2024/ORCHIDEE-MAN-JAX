from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import daily_inverse as inverse
from research.monthly_coarse_graining import long_gradient as audit


class SyntheticRecord(NamedTuple):
    obs: object


class Synthetic:
    @staticmethod
    def scan(site, initial, params, encoded, p, norm, *, remat=False):
        def step(state, weather):
            new = state + params * weather
            values = jnp.array([new[0], new[1], new[2], new[3], 2 * new[1], new[0]])
            return new, SyntheticRecord(values)

        return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def test_checkpointed_full_gradient_carries_across_blocks():
    days = 2 * 365
    chunks = audit.blocks(jnp.ones(days), days, 365)
    q = jnp.ones(4)
    params = jnp.array([1.0, 2.0, 3.0, 4.0])
    initial = jnp.zeros(4)
    args = (None, initial, params, chunks, None, None)
    forward, matrix, reverse, _ = audit.model_functions(Synthetic)
    end, daily = jax.jit(forward)(q, *args)
    np.testing.assert_array_equal(end, params * days)
    observed = inverse.observe(daily.obs)
    primal, jac = jax.jit(matrix)(q, *args)
    np.testing.assert_allclose(primal, np.broadcast_to(observed, primal.shape), rtol=0, atol=1e-10)
    # The second block's year-end derivative must include the first block.
    np.testing.assert_allclose(jac[-2], jnp.array([0, 0, 3 * days, 0]), rtol=0, atol=1e-10)
    np.testing.assert_allclose(jac[-1], jnp.array([0, 0, 0, 4 * days]), rtol=0, atol=1e-10)
    cotangent = jnp.linspace(0.5, 1.5, len(observed)) / len(observed)
    scalar, grad = jax.jit(reverse)(q, cotangent, *args)
    np.testing.assert_allclose(scalar, observed @ cotangent, rtol=1e-8)
    np.testing.assert_allclose(grad, jac.T @ cotangent, rtol=1e-8, atol=1e-9)


def test_gate_events_and_preceding_years():
    n = 730
    flags = np.zeros((n, 2), dtype=bool)
    daily = np.zeros(n, dtype=bool)
    zero = audit.Probe(np.zeros(52), flags, flags, flags, flags, daily, daily, 1.0, daily, daily, flags)
    changed = flags.copy()
    changed[400, 0] = True
    result = audit.gate_events(zero, zero._replace(layer_wet=changed))
    assert not result["observed_fixed"] and result["first_day"] == 401
    assert result["layer_wet"] == {"changes": 1, "days": 1, "first_day": 401}
    other = audit.gate_events(zero, zero)
    assert other["observed_fixed"]
    jac = np.ones((52, 4))
    sigma = np.ones(52)
    finite = np.broadcast_to(jac, (2, *jac.shape)).copy()
    finite[0, 26:, 0] = 10
    changes = [dict(step=audit.STEPS[0], axis=audit.PARAMS[0], pair=[{"events": result}, {"events": other}])]
    report = audit.pair_diagnostics(jac, finite, sigma, changes)
    row = changes[0]
    assert row["status"] == "crossed_observed_gate"
    assert row["before_first_changed_year"] == dict(entries=26, misses=0, max_scaled=0.0)
    assert report["fd_misses"][0][0] is None
    assert report["each_entry_any_step"]


class WaterState(NamedTuple):
    humrel: object


class Air(NamedTuple):
    swdown: object


class Encoded(NamedTuple):
    air: Air
    humid: object


class Carbon(NamedTuple):
    limit_w: object
    limit_n: object
    maintenance_uncut: object
    negative_half_hours: object


class Daily(NamedTuple):
    obs: object
    carbon: Carbon


class Fields(NamedTuple):
    humrel: object


class Prediction(NamedTuple):
    end: Fields
    logit: object
    roots: object
    wet: object


class Canopy(NamedTuple):
    assimilate: object


class WetProbe:
    @staticmethod
    def scan(site, state, params, part, p, norm, *, trace, remat):
        h = part.humid
        n = h.shape[0]
        d = jnp.ones(n)
        daily = Daily(jnp.ones((n, 6)), Carbon(d, d, d > 0, d.astype(int)))
        pred = Prediction(Fields(h), h - 0.1, jnp.ones((n, 11)), h[..., None] - 0.1)
        return WaterState(h[-1, -1]), (daily, pred, Canopy(h > 0))


def test_probe_retains_supply_across_block_boundary():
    humidity = jnp.zeros((2, 365, 48)).at[0, -1, -1].set(0.5)
    encoded = Encoded(Air(jnp.ones_like(humidity)), humidity)
    _, _, _, probe = audit.model_functions(WetProbe)
    result = jax.jit(probe)(jnp.ones(4), None, WaterState(jnp.array(0.0)), jnp.ones(4), encoded, None, None)
    assert result.values.shape == (52,)
    assert result.supply.shape == (730, 48) and result.layer_wet.shape == (730, 48, 1)
    assert not result.supply[364, -1]
    assert result.supply[365, 0]
    assert not result.supply[365, 1]
