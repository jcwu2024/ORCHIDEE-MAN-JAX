"""Smoke checks for the timing probe's dynamic dependencies, using a toy balance."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.feedback_cost import GAIN, runner
from research.monthly_coarse_graining.flux_replay import Output
from research.monthly_coarse_graining.network_cost import initialize


def test_feedback_reads_previous_balance_without_exposing_future_inputs():
    # Force the correction of runoff to depend only on the first layer of the entry profile.
    with jax.enable_x64():
        p = jax.tree.map(jnp.zeros_like, initialize("diagonal", 8, "online", 4, 17))
        p["local"] = p["local"].at[0, 0].set(1.0)
        p["read"] = p["read"].at[0, 0].set(1.0)
        soil = Soil(*(jnp.zeros((1, 11)) for _ in range(3)))
        zero = jnp.zeros((1, 4))
        flows = jnp.zeros((1, 4, 12))
        fixed = (p, jnp.zeros((1, 4, 13)), jnp.zeros((1, 4, 8)), zero, flows, flows)

        def settle(entry, surface, demand, flux):
            mc = entry.mc.at[:, 0].add((surface - flux.runoff)[:, 0])
            next_soil = Soil(mc, entry.roots, entry.us)
            return Output(jax.tree.map(lambda x: x[:, None], next_soil), demand, demand, flux.runoff, flux.drain)

        for enabled in (False, True):
            simulate = runner(None, settle, feedback=enabled, cached=True)

            def runoff(pulse):
                dynamic = (soil, zero, zero.at[0, 1].set(pulse), jnp.zeros((1, 84)))
                return simulate(fixed, dynamic).runoff[0]

            value, tangent = jax.jvp(runoff, (0.25,), (1.0,))
            np.testing.assert_array_equal(value[:2], 0)
            np.testing.assert_array_equal(tangent[:2], 0)
            factor = GAIN if enabled else 0.0
            np.testing.assert_allclose(value[2], factor * np.tanh(0.25), atol=1e-14)
            np.testing.assert_allclose(tangent[2], factor / np.cosh(0.25) ** 2, atol=1e-14)
            np.testing.assert_array_equal(runoff(0.0), 0.0)
