"""Lightweight tests for the compiled hybrid's packet, loss and derivative contracts."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.driver import orchestration as d
from research.monthly_coarse_graining.coupled_horizon_adapter import installed
from research.monthly_coarse_graining.delivery_capture import SLOW
from research.monthly_coarse_graining.hybrid_block import objective, observations
from research.monthly_coarse_graining.hybrid_check import align_endpoint, directions, jvp_function, reverse_function


def packet(fields, source="year"):
    return d.fast_state_from_previous_packet(
        SimpleNamespace(
            fields_by_component={SLOW: fields},
            provenance_by_component={SLOW: (source,)},
            tstep=47,
            source_clock_runtime=None,
        )
    )


def test_endpoint_aligns_by_name_only():
    a = packet({"a": 1.0, "b": 2.0})
    b = packet({"b": 20.0, "a": 10.0})
    assert a.spec != b.spec
    aligned = align_endpoint(a, b)
    assert aligned.spec == a.spec
    assert aligned.values_by_component == ((10.0, 20.0),)
    with pytest.raises(ValueError, match="fields"):
        align_endpoint(a, packet({"a": 10.0, "c": 20.0}))
    with pytest.raises(ValueError, match="provenance"):
        align_endpoint(a, packet({"a": 1.0, "b": 2.0}, "other"))


def test_observation_projection_keeps_native_stock_units_and_both_respirations():
    daily = SimpleNamespace(
        **{key + "_model": np.full((1, 14), n) for n, key in enumerate(("GPP", "NPP", "AGB", "BGB"))}
    )
    fields = {"resp_maint": np.ones((1, 14, 3)), "resp_growth": np.full((1, 14), 5.0)}
    result = SimpleNamespace(daily_modelout=SimpleNamespace(modelout=daily), day_end_state=packet(fields))
    np.testing.assert_array_equal(observations(result), [0, 1, 2, 3, 3, 5])


def test_compiled_day_rejects_ambiguous_external_inputs():
    with pytest.raises(ValueError, match="compiled day contract"):
        with installed(None, None, encoded_day=1):
            pass
    with pytest.raises(ValueError, match="compiled day contract"):
        with installed({}, None, encoded_day=1, rain_scale=0.9):
            pass


def test_diagnostic_update_and_jvp_agree_on_recurrent_loss():
    def recurrence(p, q, norm, data):
        def day(x, y):
            state = jnp.tanh(x * p["w"] + y * q[0])
            return state, jnp.stack([state, state * q[1]])

        return jax.lax.scan(day, norm, data)

    with jax.enable_x64():
        p = {"w": jnp.array(0.81)}
        args = (p, jnp.ones(4), 0.2, jnp.linspace(0.5, 1.0, 6), jnp.zeros((6, 2)), jnp.ones(2))
        loss = objective(recurrence)
        (v, (_, obs), gp, gq, gnorm, new) = jax.jit(reverse_function(loss))(*args, 0.01)
        assert gnorm > 0 and loss(new, *args[1:])[0] < v
        for _, dp, dq in directions(p):
            (value, y), (deriv, _), _ = jax.jit(jvp_function(loss))(*args, dp, dq)
            np.testing.assert_allclose(v, value, atol=1e-12)
            np.testing.assert_allclose(obs, y, atol=1e-12)
            np.testing.assert_allclose(gp["w"] * dp["w"] + gq @ dq, deriv, atol=1e-12)
