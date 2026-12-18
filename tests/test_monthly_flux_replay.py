"""Check the proposed flux bookkeeping independently of any archived answer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.flux_replay import Flux, decode, encode, uptake


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def test_signed_interlayer_flows_cancel_and_match_the_raw_target():
    w = jnp.arange(1.0, 12.0)
    start = jnp.linspace(0.1, 0.2, 11)
    loss = jnp.linspace(0.0, 0.005, 11)
    known = Flux(jnp.linspace(-0.02, 0.01, 10), jnp.array(0.03), jnp.array(0.05))
    raw = decode(w, start, 0.06, loss, known)
    np.testing.assert_allclose(w @ (raw - start), 0.06 - 0.03 - 0.05 - loss.sum(), atol=1e-14)
    recovered = encode(w, start, raw, 0.06, loss, known.runoff, known.drain)
    np.testing.assert_allclose(recovered.interfaces, known.interfaces, atol=1e-14)
    # The bottom balance is not used to infer internal flows.
    bad = encode(w, start, raw.at[-1].add(0.01), 0.06, loss, known.runoff, known.drain)
    np.testing.assert_array_equal(bad.interfaces, recovered.interfaces)
    np.testing.assert_allclose(decode(w, start, 0.06, loss, bad)[-1] - raw.at[-1].add(0.01)[-1], -0.01, atol=1e-14)


def test_root_gate_and_signed_surface_extraction():
    sink = uptake(jnp.array([0.0, 0.1, 0.4]), 0.3)
    np.testing.assert_allclose(sink, [0.0, 0.06, 0.24])
    np.testing.assert_array_equal(uptake(jnp.array([0.0, 0.0, 1e-8]), 0.3), 0.0)
    top = decode(
        jnp.ones(3), jnp.array([0.4, 0.3, 0.3]), -0.03, jnp.zeros(3), Flux(jnp.zeros(2), jnp.array(0.0), jnp.array(0.0))
    )
    np.testing.assert_allclose(top, [0.37, 0.3, 0.3])


def test_interface_differentiation_conserves_the_column_and_moves_between_neighbors():
    w = jnp.array([1.0, 2.0, 3.0])

    def solve(x):
        flux = Flux(jnp.array([x, 0.0]), jnp.array(0.0), 0.1 * x)
        return decode(w, jnp.ones(3), 0.0, jnp.zeros(3), flux)

    grad = jax.jacfwd(solve)(0.2)
    np.testing.assert_allclose(grad, [-1.0, 0.5, -0.1 / 3])
    np.testing.assert_allclose(w @ grad, -0.1, atol=1e-14)
    np.testing.assert_allclose(jax.grad(lambda x: w @ solve(x))(0.2), -0.1, atol=1e-14)
