import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import bridge_excess_live as live
from research.monthly_coarse_graining import daily_boundary as net


def case():
    y = jnp.linspace(0.01, 0.5, 48)
    old = net.Fields(y, y * 0.003, y, jnp.ones((48, 11)), jnp.ones((48, 11)))
    air = jnp.linspace(0.005, 0.025, 48)
    unit = net.Scale(0.0, 1.0)
    norm = net.Norm(unit, unit, unit)
    return live.head.initialize(43), jnp.ones((48, 13)), jnp.arange(8) * 0.2, jnp.array(0.95), old, norm, air


def test_disabled_is_exact_and_live_has_one_step_lag():
    p, weather, plant, incoming, old, norm, air = case()
    unchanged = live.switch_end(p, weather, plant, incoming, old, norm, air, False)
    for x, y in zip(unchanged, old, strict=True):
        np.testing.assert_array_equal(x, y)
    new = live.switch_end(p, weather, plant, incoming, old, norm, air, True)
    expected = live.head.emit(p, weather, plant, jnp.r_[incoming, old.humrel[:-1]], old, norm, air)
    np.testing.assert_array_equal(new.qsurf, expected.qsurf)
    assert np.all(new.qsurf >= air)
    fields = net.inlet(new, incoming, jnp.array(0.007))
    assert fields.qsurf[0] == 0.007
    np.testing.assert_array_equal(fields.qsurf[1:], new.qsurf[:-1])


def test_feedback_has_a_derivative_and_no_path_from_unused_old_q():
    p, weather, plant, incoming, old, norm, air = case()

    def total(x, q):
        y = live.switch_end(p, weather, x, incoming, old._replace(qsurf=q), norm, air, True)
        return y.qsurf.sum()

    v = jnp.arange(8) / 8
    dplant, dq = jax.grad(total, argnums=(0, 1))(plant, old.qsurf)
    h = 1e-5
    approx = (total(plant + h * v, old.qsurf) - total(plant - h * v, old.qsurf)) / (2 * h)
    assert abs(dplant @ v) > 1e-10
    np.testing.assert_allclose(dplant @ v, approx, atol=1e-10, rtol=1e-6)
    np.testing.assert_array_equal(dq, jnp.zeros_like(dq))
