from types import SimpleNamespace

import numpy as np
import pytest


def build_observer(failure):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from research.monthly_coarse_graining import checked_observe

    def scan(site, initial, params, year, p, norm, *, remat):
        def step(carry, i):
            checkify.check(i != failure, "day gate {day}", day=i)
            z = (i + 1) * params[0]
            return carry + 1, jnp.repeat(z, 6)

        new, values = jax.lax.scan(jax.checkpoint(step), initial, year.end_clock)
        return new, SimpleNamespace(obs=values)

    from collections import namedtuple

    Calendar = namedtuple("Calendar", ["end_clock"])
    operands = (None, 0, np.array([1.0, 1.0, 0.3, 1.0]), Calendar(jnp.arange(365)[None, :]), None, None)
    return checked_observe.Observer(SimpleNamespace(scan=scan), operands, [1963])


def test_guarded_observation_and_reverse_paths_retain_day_errors():
    import jax
    from jax.experimental import checkify

    with jax.enable_x64():
        model = build_observer(44)
        q = np.ones(4)
        with pytest.raises(checkify.JaxRuntimeError, match="day gate 44"):
            model.evaluate(q)
        with pytest.raises(checkify.JaxRuntimeError, match="day gate 44"):
            model._call("reverse", model._loss, q, np.array([0]), np.array([0.0]), np.array([1.0]))


def test_monthly_values_and_physical_reverse_gradient_are_unchanged():
    import jax

    from research.monthly_coarse_graining.hybrid_observe import Sparse

    with jax.enable_x64():
        m = build_observer(-1)
        q = np.ones(4)
        y, _ = m.evaluate(q)
        assert y.estimate[0, 0, 0] == 16 and y.estimate[0, 0, 2] == 31
        obs = Sparse(np.array([0]), np.array([14.0]), np.array([2.0]))
        loss, _ = m.loss_gradient(q, obs, y)
        assert loss.value == 0.5
        np.testing.assert_allclose(loss.gradient_physical, [8.0, 0, 0, 0], atol=1e-9)
