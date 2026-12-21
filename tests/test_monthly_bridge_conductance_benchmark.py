"""Check paired benchmark dispatch on a synthetic differentiable dummy state."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_benchmark as t


def test_benchmark_routes_baseline_and_enabled_head_only():
    on = t.live.predict.Correction((), (), True, False)
    off = on._replace(supply=False)
    for name, (a, b) in t.KERNELS.items():
        assert t.kernel("old." + name, a, None) is a
        assert t.kernel("joint." + name, a, on) is b
        for key, head in (("old", on), ("joint", None), ("joint", off), ("coupled", on)):
            with pytest.raises(ValueError):
                t.kernel(key + "." + name, a, head)
        with pytest.raises(ValueError):
            t.kernel("joint." + name, b, on)


def test_log_derivatives_measure_the_second_prediction(monkeypatch):
    def fake(site, column, params, days, p, norm, head):
        assert head.supply and not head.humidity
        return None, SimpleNamespace(obs=jnp.stack((params.sum(), (params**2).sum())))

    monkeypatch.setattr(t.live.predict, "forecast", fake)
    monkeypatch.setattr(t.bench.obs, "observe", lambda z: z)
    head = t.live.predict.Correction(None, None, True, False)
    values = (None, None, jnp.arange(1.0, 5.0), None, None, None, head)
    x = jnp.zeros(4)
    pred, columns = t.matrix(x, *values)
    weight = jnp.array([0.3, -0.5])
    obj, grad = t.reverse(x, weight, *values)
    np.testing.assert_array_equal(pred, [10, 30])
    np.testing.assert_array_equal(columns, [[1.0, 2.0, 3.0, 4.0], [2.0, 8.0, 18.0, 32.0]])
    np.testing.assert_allclose(obj, weight @ pred)
    np.testing.assert_allclose(grad, weight @ columns)
