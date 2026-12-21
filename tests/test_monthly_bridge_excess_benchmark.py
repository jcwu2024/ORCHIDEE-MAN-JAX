import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import bridge_excess_benchmark as speed


def test_log_parameter_jvp_and_projection(monkeypatch):
    a = jnp.arange(312, dtype=float).reshape(78, 4) / 100
    base = jnp.asarray([10.0, 0.1, 3.0, 5.0])
    point = jnp.zeros(4)

    def observe(x, p):
        return a @ (p * jnp.exp(x))

    monkeypatch.setattr(speed, "forward", observe)
    y, jac = speed.matrix(point, base)
    np.testing.assert_allclose(y, a @ base, rtol=1e-6)
    np.testing.assert_allclose(jac, a * base, rtol=1e-6)
    v = jnp.linspace(0.5, 1.5, 78) / 78
    value, gradient = speed.reverse(point, v, base)
    np.testing.assert_allclose(value, v @ y, rtol=2e-6)
    np.testing.assert_allclose(gradient, jac.T @ v, rtol=2e-6)


def test_every_timed_model_is_measured_in_both_positions():
    class Cache:
        def build(self, key, fn, *args):
            return key, dict(reused=False)

        def call(self, exe, *args):
            return np.zeros(4), dict(cpu_s=1.0, wall_s=1.25)

    records = {m: dict(builds={}, timings={}) for m in speed.MODES}
    speed.measure(Cache(), records, speed.MODES, {m: () for m in speed.MODES}, np.ones(78))
    for r in records.values():
        assert len(r["timings"]) == 3
        for v in r["timings"].values():
            assert len(v["measurements"]) >= 5
            assert np.mean([x["position"] for x in v["measurements"]]) == 0.5
            assert v["cpu_s"] == dict(low=1, median=1, high=1)
            assert v["wall_s"]["median"] == 1.25


def test_old_and_new_take_identical_physical_log_changes(monkeypatch):
    monkeypatch.setattr(speed.trace, "trace", lambda s, c, p, *a: p)
    monkeypatch.setattr(speed.live, "forecast", lambda s, c, p, *a: p)
    base = jnp.asarray([4.0, 2.0, 6.0, 1.0])
    logs = jnp.log(jnp.asarray([0.95, 1.1, 0.94, 1.08]))
    f = jax.jit(lambda x: speed.advance(x, None, None, base, None, None, None, None))
    candidate = speed.advance(logs, None, None, base, None, None, None, "head")
    np.testing.assert_allclose(candidate, [3.8, 2.2, 5.64, 1.08], rtol=1e-6)
    np.testing.assert_allclose(candidate, f(logs), rtol=1e-6)
