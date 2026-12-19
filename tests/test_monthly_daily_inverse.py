import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_assess as score
from research.monthly_coarse_graining import daily_inverse as twin
from research.monthly_coarse_graining import daily_joint as joint


def test_months_use_calendar_and_stocks_are_endpoints():
    with jax.enable_x64():
        a = jnp.zeros((730, 6)).at[:, 0].set(jnp.arange(730.0)).at[:, 1].set(7.0)
        a = a.at[:, 4].set(2.0).at[:, 5].set(0.5)
        a = a.at[364, 2:4].set(jnp.array([100.0, 20.0])).at[-1, 2:4].set(jnp.array([110.0, 22.0]))
        y = np.asarray(twin.observe(a)).reshape((2, 26))
        np.testing.assert_array_equal(y[:, 0], [15.0, 380.0])
        np.testing.assert_array_equal(y[:, 1], [44.5, 409.5])
        np.testing.assert_array_equal(y[:, 12:24], 2.5)
        np.testing.assert_array_equal(y[:, 24:], [[100.0, 20.0], [110.0, 22.0]])
        assert (twin.normalize(y.ravel()) > 0).all()
        np.testing.assert_array_equal(joint.carbon_terms(a, a), 0.0)
        f = joint.carbon_terms(a.at[364, 3].add(1), a)
        assert not f[:3].any() and np.all(f[3:] > 0)
        g = joint.carbon_terms(a.at[2, 0].add(0.1).at[34, 0].add(-0.1), a)
        assert g[0] > 0 and g[1] > 0 and abs(g[2]) < 1.0e-20
        with pytest.raises(ValueError):
            twin.observe(a[:-1])


def test_fused_jacobian_projection_and_counted_bounded_solve():
    with jax.enable_x64():

        def linear(q):
            return jnp.broadcast_to(jnp.array([q[0], 0.0, q[2], q[3], q[1], 0.0]), (365, 6))

        matrix = jax.jit(twin.matrix(linear))
        calls = []

        def counted(q):
            calls.append(q.copy())
            return matrix(q), dict(cpu_s=0.1, wall_s=0.1)

        truth = np.array([1.1, 0.85, 0.94, 1.08])
        target, jac = matrix(truth)
        assert jac.shape == (26, 4)
        sig = np.full(26, 0.05)
        result = twin.solve(counted, np.asarray(target), sig, np.ones(4), 20)
        np.testing.assert_allclose(result["q"], truth, rtol=1.0e-8)
        assert result["executions"] == result["residual_requests"] == len(calls)
        assert result["history"][0]["diagnostic"]["rank"] == 4
        assert twin.condition(np.zeros((5, 4)))["condition"] is None
        with pytest.raises(ValueError, match="error scales"):
            twin.solve(counted, np.asarray(target), sig * 0, np.ones(4), 20)


def test_score_reports_temporal_extrapolation_and_first_switch():
    a = np.ones((730, 6))
    b = a.copy()
    b[365:, 0] = 0.0
    b[-1, 2] = 2.0
    r = score.scores(a, b, [365])["periods"]
    assert r["before_365"]["false_zeros"] == 0
    assert r["after_365"]["false_zeros"] == 365
    assert r["after_365"]["metrics"]["AGB"]["percent"] == 100.0
    z = {k: np.ones((5, 48)) for k in ("humrel", "transpir", "active", "roots")}
    different = {k: v.copy() for k, v in z.items()}
    different["roots"][3, 2] = 0
    different["humrel"][4, 1] = 0
    e = score.events(z, different)
    assert e["first_root_support_day_layer"] == [4, 3]
    assert e["first_supply_day_slot"] == [5, 2]
