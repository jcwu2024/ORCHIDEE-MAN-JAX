from types import SimpleNamespace as Obj

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_pair_objective as obj
from research.monthly_coarse_graining import projection_fit, shared_score, training_probe


def test_paired_calendar_scales_and_unsmoothed_errors():
    rng = np.random.default_rng(47)
    truth = rng.normal(size=(730, 6))
    truth[:, 0] = 0
    obs, target, ref = (rng.normal(size=truth.shape) for _ in range(3))
    x = shared_score.score(dict(base=truth, arm=target), dict(base=ref, arm=obs))
    for base, pr, ph in ((True, ref, truth), (False, obs, target)):
        z, (actual, delta, scales) = obj.pair(pr, ph, ref, truth, base)
        want = list((x["trajectory"]["base"] if base else x["response"]["arm"]).values())
        np.testing.assert_allclose(actual, list(x["trajectory"]["base" if base else "arm"].values()), atol=1e-12)
        np.testing.assert_allclose(scales, list(x["scale"].values()), atol=1e-12)
        np.testing.assert_allclose(delta, want, atol=1e-12)
        np.testing.assert_allclose(z, np.mean(np.sqrt(np.square(want) + 0.01**2) - 0.01), atol=1e-12)
    with pytest.raises(ValueError):
        obj.periods(obs[:-1])


def test_order_fixed_and_total_exposure():
    sites = {f"s{i:02d}": 24 if i % 8 == 0 else 6 for i in range(58)}
    a = obj.schedule(sites, 43)
    assert a == obj.schedule(dict(reversed(list(sites.items()))), 43)
    assert a != obj.schedule(sites, 71)
    assert sum(sites[k] for _, rows in a for k, _ in rows) == 9840
    for epoch in range(1, 5):
        tasks = [r for i, r in a if i == epoch]
        assert sorted(r[0][0] for r in tasks) == sorted(sites)
        assert all(tuple(k for _, k in r) == obj.ARMS and len(set(s for s, _ in r)) == 1 for r in tasks)


def test_pair_zero_error_and_common_shift():
    y = jnp.zeros((365, 6), dtype=jnp.float64)
    z = jnp.full_like(y, 0.3)

    def loss(a, b):
        return obj.pair(a, y, b, y, False)[0]

    assert np.all(np.isfinite(jax.grad(loss)(y, y)))
    assert np.max(np.abs(jax.grad(loss)(z, z))) == 0
    p, r = jax.grad(loss, argnums=(0, 1))(z, y)
    assert np.max(np.abs(p)) > 0.01
    np.testing.assert_allclose(p, -r, atol=1e-12)
    assert np.all(p[:-1, 2:4] == 0) and np.all(p[-1, 2:4] != 0)


def test_adjoint_includes_both_sides_and_uses_original_on_every_arm(monkeypatch):
    rng = np.random.default_rng(90)
    features = jnp.array(rng.normal(size=(5, 365, 6, 3)))
    teacher = jnp.array(rng.normal(size=(5, 365, 6)))
    p = jnp.array([0.2, -0.5, 0.3])
    v = jnp.array([0.3, 0.4, -0.7])

    def fake_unroll(p, norm, site, column, params, days, block):
        carbon = Obj(valid=jnp.array(True), balance=jnp.array(0.0))
        return None, (Obj(obs=features[params] @ p, carbon=carbon), None)

    def fake_original(d, pred, target, norm):
        return jnp.mean(d.obs**2), (jnp.zeros(15), jnp.zeros(8))

    monkeypatch.setattr(training_probe, "unroll", fake_unroll)
    monkeypatch.setattr(projection_fit, "original", fake_original)

    def full(p, flags):
        x = features @ p
        scores = [obj.pair(x[i], teacher[i], x[0], teacher[0], i == 0)[0] for i in range(5)]
        return jnp.mean(x**2) + flags[0] * scores[0] + flags[1] * sum(scores[1:]) / 4

    grad = obj.kernels()[1]
    for mode, coef in obj.COEFFICIENTS.items():
        flags = jnp.array(coef, dtype=p.dtype)
        adj = jnp.zeros_like(teacher[0])
        grads, rows = [None] * 5, [None] * 5
        for i in (1, 2, 3, 4, 0):
            (_, (_, orig, _, _, term, (a, e, _))), (g, cot) = grad(
                p, None, None, None, i, None, Obj(obs=teacher[i]), features[0] @ p, teacher[0], adj, i == 0, flags
            )
            rows[i] = dict(loss=float(orig), term=float(term), trajectory=a, error=e)
            grads[i] = g
            adj += cot
        g = obj.average(grads)
        np.testing.assert_allclose(obj.metrics(rows, mode)["loss"], full(p, flags), rtol=1e-12)
        np.testing.assert_allclose(g, jax.grad(full)(p, flags), atol=1e-12)
        fd = (full(p + v * 1e-6, flags) - full(p - v * 1e-6, flags)) / 2e-6
        np.testing.assert_allclose(g @ v, fd, atol=1e-8)
        assert bool(jnp.linalg.norm(adj) > 0) == bool(coef[1])
