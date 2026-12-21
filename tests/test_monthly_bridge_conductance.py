import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import bridge_conductance as b
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import rooted_boundary


def toy(n=3):
    rng = np.random.default_rng(72)
    shape = (n, 5, 48)
    layers = (*shape, 11)
    p = b.initialize(43)
    norm = net.Norm(net.Scale(np.zeros(13), np.ones(13)), None, None)
    first = b.First(
        np.ones(layers),
        rng.uniform(0.1, 0.6, layers),
        rng.uniform(size=shape),
        rng.uniform(size=shape),
        rng.normal(size=shape),
        rng.uniform(-0.05, 1, shape),
    )
    plant = rng.uniform(size=(n, 5, 8))
    plant[..., 7] = np.arange(n)[:, None] % 365 == 0
    x = b.Inputs(rng.normal(size=(n, 48, 13)), plant, first, np.r_[0, np.full(10, 0.1)])
    return p, norm, x


def test_order_exposures_and_rate():
    a = list(b.schedule(43))
    assert b.SPLIT == 1856 and b.STEPS == 2320
    assert a == list(b.schedule(43)) and a != list(b.schedule(71))
    assert sum(len(order) for _, _, order in a) == 2320
    assert sum(length * 5 * len(order) for _, length, order in a) == 6774400
    for _, length, order in a:
        assert sorted(order) == [(s, t) for s in range(58) for t in range(0, 1460, length)]
    assert float(b.rate(1855)) == 0.001 and float(b.rate(1856)) == 0.00025


def test_bound_and_shift_include_extremes_and_exact_zero_control():
    x = jnp.array([-1e7, -1.0, 0.0, 0.25, 1.0, 1e7])
    expected = 4.0 / (1 + (x / 0.25) ** 2)
    np.testing.assert_allclose(jax.vmap(jax.grad(b.bounded))(x), expected, rtol=1e-13)
    assert np.max(abs(b.bounded(x))) < np.pi / 2
    a = jnp.array([0.0, 0.2, 0.5, 0.9, 1.0])
    for sign in (-1.0, 1.0):
        y = b.odds_shift(a, jnp.full_like(a, sign * 1e3))
        assert np.isfinite(y).all() and y[0] == 0 and y[-1] == 1
    np.testing.assert_array_equal(b.odds_shift(a, jnp.zeros_like(a)), a)
    np.testing.assert_allclose(
        jax.grad(lambda shift: b.odds_shift(a, shift).sum())(jnp.zeros_like(a)), a * (1.0 - a), atol=1e-15
    )
    _, _, z = toy(1)
    row = jax.tree.map(lambda v: jnp.asarray(v[0, 0]), z.first)
    raw = jnp.zeros((48, 24))
    out = b.correct(row, raw, z.reset)
    roots, h, g, _, pr = rooted_boundary.uptake(z.reset, row.wet, row.amount)
    for actual, want in zip((out.roots, out.h, out.growth, out.profile), (roots, h, g, pr), strict=True):
        np.testing.assert_array_equal(actual, want)


def test_mask_and_arm_separation_and_future_days():
    p, norm, x = toy()
    predict = jax.jit(b.predict)
    changed = x._replace(first=x.first._replace(gs=x.first.gs.copy()))
    changed.first.gs[1, 1] = 1e7
    masked = predict(p, norm, x, False)
    other = predict(p, norm, changed, False)
    jax.tree.map(np.testing.assert_array_equal, masked, other)
    a = predict(p, norm, x, True)
    q = predict(p, norm, changed, True)
    for t, u in zip(a, q, strict=True):
        np.testing.assert_array_equal(t[0], u[0])
        np.testing.assert_array_equal(t[:, [0, 2, 3, 4]], u[:, [0, 2, 3, 4]])
    assert np.max(abs(a.dq[1, 1] - q.dq[1, 1])) > 1e-7
    assert np.max(abs(a.dq[2, 1] - q.dq[2, 1])) > 1e-8
    assert np.all(q.dq >= 0)
    assert np.all(q.roots[..., 0] == 0)


def test_annual_support_losses_and_contrast():
    n = 365
    roots = jnp.tile(jnp.array([0.0] + [0.1] * 10), (n, 5, 1))
    h = jnp.full((n, 5, 48), 0.5)
    a = jnp.full((*h.shape, 11), 0.4)
    pred = b.Output(h, h, a, roots, h, h, jnp.ones_like(a), a, jnp.ones_like(h))
    y = b.Target(h, h, a, roots, h, h)
    terms, extra, miss = b.losses(pred, y, roots[0, 0])
    assert np.isfinite(terms).all() and int(miss) == 0 and np.all(extra == 0)
    _, extra, miss = b.losses(pred._replace(dq=h.at[:, 0].add(0.2)), y, roots[0, 0])
    np.testing.assert_allclose(extra, [0, 0, 0.02, 0], atol=1e-14)
    assert int(miss) == 0
