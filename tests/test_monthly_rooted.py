import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import daily_fit, root_replay
from research.monthly_coarse_graining import rooted_boundary as b


def test_learned_gate_propagates_unchanged_root_recurrence():
    with jax.enable_x64(True):
        rng = np.random.default_rng(21)
        roots = np.r_[0, np.ones(10) / 10]
        wet = rng.standard_normal((48, 11))
        wet[2:5, :] = -2.0
        amount = rng.uniform(0.01, 1.0, (48, 11))
        r, h, g, gate, profile = b.uptake(roots, wet, amount)
        expected = root_replay.day(roots, jnp.where(wet > 0, amount, 0.0))
        jax.tree.map(np.testing.assert_array_equal, (r, h, g), expected)
        np.testing.assert_array_equal(gate > 0, h > 0)
        np.testing.assert_array_equal(profile > 0, wet > 0)
        assert np.all(np.asarray(h)[2:5] == 0.0) and r[0] == 0.0


def test_soil_moisture_gradient_away_from_threshold():
    with jax.enable_x64(True):
        roots = jnp.r_[0.0, jnp.ones(10) / 10]
        logits = jnp.ones((48, 11))

        def loss(amount):
            y = b.uptake(roots, logits, jnp.full_like(logits, amount))
            return y[1].mean() + y[2].mean()

        x, h = 0.4, 1e-5
        np.testing.assert_allclose(jax.grad(loss)(x), (loss(x + h) - loss(x - h)) / (2 * h), rtol=1e-9)


def test_checkpoint_and_sequence_continuation(tmp_path):
    with jax.enable_x64(True):
        config = dict(seed=4, width=5, memory=6)
        p = b.initialize(**config)

        def scale(n):
            return net.Scale(np.zeros(n), np.ones(n))

        norm = net.Norm(
            scale(13), net.Scale(np.float64(0.0), np.float64(0.001)), net.Scale(np.full(11, 295.0), np.ones(11))
        )
        path = tmp_path / "state.npz"
        digest = daily_fit.save(path, p, norm)
        p2, norm2 = b.restore(path, digest, config)
        jax.tree.map(np.testing.assert_array_equal, (p, norm), (p2, norm2))
        s = daily_fit.Sample(
            jnp.zeros(47), jnp.zeros((4, 48, 13)), jnp.full((4, 48), 0.018), jnp.ones((4, 8)), None, None, None
        )
        roots = jnp.r_[0.0, jnp.ones(10) / 10]
        resets = jnp.array([True, False, True, False])
        initial = jnp.float64(0.5)
        y = b.prescribed(p, norm, s, roots, initial, resets)
        code = net.encode(p2, norm2, s.weather)
        memory = jnp.tanh(net.dense(p2["initial"], s.initial))
        prior = initial
        r = roots
        for d in range(4):
            memory, pred = b.decode(
                p2,
                norm2,
                memory,
                roots if resets[d] else r,
                prior,
                s.plant[d],
                jax.tree.map(lambda a: a[d], code),
                s.qair[d],
            )
            r, prior = pred.roots, pred.end.humrel[-1]
            jax.tree.map(lambda a, c: np.testing.assert_allclose(a[d], c, rtol=1e-11, atol=1.0e-12), y, pred)
