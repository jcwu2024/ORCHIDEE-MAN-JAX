"""Network time ordering, dry gate, and numeric checkpoints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_boundary as b
from research.monthly_coarse_graining import daily_fit as fit


def norm():
    return b.Norm(
        b.Scale(jnp.zeros(13), jnp.ones(13)),
        b.Scale(jnp.array(0.0), jnp.array(0.001)),
        b.Scale(jnp.full(11, 298.0), jnp.full(11, 3.0)),
    )


def test_half_hour_shift_does_not_lag_growth_or_soil():
    a = jnp.arange(96.0).reshape(2, 48)
    fields = b.Fields(a, a + 100, a + 200, a[..., None], a[..., None] + 300)
    result = b.inlet(fields, jnp.array([-1.0, 47.0]), jnp.array([99.0, 147.0]))
    np.testing.assert_array_equal(result.humrel, a - 1)
    np.testing.assert_array_equal(result.qsurf, a + 99)
    for actual, expected in zip(result[2:], fields[2:], strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_no_future_day_and_equivalent_online_memory():
    with jax.enable_x64():
        p = b.initialize(5, 8, 12)
        scale = norm()
        x = jnp.asarray(np.random.default_rng(8).normal(size=(3, 48, 13)))
        initial = jnp.linspace(0.01, 0.5, 47)
        plants = jnp.ones((3, 8))
        q = jnp.full((3, 48), 0.02)
        simulate = jax.jit(b.prescribed)
        ref = simulate(p, scale, initial, x, q, plants)
        late = simulate(p, scale, initial, x.at[2].set(5.0), q, plants.at[2].set(0.9))
        for a, c in zip(jax.tree.leaves(ref), jax.tree.leaves(late), strict=True):
            np.testing.assert_array_equal(a[:2], c[:2])
        code = b.encode(p, scale, x)
        m = jnp.tanh(b.dense(p["initial"], initial))
        for i in range(3):
            m, row = b.decode(p, scale, m, plants[i], jax.tree.map(lambda a: a[i], code), q[i])
            for z, v in zip(jax.tree.leaves(ref), jax.tree.leaves(row), strict=True):
                np.testing.assert_allclose(z[i], v, rtol=1.0e-12, atol=1.0e-13)
        assert np.all((ref.end.humrel >= 0) & (ref.end.humrel <= 1))
        np.testing.assert_allclose(ref.roots.sum(axis=-1), 1.0)
        assert ref.end.stempdiag.shape == (3, 48, 11)


def test_dry_suppression_has_its_own_supervision_and_no_fake_gradient():
    with jax.enable_x64():
        p = b.initialize(7, 5, 6)
        m = jnp.zeros(6)

        def output(bias):
            w, offset = p["out"]
            return b.emit(
                dict(p, out=(w, offset.at[0].set(bias))),
                norm(),
                m,
                m,
                jnp.zeros(8),
                jnp.zeros((48, 5)),
                jnp.full(48, 0.015),
            )

        off = output(-10.0)
        np.testing.assert_array_equal(off.end.humrel, 0)
        assert jax.grad(lambda t: output(t).end.humrel.sum())(-10.0) == 0.0

        def loss(t):
            return fit.loss_terms(output(t), off.end, norm(), off.moisture, off.roots).sum()

        assert np.isfinite(loss(-10.0)) and jax.grad(loss)(1.0) > 0


def test_checkpoint_shape_hash_and_normalization(tmp_path):
    with jax.enable_x64():
        cfg = dict(seed=17, width=5, memory=8)
        p = b.initialize(**cfg)
        path = tmp_path / "w.npz"
        digest = fit.save(path, p, norm())
        jax.tree.map(np.testing.assert_array_equal, (p, norm()), fit.restore(path, digest, cfg))
        with pytest.raises(ValueError, match="checkpoint leaf"):
            fit.restore(path, digest, dict(cfg, width=6))
        with pytest.raises(ValueError, match="changed"):
            fit.restore(path, "wrong", cfg)
        bad = norm()._replace(humidity=b.Scale(jnp.array(0.0), jnp.array(0.0)))
        digest = fit.save(tmp_path / "bad.npz", p, bad)
        with pytest.raises(ValueError, match="normalizer"):
            fit.restore(tmp_path / "bad.npz", digest, cfg)
