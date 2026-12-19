import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import packed_roots as packed
from research.monthly_coarse_graining import rooted_boundary as reference


def check(a, b):
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0, equal_nan=True)
        np.testing.assert_array_equal(np.asarray(x) == 0.0, np.asarray(y) == 0.0)
    np.testing.assert_array_equal(a[3] > 0, b[3] > 0)
    np.testing.assert_array_equal(a[1] > 1e-8, b[1] > 1e-8)
    np.testing.assert_array_equal(a[4], b[4])


def compare(roots, wet, amount):
    a = jax.jit(reference.uptake)(roots, wet, amount)
    b = jax.jit(packed.uptake)(roots, wet, amount)
    check(a, b)
    return a, b


def derivatives(roots, wet, amount):
    primals = (roots, wet, amount)
    direction = tuple(jnp.linspace(-0.01, 0.02, x.size).reshape(x.shape) for x in primals)
    reference_jvp = jax.jit(lambda x, dx: jax.jvp(reference.uptake, x, dx))
    packed_jvp = jax.jit(lambda x, dx: jax.jvp(packed.uptake, x, dx))
    a, da = reference_jvp(primals, direction)
    b, db = packed_jvp(primals, direction)
    check(a, b)
    for x, y in zip(da, db, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
    cotangent = tuple(jnp.linspace(-0.05, 0.04, x.size).reshape(x.shape) for x in a)

    def pull(fn, x, c):
        return jax.vjp(fn, *x)[1](c)

    da = jax.jit(lambda x, c: pull(reference.uptake, x, c))(primals, cotangent)
    db = jax.jit(lambda x, c: pull(packed.uptake, x, c))(primals, cotangent)
    for x, y in zip(da, db, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def test_prefix_selection_dry_retention_top_layer_and_exact_zero_amount():
    with jax.enable_x64():
        # Nonzero top root is outside the normal physical domain, but the
        # general uptake interface must still match its original growth.
        roots = jnp.r_[0.1, 0.2, 0.3, 0.4, jnp.zeros(7)]
        wet = -jnp.ones((48, 11)).at[0, :].set(1.0)
        wet = wet.at[0, 0].set(1.0)
        wet = wet.at[1, 1:4].set(0.5)
        wet = wet.at[3, 2:5].set(0.8)
        wet = wet.at[47, :].set(1.0)
        amount = jnp.full_like(wet, 0.4)
        amount = amount.at[1, 1:4].set(jnp.array([0.8, 0.0, 1.0]))
        _, (end, h, g, gate, profile) = compare(roots, wet, amount)
        assert h[0] == 0.0 and g[0] > 0.0  # top contributes to growth only
        assert gate[1] > 0.0 and profile[1, 2] == 0.0
        np.testing.assert_array_equal(end, jnp.r_[0.0, 0.0, 0.0, 1.0, jnp.zeros(7)])
        derivatives(roots, wet, amount)


def test_all_dry_and_zero_entering_support():
    with jax.enable_x64():
        roots = jnp.r_[0.0, jnp.ones(10) / 10]
        wet = -jnp.ones((48, 11))
        amount = jnp.full_like(wet, 0.5)
        _, b = compare(roots, wet, amount)
        np.testing.assert_array_equal(b[0], roots)
        np.testing.assert_array_equal(b[1], 0.0)
        derivatives(roots, wet, amount)
        _, b = compare(jnp.zeros(11), -wet, amount)
        assert jnp.all(jnp.isneginf(b[3]))
        np.testing.assert_array_equal(b[0], jnp.zeros(11))


def test_tiny_support_fallback_and_exact_pcent_edges():
    with jax.enable_x64():
        roots = jnp.r_[0.0, jnp.ones(10) / 10]
        wet = jnp.ones((48, 11))
        amount = jnp.full_like(wet, 0.8)
        # The first normalized stress can erase a tiny root when division
        # rounds into a subnormal. Later positive moisture must not revive it.
        amount = amount.at[0, 1].set(np.finfo(np.float64).tiny)
        amount = amount.at[1, 2].set(np.nextafter(0.0, 1.0))
        amount = amount.at[2, 3].set(0.0)
        compare(roots, wet, amount)
        assert bool(jax.jit(packed._hazard)(amount, jnp.clip(amount / packed.PCENT, 0, 1)))


def test_marginal_normalization_preserves_source_jvp_cancellation():
    with jax.enable_x64():
        # A single rooted layer and one marginal wet interval reproduce
        # the quotient-rule cancellation seen in the archived 109 day 64.
        roots = jnp.zeros(11).at[7].set(1.0)
        wet = jnp.full((48, 11), -1.0).at[18, 7].set(1.0)
        amount = jnp.zeros((48, 11)).at[18, 7].set(2.7840231178994455e-9)
        direction = (
            jnp.zeros_like(roots),
            jnp.zeros_like(wet),
            jnp.zeros_like(amount).at[18, 7].set(-0.00904877292741797),
        )

        def tangent(fn):
            return jax.jit(lambda r, w, a, d: jax.jvp(fn, (r, w, a), d)[1])(roots, wet, amount, direction)

        a, b = tangent(reference.uptake), tangent(packed.uptake)
        for u, v in zip(a, b, strict=True):
            np.testing.assert_allclose(u, v, atol=1e-10, rtol=0)


def test_source_fallback_remains_independent_when_the_decoder_dispatch_changes(monkeypatch):
    with jax.enable_x64():
        roots = jnp.r_[0.0, jnp.ones(10) / 10]
        wet = jnp.ones((48, 11))
        amount = jnp.full_like(wet, 0.7).at[2, 5].set(1e-10)
        expected = jax.jit(reference.uptake)(roots, wet, amount)
        monkeypatch.setattr(reference, "uptake", packed.uptake)
        actual = jax.jit(packed.uptake)(roots, wet, amount)
        check(expected, actual)


def test_random_sparse_masks_forward_and_local_ad():
    with jax.enable_x64():
        rng = np.random.default_rng(4521)
        roots = rng.uniform(0.1, 1, (16, 11))
        roots[:, 0] = 0
        roots[rng.uniform(size=roots.shape) < 0.25] = 0
        roots /= roots.sum(axis=1, keepdims=True)
        wet = rng.normal(size=(16, 48, 11))
        amount = rng.uniform(0.05, 1.0, wet.shape)
        wet[:, 16:22] = -1
        amount[:, 9:11] = 0.0
        a = jax.jit(jax.vmap(reference.uptake))(roots, wet, amount)
        b = jax.jit(jax.vmap(packed.uptake))(roots, wet, amount)
        check(a, b)
        derivatives(jnp.asarray(roots[0]), jnp.asarray(wet[0]), jnp.asarray(amount[0]))
