"""Lightweight checks for the new daily network interfaces and recurrence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import (
    bridge_origin_loss,
    checked_fit,
    daily_fit,
    large_loss,
    root_replay,
    rooted_boundary,
)
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import large_boundary as large


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def normalizer():
    return net.Norm(
        net.Scale(jnp.zeros(13), jnp.ones(13)),
        net.Scale(jnp.float64(0.0), jnp.float64(0.001)),
        net.Scale(jnp.full(11, 295.0), jnp.ones(11)),
    )


@pytest.mark.parametrize(
    "architecture,count,memory", [("m48", 34512, 48), ("m96", 75504, 96), ("wide", 261424, 160), ("lstm", 343424, 448)]
)
def test_parameter_counts_and_original_initialization(architecture, count, memory):
    p = large.initialize(architecture)
    leaves = jax.tree.leaves(p)
    assert sum(a.size for a in leaves) == count
    assert all(a.dtype == jnp.float64 and np.isfinite(a).all() for a in leaves)
    assert large.initial_memory(p, jnp.zeros(47)).shape == (memory,)
    jax.tree.map(np.testing.assert_array_equal, p, large.initialize(architecture, seed=43))
    if architecture in ("m48", "m96"):
        expected = rooted_boundary.initialize(seed=43, width=24, memory=memory)
        jax.tree.map(np.testing.assert_array_equal, p, expected)
    elif architecture == "wide":
        reference = rooted_boundary.initialize(seed=43, width=64, memory=160)
        jax.tree.map(np.testing.assert_array_equal, reference, {k: p[k] for k in reference})
        assert p["refine_extra"][0].shape == (64, 64)
    else:
        assert all(a[1].shape == (112, 448) for a in p["lstm"])
        assert p["lstm"][0][0].shape == (223, 448) and p["lstm"][1][0].shape == (112, 448)
        assert p["profile"][1][0].shape == (64, 22)
        assert p["humidity"][1][0].shape == (64, 1)
        assert p["temperature"][1][0].shape == (64, 11)
        assert p["aux"][0].shape == (112, 11)


def test_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="unknown architecture"):
        large.initialize("invalid")


def sequence(p, norm, s, initial_roots, annual_roots, year, initial_h):
    codes = net.encode(p, norm, s.weather)
    memory = large.initial_memory(p, s.initial)
    roots, h = initial_roots, initial_h
    out = []
    for i in range(len(year)):
        entering = annual_roots if i and year[i] else roots
        memory, pred = large.decode(
            p, norm, memory, entering, h, s.plant[i], jax.tree.map(lambda a: a[i], codes), s.qair[i]
        )
        roots, h = pred.roots, pred.end.humrel[-1]
        expected = root_replay.day(entering, pred.end.shumdiag)
        jax.tree.map(np.testing.assert_array_equal, (roots, pred.end.humrel, pred.end.growth), expected)
        assert pred.end.shumdiag.shape == (48, 11) and pred.end.qsurf.shape == (48,)
        assert pred.end.stempdiag.shape == (48, 11) and pred.moisture.shape == (11,)
        np.testing.assert_array_equal(pred.logit > 0, pred.end.humrel > 0)
        assert np.all(np.asarray(pred.end.qsurf) >= 0)
        out.append(pred)
    return jax.tree.map(lambda *a: jnp.stack(a), *out)


@pytest.mark.parametrize("architecture", large.ARCHITECTURES)
def test_conditional_predictions_keep_root_support_and_canopy_year_flag(architecture):
    p, norm = large.initialize(architecture), normalizer()
    cold_roots = jnp.r_[0.0, 1.0 + 2.79e-10, jnp.zeros(9)]
    annual_roots = jnp.r_[0.0, jnp.ones(10) / 10]
    year = jnp.array([True, False, True, False])
    initial_h = jnp.float64(0.3)
    rng = np.random.default_rng(1)
    s = daily_fit.Sample(
        jnp.asarray(rng.normal(size=47) * 0.1),
        jnp.asarray(rng.normal(size=(4, 48, 13)) * 0.1),
        jnp.full((4, 48), 0.018),
        jnp.full((4, 8), 0.1).at[:, -1].set(year),
        None,
        None,
        None,
    )
    pred = sequence(p, norm, s, cold_roots, annual_roots, year, initial_h)
    s = s._replace(target=pred.end, moisture=pred.moisture, roots=pred.roots)
    np.testing.assert_array_equal(pred.roots[:2, 2:], 0.0)
    assert np.all(np.asarray(pred.roots[2:, 2:]) > 0)

    checked = checkify.checkify(large_loss.conditional)
    err, (loss, (terms, summary)) = checked(p, norm, s, cold_roots, annual_roots, initial_h, year)
    err.throw()
    oracle = rooted_boundary.losses(pred, s.target, norm, s.moisture, s.roots)
    np.testing.assert_allclose(loss, oracle.mean(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(terms, oracle, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(summary, [0, 0])
    if large.is_original(p):
        err, orig = checkify.checkify(bridge_origin_loss.conditional)(
            p, norm, s, cold_roots, annual_roots, initial_h, year
        )
        err.throw()
        jax.tree.map(np.testing.assert_array_equal, orig, (loss, (terms, summary)))
    err, _ = checked(p, norm, s, cold_roots.at[1].add(1e-7), annual_roots, initial_h, year)
    assert "cold root geometry" in err.get()
    err, _ = checked(p, norm, s, cold_roots, annual_roots, initial_h, year.at[0].set(False))
    assert "expected inaugural year flag" in err.get()


@pytest.mark.parametrize("architecture", ("wide", "lstm"))
def test_conditional_gradient_is_finite_and_matches_directional_difference(architecture):
    p, norm = large.initialize(architecture), normalizer()
    roots = jnp.r_[0.0, jnp.ones(10) / 10]
    year = jnp.array([True, False, True])
    s = daily_fit.Sample(
        jnp.linspace(0, 0.5, 47),
        jnp.full((3, 48, 13), 0.1),
        jnp.full((3, 48), 0.018),
        jnp.full((3, 8), 0.2).at[:, -1].set(year),
        net.Fields(
            jnp.full((3, 48), 0.7),
            jnp.full((3, 48), 0.016),
            jnp.full((3, 48), 0.3),
            jnp.full((3, 48, 11), 296.0),
            jnp.full((3, 48, 11), 0.2),
        ),
        jnp.full((3, 11), 0.2),
        jnp.tile(roots, (3, 1)),
    )

    def loss(p):
        return large_loss.conditional(p, norm, s, roots, roots, jnp.float64(0.2), year)[0]

    checked = jax.jit(checkify.checkify(jax.value_and_grad(checked_fit.preserve_checks(loss))))
    err, (value, grad) = checked(p)
    err.throw()
    assert np.isfinite(value) and all(np.isfinite(x).all() for x in jax.tree.leaves(grad))
    assert all(float(jnp.linalg.norm(g)) > 0.0 for g in jax.tree.leaves(grad))
    direction = jax.tree.map(lambda a: jnp.full_like(a, 0.01), p)

    def move(eps):
        return jax.tree.map(lambda a, d: a + eps * d, p, direction)

    eps = 1e-4
    values = []
    for delta in (-eps, eps):
        err, v = checkify.checkify(loss)(move(delta))
        err.throw()
        values.append(v)
    reverse = sum(jnp.vdot(g, d) for g, d in zip(jax.tree.leaves(grad), jax.tree.leaves(direction), strict=True))
    np.testing.assert_allclose(reverse, (values[1] - values[0]) / (2 * eps), atol=1e-7, rtol=1e-5)
