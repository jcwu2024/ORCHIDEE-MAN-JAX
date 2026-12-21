from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol
from research.monthly_coarse_graining import bridge_nodes_diagnostics as d
from research.monthly_coarse_graining import compact_water


class Grid(NamedTuple):
    dz: object
    dh: object
    zz: object


def grid():
    dz = jnp.asarray(np.r_[0.0, 2.0 ** np.arange(10)] * (2000.0 / 1023.0))
    return Grid(dz, (dz + jnp.r_[dz[1:], 0.0]) / 2, jnp.cumsum(dz))


def roots():
    weights = jnp.asarray(np.r_[0.0, np.arange(1, 11)])
    return weights / weights.sum()


def reference_profile(rows, under, config):
    def one(mc, flag):
        state, h, growth, _, diagnostic = compact_water.moisture_diagnostics(config, mc, roots(), flag)
        return diagnostic.shumdiag[0], state.roots, h, growth

    return jax.jit(jax.vmap(one))(rows, under)


def check_profiles(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(actual > 0, expected > 0)
    np.testing.assert_array_equal(actual == 1, expected == 1)
    print("profile_max_abs", float(np.max(abs(actual - expected))))


def test_profile_matches_source_random_and_strict_thresholds():
    config = grid()
    rng = np.random.default_rng(43)
    wilt, field = hydrol.USDA_MCW[1], hydrol.USDA_MCF[1]
    thresholds = [wilt, wilt + hydrol.USDA_PCENT[1] * (field - wilt), field, hydrol.USDA_MCS[1]]
    edges = np.array([x for t in thresholds for x in (np.nextafter(t, 0.0), t, np.nextafter(t, np.inf))])
    # Both relatively wet source-admissible profiles and partial wetness
    # profiles near the original residual and saturation breakpoints.
    rows = np.vstack(
        (
            rng.uniform(wilt, 0.41, (40, 11)),
            rng.uniform(wilt, field, (40, 11)),
            np.repeat(edges[:, None], 11, axis=1),
            np.tile([wilt, field, wilt, wilt, field, wilt, field, wilt, field, wilt, field], (2, 1)),
            np.full((2, 11), 0.0568),
        )
    )
    under = np.all(rows < hydrol.USDA_MCR[1], axis=-1)
    expected, _, _, _ = reference_profile(rows, under, config)
    actual = jax.jit(d.profile)(rows, config.dz)
    check_profiles(actual, expected)
    shaped = rows.reshape(2, -1, 11)
    check_profiles(jax.jit(d.profile)(shaped, config.dz), expected.reshape(shaped.shape))
    check_profiles(jax.jit(jax.vmap(d.profile, in_axes=(0, None)))(rows, config.dz), expected)


def test_source_post_smoothing_below_residual_is_zero():
    config = grid()
    wilt = hydrol.USDA_MCR[1]
    raw = np.stack(
        (np.full(11, 0.04), np.linspace(0.03, 0.12, 11), np.full(11, wilt), np.full(11, np.nextafter(wilt, 0)))
    )
    smoothed = hydrol.hydrol_soil_smooth_under_mcr(
        mc=raw, mcr=jnp.asarray([wilt]), dz_mm=config.dz, zmaxh_m=2.0, mask_soiltile=jnp.ones(len(raw))
    )
    expected, _, _, _ = reference_profile(smoothed.mc, smoothed.is_under_mcr, config)
    actual = jax.jit(d.profile)(smoothed.mc, config.dz)
    assert bool(smoothed.is_under_mcr[0])
    assert bool(jnp.all(smoothed.mc[0] < wilt))
    np.testing.assert_array_equal(actual[0], 0.0)
    check_profiles(actual, expected)


def physical_sequence(mc, annual, config):
    def step(last, values):
        flag = jnp.all(values < hydrol.USDA_MCR[1])
        state, h, g, _, out = compact_water.moisture_diagnostics(config, values, last, flag)
        return state.roots, (out.shumdiag[0], h, g)

    def day(last, inputs):
        rows, year = inputs
        entry = jnp.where(year, roots(), last)
        end, (profile, h, g) = jax.lax.scan(step, entry, rows)
        return end, (profile, end, h, g)

    _, values = jax.lax.scan(day, roots(), (mc, annual))
    return d.Replay(*values)


def test_replay_preserves_root_loss_and_annual_reset():
    config = grid()
    # Dry several consecutive layers on day 0, rewet without resetting on
    # day 1, and then cross a synthetic source-year boundary before drying.
    mc = np.full((4, 48, 11), 0.064)
    mc[0, :, :5] = hydrol.USDA_MCR[1]
    mc[1] = 0.1
    mc[2] = 0.1
    mc[3] = 0.0568
    annual = jnp.array([True, False, True, False])
    actual = jax.jit(d.replay)(mc, config.dz, roots(), annual)
    expected = jax.jit(physical_sequence)(mc, annual, config)
    check_profiles(actual.profile, expected.profile)
    np.testing.assert_allclose(actual.roots, expected.roots, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(actual.roots > 0, expected.roots > 0)
    np.testing.assert_allclose(actual.h, expected.h, atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual.growth, expected.growth, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(actual.h > 1e-8, expected.h > 1e-8)
    np.testing.assert_array_equal(actual.growth > 0, expected.growth > 0)
    print(
        "replay_max_abs",
        {k: float(np.max(abs(getattr(actual, k) - getattr(expected, k)))) for k in ("roots", "h", "growth")},
    )
    assert np.count_nonzero(actual.roots[0]) < np.count_nonzero(actual.roots[2])
    np.testing.assert_array_equal(actual.roots[0] > 0, actual.roots[1] > 0)
    np.testing.assert_array_equal(actual.roots[2], actual.roots[3])
    np.testing.assert_array_equal(actual.h[3], 0.0)


def test_c3_gate_near_adjacent_representable_node_values():
    config = grid()
    wilt, field = hydrol.USDA_MCW[1], hydrol.USDA_MCF[1]
    middle = wilt + hydrol.USDA_PCENT[1] * (field - wilt) * 1e-8
    adjacent = [middle]
    lower = upper = middle
    for _ in range(3):
        lower = np.nextafter(lower, 0.0)
        upper = np.nextafter(upper, np.inf)
        adjacent.extend((lower, upper))
    # The source gate compares computed supply. Extend the representable
    # node samples on both sides to cover the actual crossing after integration.
    values = np.resize(adjacent, 48)
    mc = np.broadcast_to(values[None, :, None], (1, 48, 11)).copy()
    annual = jnp.array([True])
    actual = jax.jit(d.replay)(mc, config.dz, roots(), annual)
    expected = jax.jit(physical_sequence)(mc, annual, config)
    check_profiles(actual.profile, expected.profile)
    np.testing.assert_allclose(actual.h, expected.h, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(actual.h > 1e-8, expected.h > 1e-8)
    assert np.any(expected.h > 1e-8) and np.any(expected.h <= 1e-8)
    print(
        "near_gate_min_max_h",
        float(np.min(expected.h)),
        float(np.max(expected.h)),
        "max_abs_difference",
        float(np.max(abs(actual.h - expected.h))),
    )


def test_profile_gradients_interior_and_clipped_branches():
    config = grid()
    mc = jnp.linspace(0.060, 0.066, 11)
    dz = np.asarray(config.dz)
    expected = np.eye(11) * 0.75
    expected[0, 1] = expected[-1, -2] = 0.25
    for k in range(1, 10):
        expected[k, k - 1] = 0.25 * dz[k] / (dz[k] + dz[k + 1])
        expected[k, k + 1] = 0.25 * dz[k + 1] / (dz[k] + dz[k + 1])
    expected /= hydrol.USDA_MCF[1] - hydrol.USDA_MCW[1]
    fn = jax.jit(d.profile)
    forward = jax.jacfwd(fn)(mc, config.dz)
    reverse = jax.jacrev(fn)(mc, config.dz)
    np.testing.assert_allclose(forward, expected, atol=1e-10, rtol=1e-11)
    np.testing.assert_allclose(reverse, expected, atol=1e-10, rtol=1e-11)
    direction = jnp.sin(jnp.arange(11))
    eps = 1e-6
    finite = (fn(mc + eps * direction, config.dz) - fn(mc - eps * direction, config.dz)) / (2 * eps)
    np.testing.assert_allclose(forward @ direction, finite, atol=1e-7, rtol=1e-8)
    print(
        "profile_gradient_max_abs",
        float(np.max(abs(forward - expected))),
        "profile_finite_difference_max_abs",
        float(np.max(abs(forward @ direction - finite))),
    )
    for value in (0.056, 0.2):
        gradient = jax.grad(lambda x: fn(x, config.dz).sum())(jnp.full(11, value))
        np.testing.assert_array_equal(gradient, 0.0)


def test_continuous_replay_gradient_and_shapes():
    config = grid()
    mc = jnp.broadcast_to(jnp.linspace(0.061, 0.065, 11), (1, 48, 11))
    annual = jnp.array([True])

    def objective(x):
        out = d.replay(x, config.dz, roots(), annual)
        return (out.h + out.growth).mean()

    direction = jnp.cos(jnp.arange(mc.size).reshape(mc.shape))
    fn = jax.jit(objective)
    derivative = jax.jvp(fn, (mc,), (direction,))[1]
    backward = (jax.grad(fn)(mc) * direction).sum()
    eps = 1e-6
    finite = (fn(mc + eps * direction) - fn(mc - eps * direction)) / (2 * eps)
    np.testing.assert_allclose(derivative, backward, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(derivative, finite, atol=1e-7, rtol=1e-7)
    print("replay_gradient_finite_difference", float(abs(derivative - finite)))
    with pytest.raises(ValueError, match="11 source distances"):
        d.profile(jnp.zeros(10), config.dz)
    with pytest.raises(ValueError, match="boolean source-year"):
        d.replay(mc, config.dz, roots(), jnp.ones(1))
