"""Architecture diagnostics exercise feature dependencies, not fitted accuracy."""

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining.network_cost import ENCODERS, OUTPUT, initialize, inputs, proposals, workload
from research.monthly_coarse_graining.weather_cache import features, make_call


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


@pytest.mark.parametrize("kind", ENCODERS)
def test_daily_outputs_use_only_effective_forcing_prefix(kind):
    p = initialize(kind, 8, "direct", 4, 37)
    w, s, lives, *_ = jax.device_put(inputs(2, 47))
    base = proposals(kind, "direct", p, w, s, lives)
    assert base.shape == (2, 48, OUTPUT)
    revised = proposals(kind, "direct", p, w.at[0, 23:].add(1.0), s, lives)
    np.testing.assert_array_equal(base[1], revised[1])
    np.testing.assert_array_equal(base[0, :23], revised[0, :23])
    assert not np.allclose(base[0, 23], revised[0, 23])
    # A separate negative control has no temporal memory at all.
    earlier = proposals(kind, "direct", p, w.at[0, 6].add(2), s, lives)
    assert bool(np.array_equal(base[0, 7], earlier[0, 7])) == (kind == "row")


def test_correct_matches_online_at_identical_given_boundaries():
    p = initialize("diagonal", 8, "online", 5, 93)
    w, s, lives, *_ = jax.device_put(inputs(2, 74, steps=7))
    direct = proposals("diagonal", "direct", p, w, s, lives)
    online = proposals("diagonal", "online", p, w, s, lives)
    first, second = proposals("diagonal", "correct", p, w, s, lives)
    np.testing.assert_allclose(first, direct, atol=1e-13, rtol=0)
    np.testing.assert_allclose(second, online, atol=1e-13, rtol=0)
    assert not np.allclose(first, second)


def test_local_readout_changes_only_neighboring_interior_faces():
    p = initialize("row", 8, "shared", 4, 5)
    w, s, lives, *_ = jax.device_put(inputs(2, 19, steps=5))
    before = proposals("row", "shared", p, w, s, lives)
    for index in [4, 15]:  # layer five storage or uptake
        after = proposals("row", "shared", p, w, s, lives.at[0, 2, index].add(1))
        changes = np.argwhere(np.abs(before[..., 1:11] - after[..., 1:11]) > 1e-13)
        np.testing.assert_array_equal(changes, [[0, 2, 3], [0, 2, 4]])


def test_full_profile_directional_derivative_and_transpose_match_finite_difference():
    p = initialize("diagonal", 8, "online", 4, 80)
    w, s, r, ds, dr, cot = jax.device_put(inputs(1, 9, steps=6))
    args = (p, w, s, r, ds, dr, cot)
    _, tangent = workload("diagonal", "online", "jvp")(*args)
    _, (gs, gr) = workload("diagonal", "online", "reverse")(*args)
    assert np.linalg.norm(gs) > 0 and np.linalg.norm(gr) > 0
    np.testing.assert_allclose(np.vdot(cot, tangent), np.vdot(gs, ds) + np.vdot(gr, dr), atol=1e-11, rtol=0)
    eps = 1.0e-5

    def f(t):
        return proposals("diagonal", "online", p, w, s + t * ds, r + t * dr)

    np.testing.assert_allclose(tangent, (f(eps) - f(-eps)) / (2 * eps), atol=1e-8, rtol=1e-7)


def test_cached_forcing_is_independent_of_daily_state_and_preserves_pullback():
    p = initialize("diagonal", 8, "online", 4, 99)
    w, s, r, ds, dr, cot = jax.device_put(inputs(2, 31, steps=6))
    code = features("diagonal", p, w)
    repeat, cached = [make_call("diagonal", "reverse", flag) for flag in (False, True)]
    baseline = cached(p, code, s, r, ds, dr, cot)[0]
    state = s + ds
    result, gradients = cached(p, code, state, r, ds, dr, cot)
    assert not np.allclose(baseline, result)
    ref, ref_grads = repeat(p, w, state, r, ds, dr, cot)
    for a, b in zip((result, *gradients), (ref, *ref_grads), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
