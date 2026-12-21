import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import bridge_swap, daily_boundary, rooted_boundary


def test_teacher_mask_replays_profile_and_preserves_other_fields():
    roots = jnp.array([0.0, 0.5, 0.5] + [0.0] * 8)
    h = jnp.ones(48) * 0.6
    q = jnp.ones(48) * 0.014
    g = jnp.ones(48) * 0.4
    t = jnp.ones((48, 11)) * 298.0
    w = jnp.ones((48, 11)) * 0.5
    y = daily_boundary.Fields(h, q, g, t, w)
    pred = rooted_boundary.Prediction(y, h, w, w, roots, roots)
    physical = w.at[0, 1].set(0).at[:, 2].set(0.8)
    truth = daily_boundary.Fields(h * 0, q * 2, g * 0, t + 1, physical)

    zero_roots, zero = bridge_swap.substitute(pred, truth, roots, bridge_swap.mask(0))
    np.testing.assert_array_equal(zero_roots, roots)
    for a, b in zip(zero, y, strict=True):
        np.testing.assert_array_equal(a, b)

    new_roots, used = bridge_swap.substitute(pred, truth, roots, bridge_swap.mask(1))
    np.testing.assert_array_equal(new_roots, np.array([0, 0, 1] + [0] * 8))
    np.testing.assert_allclose(used.humrel, 1.0)
    np.testing.assert_allclose(used.growth, 0.8)
    np.testing.assert_array_equal(used.shumdiag, physical)
    np.testing.assert_array_equal(used.qsurf, q)
    np.testing.assert_array_equal(used.stempdiag, t)

    _, only_qt = bridge_swap.substitute(pred, truth, roots, bridge_swap.mask(6))
    np.testing.assert_array_equal(only_qt.humrel, h)
    np.testing.assert_array_equal(only_qt.shumdiag, w)
    np.testing.assert_array_equal(only_qt.qsurf, truth.qsurf)
    np.testing.assert_array_equal(only_qt.stempdiag, truth.stempdiag)


def test_factorial_allocates_interaction_and_retains_negative_contribution():
    values = {
        s: (2 if s & 1 else 0) + (-1 if s & 2 else 0) + (3 if s & 4 else 0) + (4 if s & 3 == 3 else 0) for s in range(8)
    }
    out = bridge_swap.factorial({s: 10 - v for s, v in values.items()})
    assert out["singletons"] == {"W": 2, "Q": -1, "T": 3}
    assert out["shapley"] == {"W": 4, "Q": 1, "T": 3}
    assert out["interactions"]["W+Q"] == 4
    assert out["reduction"] == 8


def test_respiration_total_uses_summed_response_before_normalization():
    base = np.ones((365, 6))
    physical = {arm: base.copy() for arm in bridge_swap.ARMS}
    forecast = {arm: base.copy() for arm in bridge_swap.ARMS}
    # The two respiration components compensate perfectly in the predicted
    # response, although both standard channels have substantial error.
    forecast["vc90"][:, 4] += 0.5
    forecast["vc90"][:, 5] -= 0.5
    result = bridge_swap.error_channels(physical, forecast)
    assert result["Ra_scale"] == 2
    assert result["metrics"]["A.Ra"] == result["metrics"]["D.Ra"] == 0
    assert result["metrics"]["D.resp_maint"] > 0
    assert result["metrics"]["D.resp_growth"] > 0


def test_conductance_check_retains_absolute_and_relative_error():
    reference = np.array([0.0, 1000.0, 2000.0])
    actual = reference + np.array([0.0, 2e-8, 0.0])
    proof = bridge_swap.compare(reference, actual, relative=True)
    assert proof["mismatch"] == 1
    assert proof["max_abs"] > 1e-8
    assert proof["relative_l2"] < 1e-10
