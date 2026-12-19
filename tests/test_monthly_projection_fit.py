import numpy as np
import pytest

from research.monthly_coarse_graining import projection_control as check
from research.monthly_coarse_graining import projection_fit as fit


def physical():
    # Supply two independent responses, reversing one in the second window.
    base = np.ones((2190, 6)) * 2
    light = np.zeros_like(base)
    light[:, 0] = np.repeat([0.3, -0.1], 1095)
    slow = np.zeros_like(base)
    slow[:, 4] = 0.2
    slow[364::365, 2] = 1.0
    return dict(base=base, vc90=base - light, vc110=base + light, slow_minus=base - slow, slow_plus=base + slow)


def test_axes_keep_both_windows_and_match_direct_least_squares():
    import jax
    import jax.numpy as jnp

    values = physical()
    ref, record = fit.reference(values)
    assert [v["rank"] for v in record["windows"]] == [2, 2]
    for a in ref.basis:
        np.testing.assert_allclose(a.T @ a, np.eye(2), atol=1e-13)
    y = values["base"] + np.random.default_rng(4).normal(size=(2190, 6))
    with jax.enable_x64():
        got = fit.penalties(jnp.asarray(y), values["base"], ref)
    np.testing.assert_allclose(got, check.oracle(y, values), atol=1e-12, rtol=1e-12)
    assert 0 < got[1] < got[0]


def test_collapsed_direction_and_orthogonal_component_have_no_projected_cost():
    import jax
    import jax.numpy as jnp

    v = physical()
    v["slow_minus"] = v["slow_plus"]
    v["vc90"][1095:] = v["vc110"][1095:]
    ref, report = fit.reference(v)
    assert [a["rank"] for a in report["windows"]] == [1, 0]
    assert np.all(ref.basis[1] == 0)
    target = v["base"]
    other = target.copy()
    other[:, 4] += 0.2
    other[1095:, 0] += 1
    with jax.enable_x64():
        all_terms, along = fit.penalties(jnp.asarray(other), target, ref)
        assert all_terms > 0 and along == 0
        np.testing.assert_array_equal(fit.penalties(jnp.asarray(target), target, ref), [0.0, 0.0])


def test_projected_gradient_only_acts_in_supervised_observation_directions():
    import jax
    import jax.numpy as jnp

    v = physical()
    ref, _ = fit.reference(v)
    with jax.enable_x64():
        y = jnp.asarray(v["base"])

        def loss(factors):
            # Independent annual input for BGB and one well identified GPP pattern.
            result = y.at[:, 0].add(factors[0]).at[:, 3].add(factors[1])
            return fit.penalties(result, y, ref)[1]

        f = jnp.array([0.075, 0.9])
        gradient = jax.grad(loss)(f)
        assert gradient[0] > 0 and gradient[1] == 0
        h = 1e-6
        fd = (loss(f.at[0].add(h)) - loss(f.at[0].add(-h))) / (2 * h)
        np.testing.assert_allclose(float(gradient[0]), float(fd), rtol=1e-8)


def test_wrong_arms_nonfinite_data_and_incomplete_periods_are_rejected():
    v = physical()
    with pytest.raises(ValueError, match="training arms"):
        fit.reference(dict(v, mixed_lo=v["base"]))
    with pytest.raises(ValueError, match="observation series"):
        fit.segments(v["base"][:-1])
    v["vc90"][14, 0] = np.nan
    with pytest.raises(ValueError, match="observation series"):
        fit.reference(v)
    with pytest.raises(ValueError, match="response vectors"):
        fit.subspace(np.zeros((78, 4)))
