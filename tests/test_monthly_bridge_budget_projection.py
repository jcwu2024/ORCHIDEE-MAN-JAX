import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_budget_projection as p


def limits(thickness):
    lo = np.zeros(15)
    lo[11] = -np.inf
    hi = np.r_[0.41 * thickness, np.full(4, np.inf)]
    return lo, hi


def assert_solution(x, target, sigma, thickness, y):
    lo, hi = limits(thickness)
    assert np.isfinite(y).all()
    assert np.all(y >= lo) and np.all(y <= hi)
    np.testing.assert_allclose(y.sum(), target, rtol=0, atol=1e-8)
    np.testing.assert_allclose(y, p.project_numpy(x, target, sigma, thickness), atol=1e-9, rtol=1e-12)

    # A free component determines the multiplier. Choose the largest free
    # weight so recovering its movement is robust to roundoff.
    # Free components satisfy stationarity, active bounds obey the KKT sign.
    w = sigma**2
    free = (y > lo) & (y < hi)
    i = np.argmax(np.where(free, w, 0.0))
    lam = (y[i] - x[i]) / w[i]
    trial = x + lam * w
    np.testing.assert_allclose(y[free], trial[free], rtol=1e-11, atol=1e-9)
    assert np.all(trial[y == lo] <= lo[y == lo] + 1e-9)
    assert np.all(trial[y == hi] >= hi[y == hi] - 1e-9)


def specimen():
    thickness = np.r_[2.0 ** np.arange(10), 977.0]
    x = np.r_[thickness * np.linspace(0.05, 0.39, 11), -0.02, 2.3, 0.05, 1.7]
    sigma = np.r_[np.geomspace(0.001, 10.0, 11), 0.4, 2.0, 1.0, 4.0]
    return x, sigma, thickness


def test_conservation_reference_and_optimality_both_directions():
    x, sigma, thickness = specimen()
    for deficit in (0.001, 40.0, 1000.0, -0.001, -100.0, -900.0):
        target = x.sum() + deficit
        y = np.asarray(jax.jit(p.project)(x, target, sigma, thickness))
        assert_solution(x, target, sigma, thickness, y)
    positive = np.asarray(p.project(x, x.sum() + 1000, sigma, thickness))
    negative = np.asarray(p.project(x, x.sum() - 900, sigma, thickness))
    assert np.any(positive[:11] == 0.41 * thickness)
    assert np.any(negative[:11] == 0) and np.all(negative[12:] == 0)
    assert negative[11] < 0  # signed evaporation makes the otherwise negative target feasible


def test_zero_residual_is_exact_and_has_the_projection_jacobian():
    x, sigma, thickness = specimen()
    q = sigma**2 / np.sum(sigma**2)
    expected = np.eye(15) - q[:, None]
    target = jnp.sum(jnp.asarray(x))
    fn = jax.jit(p.project)
    np.testing.assert_array_equal(fn(x, target, sigma, thickness), x)
    np.testing.assert_allclose(jax.jacfwd(fn, argnums=0)(x, target, sigma, thickness), expected, atol=2e-13)
    np.testing.assert_allclose(jax.jacrev(fn, argnums=0)(x, target, sigma, thickness), expected, atol=2e-13)
    np.testing.assert_allclose(jax.jacfwd(fn, argnums=1)(x, target, sigma, thickness), q, atol=2e-13)

    step = 1e-4
    fd = (fn(x, target + step, sigma, thickness) - fn(x, target - step, sigma, thickness)) / (2 * step)
    np.testing.assert_allclose(fd, q, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize("deficit", (30.0, -30.0))
def test_active_segment_derivatives_include_target_scales_and_thickness(deficit):
    thickness = np.full(11, 10.0)
    x = np.r_[np.linspace(0.2, 4.0, 11), -0.5, 1.0, 0.0, 2.0]
    sigma = np.linspace(0.7, 1.4, 15)
    target = x.sum() + deficit
    fn = jax.jit(p.project)
    y = np.asarray(fn(x, target, sigma, thickness))
    assert_solution(x, target, sigma, thickness, y)
    lo, hi = limits(thickness)
    active = y == (hi if deficit > 0 else lo)
    assert active[:11].sum() >= 3 and (~active).sum() >= 3
    free = (y > lo) & (y < hi)
    w = sigma**2
    q = np.where(free, w, 0) / w[free].sum()
    expected_x = np.diag(free.astype(float)) - q[:, None] * free[None, :]
    grad_x, grad_target, grad_sigma, grad_thickness = jax.jacfwd(fn, argnums=(0, 1, 2, 3))(x, target, sigma, thickness)
    np.testing.assert_allclose(grad_x, expected_x, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(grad_target, q, atol=2e-13, rtol=2e-13)
    expected_thickness = np.zeros((15, 11))
    if deficit > 0:
        for i in np.flatnonzero(active[:11]):
            expected_thickness[i, i] = 0.41
            expected_thickness[:, i] -= q * 0.41
    np.testing.assert_allclose(grad_thickness, expected_thickness, atol=2e-13, rtol=2e-13)
    direction = np.cos(np.arange(15))
    eps = 1e-5
    fd = (fn(x, target, sigma + eps * direction, thickness) - fn(x, target, sigma - eps * direction, thickness)) / (
        2 * eps
    )
    np.testing.assert_allclose(grad_sigma @ direction, fd, atol=1e-8, rtol=1e-8)
    objective = np.linspace(-1.0, 1.0, 15)
    back = jax.grad(lambda z: jnp.dot(fn(z, target, sigma, thickness), objective))(x)
    np.testing.assert_allclose(back, expected_x.T @ objective, atol=2e-13)


def test_hard_bounds_at_zero_and_one_sided_tangent():
    x, sigma, thickness = specimen()
    x[0] = 0.41 * thickness[0]
    x[1] = 0.0
    x[12] = 0.0
    target = jnp.sum(jnp.asarray(x))
    fn = jax.jit(p.project)
    np.testing.assert_array_equal(fn(x, target, sigma, thickness), x)
    tangent = jax.jacfwd(fn, argnums=1)(x, target, sigma, thickness)
    assert np.isfinite(tangent).all() and tangent[0] == 0
    step = 1e-4
    plus = fn(x, target + step, sigma, thickness)
    minus = fn(x, target - step, sigma, thickness)
    np.testing.assert_allclose((plus - x) / step, tangent, atol=1e-8, rtol=1e-6)
    assert_solution(x, float(target + step), sigma, thickness, np.asarray(plus))
    assert_solution(x, float(target - step), sigma, thickness, np.asarray(minus))


def test_vectorized_projection_and_reference_scale_range():
    rng = np.random.default_rng(43)
    thickness = specimen()[-1]
    count = 24
    x = np.column_stack(
        (rng.uniform(0.0, 0.41, (count, 11)) * thickness, rng.normal(0, 2, count), rng.uniform(0, 10, (count, 3)))
    )
    sigma = 10.0 ** rng.uniform(-6, 2, (count, 15))
    target = x.sum(axis=1) + rng.uniform(-1000, 1000, count)
    fn = jax.jit(jax.vmap(p.project, in_axes=(0, 0, 0, None)))
    result = np.asarray(fn(x, target, sigma, thickness))
    for a, t, s, y in zip(x, target, sigma, result, strict=True):
        assert_solution(a, t, s, thickness, y)
    grad = jax.jit(
        jax.vmap(jax.grad(lambda a, t, s: jnp.square(p.project(a, t, s, thickness)).sum()), in_axes=(0, 0, 0))
    )(x, target, sigma)
    assert np.isfinite(grad).all()


def test_reference_rejects_infeasible_or_nonpositive_inputs():
    x, sigma, thickness = specimen()
    invalid = x.copy()
    invalid[0] = -1.0
    with pytest.raises(ValueError, match="finite feasible"):
        p.project_numpy(invalid, x.sum(), sigma, thickness)
    sigma[0] = 0
    with pytest.raises(ValueError, match="finite feasible"):
        p.project_numpy(x, x.sum(), sigma, thickness)
