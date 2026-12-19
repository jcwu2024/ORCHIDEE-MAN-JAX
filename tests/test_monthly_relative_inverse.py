import numpy as np
import pytest

from research.monthly_coarse_graining.relative_inverse import align


@pytest.mark.parametrize("slope", [False, True])
def test_physical_base_and_matched_change_derivative(slope):
    rng = np.random.default_rng(17)
    a = rng.normal(size=(78, 4))
    q0 = np.ones(4)
    base = a @ q0, 2 * a
    physical = rng.normal(size=78), rng.normal(size=(78, 4))

    def model(q):
        return align(q, (a @ (q * q), 2 * a * q[None, :]), base, physical, slope)

    obs, jac = model(q0)
    np.testing.assert_array_equal(obs, physical[0])
    np.testing.assert_array_equal(jac, physical[1] if slope else base[1])
    x = np.array([0.92, 1.15, 0.94, 1.08])
    direction = rng.normal(size=4)
    h = 1e-5
    fd = (model(x + direction * h)[0] - model(x - direction * h)[0]) / (2 * h)
    np.testing.assert_allclose(model(x)[1] @ direction, fd, rtol=1e-8, atol=1e-9)
