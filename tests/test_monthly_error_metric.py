"""Training-only error matrix and solver controls."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import error_metric as e


def test_moment_keeps_constant_bias_and_noise_floor():
    z = np.zeros((2, 5, e.SIZE))
    z[..., 0] = 3.0
    z[0, :, 1] = 2.0
    z[1, :, 1] = -2.0
    a, factor = e.moment(z)
    np.testing.assert_array_equal(a[:2, :2], [[10.0, 0.0], [0.0, 5.0]])
    np.testing.assert_allclose(factor @ factor.T, a)
    assert np.linalg.eigvalsh(a)[0] == pytest.approx(1.0)
    for values in (z[:0], z[:, :4], z[0], z * np.nan):
        with pytest.raises(ValueError, match="expected finite"):
            e.moment(values)


def test_cholesky_weights_apply_to_residuals_and_derivatives():
    rng = np.random.default_rng(31)
    a = rng.normal(size=(7, 7))
    covariance = np.eye(7) + a @ a.T
    x = rng.normal(size=7)
    jac = rng.normal(size=(7, 4))
    target = rng.normal(size=7)
    sig = np.linspace(1.0, 2.0, 7)
    r, j = e.whiten(x, jac, target, sig, np.linalg.cholesky(covariance))
    z = (x - target) / sig
    np.testing.assert_allclose(r @ r, z @ np.linalg.solve(covariance, z))
    np.testing.assert_allclose(j.T @ r, (jac / sig[:, None]).T @ np.linalg.solve(covariance, z))


def test_nominal_prior_and_unit_factor_are_equivalent():
    matrix = np.vstack((np.eye(4), np.eye(4)))

    def predict(q):
        return (matrix @ q, matrix), dict(cpu_s=0.001, wall_s=0.002)

    target = matrix @ np.array([0.94, 1.12, 0.92, 1.13])
    sig = np.full(8, 0.03)
    a = e.solve(predict, target, sig, "prior")
    b = e.solve(predict, target, sig, "metric", np.eye(8))
    c = e.solve(predict, target, sig, "physical")
    np.testing.assert_allclose(a["q"], b["q"], atol=1e-10)
    np.testing.assert_allclose(matrix @ c["q"], target, atol=1e-10)
    assert np.linalg.norm(np.array(a["q"]) - 1.0) < np.linalg.norm(np.array(c["q"]) - 1.0)
    with pytest.raises(ValueError, match="unexpected covariance"):
        e.solve(predict, target, sig, "physical", np.eye(8))


def test_cannot_read_non_training_data_as_forecast_errors(tmp_path):
    (tmp_path / "complete.json").write_text(json.dumps(dict(group="validation", run="fail")))
    with pytest.raises(ValueError, match="training only"):
        e.training_report(tmp_path, tmp_path, tmp_path)
