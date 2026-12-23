"""The inference API consumes only numeric weights, the cold case and the prescribed atmosphere."""

import jax
import numpy as np
import pytest
import test_monthly_large_model as cases

from research.monthly_coarse_graining import daily_inverse, large_boundary, large_export, large_runtime, shared_fit

template = cases.template


@pytest.mark.parametrize("name", large_runtime.COUNTS)
def test_model_package_has_exact_scales_and_no_teacher(tmp_path, name, template):
    with jax.enable_x64():
        norm, *_ = cases.inputs(template)
        p = large_boundary.initialize(name, seed=71)
        archive = shared_fit.save_tree(tmp_path / "network.npz", (p, norm))
        pin = large_export.publish(
            tmp_path, "model", dict(model=name, parameters=large_runtime.COUNTS[name], network=archive)
        )
        q, scale, _ = large_runtime.weights(tmp_path, pin)
        jax.tree.map(np.testing.assert_array_equal, (q, scale), (p, norm))
        assert {k.name for k in tmp_path.iterdir()} == {"manifest.json", "sha256.txt", "network.npz"}
        with pytest.raises(ValueError, match="digest"):
            large_runtime.weights(tmp_path, "0" * 64)
        with pytest.raises(ValueError):
            large_runtime.read(tmp_path, "inputs")


def test_one_year_runtime_restarts_and_changes_the_objective_without_recompiling(template):
    with jax.enable_x64():
        norm, site, column, params, seed, days = cases.inputs(template, n=365)
        case = large_runtime.Case(site, column, params, seed, days)
        p = large_boundary.initialize("m48")
        forecast = large_runtime.Model(case, p, norm, reuse=True, signed=True)
        with pytest.raises(AttributeError):
            forecast.signed = False
        with pytest.raises(AttributeError):
            forecast.reuse = False
        with pytest.raises(ValueError):
            forecast.forecast([1.0, 0.0, 1.0, 1.0])
        with pytest.raises(ValueError):
            forecast.value_and_grad(np.ones(4), np.ones(25))
        q = np.ones(4)
        base = forecast.forecast()
        moved = forecast.forecast([1.1, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(forecast.forecast(), base)
        assert np.max(np.abs(base - moved)) > 1e-8
        w = np.linspace(-0.1, 0.5, 26)
        v, g = forecast.value_and_grad(q, w)
        np.testing.assert_allclose(v, w @ daily_inverse.observe(base), atol=1.0e-8, rtol=1.0e-8)
        v2, g2 = forecast.value_and_grad(q, 2 * w)
        np.testing.assert_allclose(v2, 2 * v, rtol=1.0e-8)
        np.testing.assert_allclose(g2, 2 * g, rtol=1.0e-8, atol=1.0e-8)
        assert g.shape == (4,) and np.linalg.norm(g) > 0 and len(forecast.executables) == 2
