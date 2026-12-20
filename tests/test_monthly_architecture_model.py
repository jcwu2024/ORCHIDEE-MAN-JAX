"""The new weather and memory comparisons keep the old daily interface."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import architecture_model as model
from research.monthly_coarse_graining import architecture_network as network
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import daily_fit, rooted_boundary, rooted_fit


def setup_inputs():
    def scale(n):
        return net.Scale(np.zeros(n), np.ones(n))

    rng = np.random.default_rng(35)
    norm = net.Norm(scale(13), net.Scale(0.0, 0.001), net.Scale(np.full(11, 293.0), np.ones(11)))
    sample = daily_fit.Sample(
        jnp.asarray(rng.normal(size=47)),
        jnp.asarray(rng.normal(size=(4, 48, 13))),
        jnp.full((4, 48), 0.016),
        jnp.asarray(rng.normal(size=(4, 8))),
        None,
        None,
        None,
    )
    roots = jnp.r_[0.0, jnp.ones(10) / 10]
    return norm, sample, roots, jnp.float64(0.4), jnp.array([True, False, True, False])


def test_control_matches_legacy_across_annual_root_resets():
    with jax.enable_x64():
        norm, sample, roots, initial, years = setup_inputs()
        p = network.initialize("control")
        args = p, norm, sample, roots, initial, years
        actual = model.prescribed(*args, variant="control")
        reference = rooted_boundary.prescribed(*args)
        jax.tree.map(np.testing.assert_array_equal, reference, actual)
        sample = sample._replace(target=reference.end, moisture=reference.moisture, roots=reference.roots)
        args = p, norm, sample, roots, initial, years
        jax.tree.map(
            np.testing.assert_array_equal, rooted_fit.conditional(*args), model.conditional(*args, variant="control")
        )


@pytest.mark.parametrize("variant", ["attention", "timescale"])
def test_short_neural_trajectories_are_causal_and_keep_root_support(variant):
    with jax.enable_x64():
        norm, sample, roots, initial, years = setup_inputs()
        p = network.initialize(variant)
        a = model.prescribed(p, norm, sample, roots, initial, years, variant=variant)
        changed = sample._replace(weather=sample.weather.at[3].add(0.35))
        b = model.prescribed(p, norm, changed, roots, initial, years, variant=variant)
        jax.tree.map(lambda x, y: np.testing.assert_array_equal(x[:3], y[:3]), a, b)
        assert not np.array_equal(a.end.qsurf[3], b.end.qsurf[3])
        assert a.roots.shape == (4, 11)
        assert np.all(a.roots[:, 0] == 0)
        np.testing.assert_allclose(a.roots.sum(axis=1), 1, rtol=1e-12)
        assert np.all(np.isfinite(a.end.stempdiag))
        assert np.all(a.end.qsurf > 0)
