import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol
from research.monthly_coarse_graining import scalar_under


def grid():
    dz = np.r_[0.0, 2.0 ** np.arange(1, 11)]
    return dz * (2000.0 / dz.sum())


def source(profile, dz):
    profile = jnp.asarray(profile, dtype=jnp.float64)
    n = profile.shape[0]
    return hydrol.hydrol_soil_smooth_under_mcr(
        mc=profile,
        mcr=jnp.asarray([hydrol.USDA_MCR[1]]),
        dz_mm=dz,
        zmaxh_m=2.0,
        mask_soiltile=jnp.ones(n),
        soil_tile_index=4,
    )


def test_random_profiles_match_away_from_threshold_before_and_after():
    dz = grid()
    w = (dz + np.r_[dz[1:], 0.0]) / 2
    rng = np.random.default_rng(7)
    samples = np.r_[
        rng.uniform(0.01, 0.05, (200, 11)), rng.uniform(0.06, 0.41, (200, 11)), rng.uniform(0.01, 0.2, (200, 11))
    ]
    result = jax.jit(source)(samples, dz)
    before = samples @ w
    after = np.asarray(result.mc) @ w
    target = np.asarray(result.is_under_mcr)
    assert np.min(np.abs(before - hydrol.USDA_MCR[1] * w.sum())) > 1e-4
    np.testing.assert_array_equal(scalar_under.flag(before, dz), target)
    np.testing.assert_array_equal(scalar_under.flag(after, dz, after=True), target)
    np.testing.assert_allclose(after, before, atol=1e-11, rtol=0)


def test_source_threshold_bracket_and_unclipped_negative_water():
    dz = grid()
    w = (dz + np.r_[dz[1:], 0.0]) / 2
    residual = hydrol.USDA_MCR[1] * w.sum()
    threshold = w[0] * 1e-8
    assert not bool(scalar_under.flag(residual + 1.0, dz))
    assert not bool(scalar_under.flag(residual - threshold * 0.1, dz))
    assert bool(scalar_under.flag(residual - threshold * 10, dz))
    assert bool(scalar_under.flag(-1.0, dz))
    assert bool(scalar_under.flag(residual - threshold * (w.sum() / 2000.0) * 10, dz, after=True))


def test_under_false_does_not_imply_supply():
    dz = grid()
    profile = np.full(11, hydrol.USDA_MCR[1])
    w = (dz + np.r_[dz[1:], 0.0]) / 2
    assert not bool(scalar_under.flag(profile @ w, dz))
    # No roots imply zero supply even though the under-residual flag is false.
    from research.monthly_coarse_graining.flux_replay import uptake

    np.testing.assert_array_equal(uptake(jnp.zeros(11), jnp.asarray(1.0)), np.zeros(11))


def test_reject_wrong_grid_shape():
    with pytest.raises(ValueError):
        scalar_under.flag(1.0, jnp.ones(10))
