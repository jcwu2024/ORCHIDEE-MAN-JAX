"""Source dynamic-root reconstruction, exact gates and local derivatives."""

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol
from research.monthly_coarse_graining import compact_water, root_replay


def config():
    dz = jnp.asarray([0, 10, 20, 30, 50, 90, 150, 250, 350, 450, 600], dtype=jnp.float64)
    return compact_water.build_config(dz, dz.cumsum())


def test_root_support_and_zero_candidate_source_rules():
    roots = jnp.array([0.0, 0.2, 0.3, 0.5] + [0.0] * 7)
    profiles = jnp.zeros((48, 11))
    profiles = profiles.at[0, :4].set(jnp.array([1.0, 0.4, 0.8, 0.0]))
    # The zero-weight layer 3 can have plenty of water later, but cannot
    # regrow before the source annual reset. Step 1 has zero total stress.
    profiles = profiles.at[2, :4].set(jnp.array([1.0, 0.8, 0.0, 1.0]))
    end, humrel, growth = jax.jit(root_replay.day)(roots, profiles)
    np.testing.assert_allclose(humrel[:3], [5.0 / 6.0, 0.0, 1.0], atol=1e-15)
    np.testing.assert_allclose(growth[:3], [2.0 / 3.0, 0.0, 0.8], atol=1e-15)
    np.testing.assert_array_equal(end, [0.0, 1.0] + [0.0] * 9)
    np.testing.assert_array_equal(humrel[3:], 0.0)
    np.testing.assert_array_equal(growth[3:], 0.0)


def test_warm_diagnostic_root_and_stress_parity():
    static = config()
    roots = jnp.asarray([0.0] + [0.1] * 10)
    node = jnp.linspace(0.058, 0.074, 11)
    profile = jnp.stack([node + offset for offset in jnp.linspace(-0.002, 0.004, 48)])
    profile = profile.at[10].set(jnp.full(11, hydrol.USDA_MCW[1] - 0.001))

    def source(old, mc):
        soil, humrel, growth, _, shum = compact_water.moisture_diagnostics(static, mc, old, jnp.asarray(False))
        return soil.roots, (shum.shumdiag[0], humrel, growth)

    ref_end, (shumdiag, ref_humrel, ref_growth) = jax.jit(lambda r, m: jax.lax.scan(source, r, m))(roots, profile)
    actual = jax.jit(root_replay.day)(roots, shumdiag)
    for got, want in zip(actual, (ref_end, ref_humrel, ref_growth), strict=True):
        np.testing.assert_allclose(got, want, atol=2e-14, rtol=0.0)
        np.testing.assert_array_equal(np.asarray(got) == 0, np.asarray(want) == 0)


def test_admitted_under_mcr_smoothing_and_mask_ambiguity():
    static = config()
    roots = jnp.asarray([0.0, 0.2, 0.3, 0.5] + [0.0] * 7)
    # The actual source smoothing leaves every node at or below the equal
    # residual and wilting threshold when the top deficit remains positive.
    assert hydrol.USDA_MCR[1] == hydrol.USDA_MCW[1]
    profiles = jnp.asarray([[0.055] * 11, [0.062] * 3 + [0.050] * 8])
    smoothed = hydrol.hydrol_soil_smooth_under_mcr(
        mc=profiles, mcr=jnp.array([hydrol.USDA_MCR[1]]), dz_mm=static.dz, zmaxh_m=2.0,
        mask_soiltile=jnp.ones(2), soil_tile_index=4,
    )
    np.testing.assert_array_equal(smoothed.is_under_mcr, [True, True])
    assert np.max(smoothed.mc) < hydrol.USDA_MCW[1]
    for mc in smoothed.mc:
        soil, humrel, growth, _, shum = compact_water.moisture_diagnostics(static, mc, roots, jnp.asarray(True))
        np.testing.assert_array_equal(soil.roots, roots)
        np.testing.assert_array_equal(shum.shumdiag, 0.0)
        assert float(humrel) == float(growth) == 0

    # Arbitrary post-diagnostic masks are outside this physical smoothing
    # contract. They can hide wetness used to update roots and growth.
    wet = jnp.linspace(0.058, 0.069, 11)
    soil, humrel, growth, _, shum = compact_water.moisture_diagnostics(static, wet, roots, jnp.asarray(True))
    np.testing.assert_array_equal(shum.shumdiag, 0.0)
    assert float(humrel) == 0 and float(growth) > 0
    assert not np.array_equal(soil.roots, roots)
    _, _, replayed_growth = root_replay.day(roots, jnp.zeros((48, 11)))
    np.testing.assert_array_equal(replayed_growth, 0.0)


def test_day_jvp_matches_local_finite_difference():
    roots = jnp.asarray([0.0] + [0.1] * 10)
    profiles = jnp.tile(jnp.linspace(0.23, 0.63, 11)[None], (48, 1))
    direction = jnp.linspace(-0.02, 0.03, 48 * 11).reshape((48, 11))

    def objective(x):
        end, humrel, growth = root_replay.day(roots, x)
        return jnp.dot(end, jnp.arange(11.0)) + jnp.sum(humrel + growth)

    objective = jax.jit(objective)
    _, tangent = jax.jvp(objective, (profiles,), (direction,))
    h = 1e-4
    numerical = (objective(profiles + h * direction) - objective(profiles - h * direction)) / (2 * h)
    assert np.isfinite(tangent)
    np.testing.assert_allclose(tangent, numerical, atol=1e-8, rtol=1e-7)
    # The denominator is explicitly inactive on a wholly dry profile.
    _, dry_derivative = jax.jvp(objective, (jnp.zeros_like(profiles),), (direction,))
    assert np.isfinite(dry_derivative)
