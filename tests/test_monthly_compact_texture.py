"""Numerical admission and source checks for the moist mineral texture classes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_texture as texture
from research.monthly_coarse_graining import compact_texture_compare as reference
from research.monthly_coarse_graining import compact_water as water
from research.monthly_coarse_graining.causal_water import Soil


@pytest.fixture(scope="module")
def configs():
    dz = jnp.asarray([0.0, 10.0, 20.0, 30.0, 50.0, 90.0, 150.0, 250.0, 350.0, 450.0, 600.0], dtype=jnp.float64)
    return tuple(water.build_config(dz, dz.cumsum(), njsc=[n]) for n in water.TEXTURES)


def test_texture_codes_and_source_table_endpoints(configs):
    for n, cfg in zip(water.TEXTURES, configs, strict=True):
        assert cfg.tables.mc_lin[0, 0] == hy.USDA_MCR[n - 1]
        assert cfg.tables.mc_lin[-1, 0] == hy.USDA_MCS[n - 1]
        np.testing.assert_allclose(
            cfg.tables.k_lin[-1, :, 0], hy.USDA_KS[n - 1] * cfg.tables.kfact[:, 0], atol=1e-12, rtol=1e-14
        )
    assert not np.array_equal(configs[0].root_k, configs[1].root_k)
    assert not np.array_equal(configs[1].root_k, configs[2].root_k)
    assert not np.array_equal(configs[2].root_k, configs[3].root_k)
    for code, config in zip(water.TEXTURES, configs, strict=True):
        assert water.texture_matches(config, jnp.array([code]))
        assert not water.texture_matches(config, jnp.array([1 if code != 1 else 2]))
        if code in texture.TEXTURES:
            legacy = texture.build_config(jnp.array([code]), config.dz, config.zz)
            jax.tree.map(np.testing.assert_array_equal, config, legacy)
    for invalid in ([0], [6], [8], [1.0], [1, 2], 1):
        with pytest.raises(ValueError, match="USDA mineral texture"):
            water.build_config(configs[0].dz, configs[0].zz, njsc=invalid)
    source = water.build_config(configs[1].dz, configs[1].zz, configs[1].dh)
    jax.tree.map(np.testing.assert_array_equal, configs[1], source)
    for invalid in ([0], [5], [1.0], [1, 2], 1):
        with pytest.raises(ValueError, match="USDA mineral texture"):
            texture._texture(invalid)


def test_litter_thresholds_match_native_for_each_texture(configs):
    for n, cfg in zip(water.TEXTURES, configs, strict=True):
        mcr, mcs = hy.USDA_MCR[n - 1], hy.USDA_MCS[n - 1]
        mc = jnp.linspace(mcr, mcs, 11)
        values = texture._litter(cfg, mc, jnp.array([n]))
        native = hy.hydrol_litter_top_diagnostics(mc=mc[None, :, None], dz_mm=cfg.dz, dh_mm=cfg.dh, njsc=jnp.array([n]))
        expected = tuple(
            getattr(native, key)[0, 0]
            for key in ("tmc_litter", "tmc_litter_wilt", "tmc_litter_res", "tmc_litter_field")
        )
        np.testing.assert_array_equal(values, expected)


def test_generic_physical_water_step_matches_native(configs):
    ids = jnp.asarray(water.TEXTURES)[:, None]
    packed = jax.tree.map(lambda *xs: jnp.stack(xs), *configs)
    mcr = jnp.asarray(hy.USDA_MCR)[ids[:, 0] - 1, None]
    mcs = jnp.asarray(hy.USDA_MCS)[ids[:, 0] - 1, None]
    mc = mcr + (mcs - mcr) * jnp.linspace(0.25, 0.85, configs[0].dz.size)[None, :]
    roots = jnp.broadcast_to(jnp.asarray([0.0] + [0.1] * 10), mc.shape)
    zeros = jnp.zeros(len(configs))
    soil = water.WaterState(Soil(mc, roots, roots * 0.75), zeros + 0.02, zeros + 0.3, zeros + 0.01)
    ex = water.WaterExchange(
        zeros + 0.1, zeros + 0.005, zeros + 0.01, zeros + 0.02, zeros + 0.2, zeros + 0.2, zeros + 0.75, zeros + 2.0
    )

    def physical(config, state, exchange, code):
        return water.step(config, state, exchange, njsc=code)

    baseline = jax.jit(jax.vmap(reference.native_water_step))(packed, soil, ex, ids)
    for candidate in (physical, texture.water_step):
        result = jax.jit(jax.vmap(candidate))(packed, soil, ex, ids)
        compare_steps(result, baseline)


def compare_steps(candidate, baseline):
    for a, b in zip(jax.tree.leaves(candidate), jax.tree.leaves(baseline), strict=True):
        assert np.isfinite(a).all() and np.isfinite(b).all()
        if np.asarray(a).dtype.kind in "biu":
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9)


def test_loamy_sand_legacy_default_and_explicit_texture_are_identical(configs):
    config = configs[1]
    roots = jnp.asarray([0.0] + [0.1] * 10)
    state = water.WaterState(Soil(jnp.linspace(0.1, 0.3, 11), roots, roots * 0.75), 0.02, 0.3, 0.01)
    flux = water.WaterExchange(0.1, 0.005, 0.01, 0.02, 0.2, 0.2, 0.75, 2.0)
    # Both select a constant USDA2 inside the scan, as in the legacy column.
    # A dynamic table index may change XLA fusion by a few ulps.
    default = jax.jit(water.step)(config, state, flux)
    explicit = jax.jit(lambda c, s, f: water.step(c, s, f, njsc=jnp.array([2])))(config, state, flux)
    jax.tree.map(np.testing.assert_array_equal, default, explicit)
