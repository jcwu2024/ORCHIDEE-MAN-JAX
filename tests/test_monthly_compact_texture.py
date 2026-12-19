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
    return tuple(texture.build_config(jnp.array([n]), dz, dz.cumsum()) for n in texture.TEXTURES)


def test_texture_codes_and_source_table_endpoints(configs):
    for n, cfg in zip(texture.TEXTURES, configs, strict=True):
        assert cfg.tables.mc_lin[0, 0] == hy.USDA_MCR[n - 1]
        assert cfg.tables.mc_lin[-1, 0] == hy.USDA_MCS[n - 1]
        np.testing.assert_allclose(
            cfg.tables.k_lin[-1, :, 0], hy.USDA_KS[n - 1] * cfg.tables.kfact[:, 0], atol=1e-12, rtol=1e-14
        )
    assert not np.array_equal(configs[0].root_k, configs[1].root_k)
    assert not np.array_equal(configs[1].root_k, configs[2].root_k)
    assert not np.array_equal(configs[2].root_k, configs[3].root_k)
    source = water.build_config(configs[1].dz, configs[1].zz, configs[1].dh)
    jax.tree.map(np.testing.assert_array_equal, configs[1], source)
    for invalid in ([0], [5], [1.0], [1, 2], 1):
        with pytest.raises(ValueError, match="USDA mineral texture"):
            texture._texture(invalid)


def test_litter_thresholds_match_native_for_each_texture(configs):
    for n, cfg in zip(texture.TEXTURES, configs, strict=True):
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
    ids = jnp.asarray(texture.TEXTURES)[:, None]
    packed = jax.tree.map(lambda *xs: jnp.stack(xs), *configs)
    mcr = jnp.asarray(hy.USDA_MCR)[:4, None]
    mcs = jnp.asarray(hy.USDA_MCS)[:4, None]
    mc = mcr + (mcs - mcr) * jnp.linspace(0.25, 0.85, configs[0].dz.size)[None, :]
    roots = jnp.broadcast_to(jnp.asarray([0.0] + [0.1] * 10), mc.shape)
    zeros = jnp.zeros(4)
    soil = water.WaterState(Soil(mc, roots, roots * 0.75), zeros + 0.02, zeros + 0.3, zeros + 0.01)
    ex = water.WaterExchange(
        zeros + 0.1, zeros + 0.005, zeros + 0.01, zeros + 0.02, zeros + 0.2, zeros + 0.2, zeros + 0.75, zeros + 2.0
    )
    baseline = jax.jit(jax.vmap(reference.native_water_step))(packed, soil, ex, ids)
    candidate = jax.jit(jax.vmap(texture.water_step))(packed, soil, ex, ids)
    for a, b in zip(jax.tree.leaves(candidate), jax.tree.leaves(baseline), strict=True):
        assert np.isfinite(a).all() and np.isfinite(b).all()
        if np.asarray(a).dtype.kind in "biu":
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9)
