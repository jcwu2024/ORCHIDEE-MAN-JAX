"""Bounded source-column comparison for the active physical optimization."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining.active_column import TILE, installed


@pytest.fixture
def column():
    with jax.enable_x64():
        dz = jnp.r_[0.0, 2000.0 * 2.0 ** jnp.arange(10) / 1023.0]
        zz = jnp.cumsum(dz)
        dh = jnp.r_[dz[1] / 2, (dz[1:-1] + dz[2:]) / 2, dz[-1] / 2]
        mask = jnp.zeros((1, 6)).at[0, TILE].set(1.0)
        zero = jnp.zeros_like(mask)
        mc = jnp.zeros((1, 11, 6)).at[0, :, TILE].set(jnp.linspace(0.25, 0.30, 11))
        rootsink = jnp.zeros_like(mc).at[0, 1:, TILE].set(0.0001)
        mcs = jnp.array([hy.USDA_MCS[1]])
        mcr = jnp.array([hy.USDA_MCR[1]])
        njsc = np.array([2])
        tables = hy.build_mineral_cwrr_tables(njsc, mcs, zz / 1000)
        tmc = hy.hydrol_total_moisture_content(mc[:, :, TILE], dz)
        yield dict(
            water2infilt=zero,
            ae_ns=0.002 * mask,
            subsinksoil=jnp.zeros(1),
            precisol_ns=0.1 * mask,
            reinfiltration_soil=zero,
            is_crop_soil=False,
            mc=mc,
            mcl=mc,
            profil_froz=jnp.zeros_like(mc),
            mcr=mcr,
            mcs=mcs,
            dz_mm=dz,
            dt_days=1 / 48,
            free_drain_coef=jnp.ones_like(mask),
            rootsink=rootsink,
            resolv=mask.astype(bool),
            mask_soiltile=mask,
            kfact_root=jnp.ones_like(mc),
            ks=jnp.array([hy.USDA_KS[1]]),
            kfact=tables.kfact.T,
            kfact_layout="point",
            soiltile=mask,
            tmc=zero.at[0, TILE].set(tmc[0]),
            check_cwrr=False,
            evapot=jnp.array([0.1]),
            evapot_corr=jnp.array([0.08]),
            frac_bare_ns=0.5 * mask,
            njsc=njsc,
            mineral_tables=tables,
            irrigation_soil=zero,
            reinf_slope=jnp.zeros(1),
            doponds=False,
            peat_hydro=False,
            ok_freeze_cwrr=True,
            temp_hydro=jnp.full((1, 11), 295.0),
            dh_mm=dh,
            zwt_force=jnp.full_like(mask, 1e20),
            zz_mm=zz,
            zmaxh_m=2.0,
            runoff2peat=zero,
            run2peat=jnp.zeros(1),
            run2man=jnp.zeros(1),
            wt_ab=jnp.zeros(1),
            wt_ab_tide=jnp.zeros(1),
        )


def assert_exact(a, b):
    np.testing.assert_array_equal(a, b)
    x, y = np.asarray(a), np.asarray(b)
    if x.dtype.kind == "f":
        np.testing.assert_array_equal(np.signbit(x), np.signbit(y))


def assert_tree(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert_exact(x, y)


def test_active_and_consumed_outputs(column):
    # Eager component-only probe. Every native main and dummy solve is run
    # for comparison once, without compiling a complete driver/AD graph.
    with jax.disable_jit():
        full = hy.hydrol_soil_all_tiles_explicit_step(**column)
        with installed() as traces:
            active = hy.hydrol_soil_all_tiles_explicit_step(**column)
    assert traces == dict(module=0, active=1, inactive=5, dummy=1)
    for name in full._fields:
        if name not in ("tile_results", "evap_bare_limit_alt"):
            assert_exact(getattr(active, name), getattr(full, name))
    assert_tree(active.tile_results[TILE], full.tile_results[TILE])
    for i, (old, new) in enumerate(zip(full.tile_results, active.tile_results, strict=True)):
        if i != TILE:
            assert_tree(old.surface, new.surface)
            assert_tree(old.infilt, new.infilt)
            assert_tree(old.solve.under_mcr, new.solve.under_mcr)
            assert_tree(old.solve.water_table_depth, new.solve.water_table_depth)
    expected = jax.tree.map(lambda x: x[..., TILE : TILE + 1], full.evap_bare_limit_alt)
    assert_tree(expected, active.evap_bare_limit_alt.active)
    for key in ("tmc", "flux_bottom", "resolv_alt", "mc_after"):
        assert_exact(getattr(full.evap_bare_limit_alt, key), getattr(active.evap_bare_limit_alt, key))


def test_eager_checkify_and_tangent(column):
    def observable(rain, optimized):
        params = {**column, "precisol_ns": column["soiltile"] * rain}
        if optimized:
            with installed():
                soil = hy.hydrol_soil_all_tiles_explicit_step(**params)
        else:
            soil = hy.hydrol_soil_all_tiles_explicit_step(**params)
        return jnp.stack((soil.tmc[0, TILE], soil.dr_ns[0, TILE], soil.evap_bare_limit_alt.tmc[0, TILE]))

    initial, direction = jnp.asarray(0.1), jnp.asarray(1.0)
    with jax.disable_jit():
        baseline, derivative = jax.jvp(lambda r: observable(r, False), (initial,), (direction,))
        (error, candidate), (_, tangent) = jax.jvp(
            checkify.checkify(lambda r: observable(r, True)), (initial,), (direction,)
        )
        error.throw()
    np.testing.assert_allclose(candidate, baseline, atol=1e-11, rtol=1e-12)
    assert np.isfinite(tangent).all()
    np.testing.assert_allclose(tangent, derivative, atol=1e-11, rtol=1e-12)


def test_domain_failure_and_scope_restore(column):
    original = (
        hy.hydrol_module_explicit_step,
        hy.hydrol_soil_all_tiles_explicit_step,
        hy.hydrol_soil_tile_explicit_step,
        hy.hydrol_alt_residual_all_tiles_from_results,
        hy._hydrol_module_closure_core_jit,
    )
    caches = dict(driver._COMPILED_SECHIBA_SCAN_CACHE), dict(driver._COMPILED_LATER_DAY_BLOCK_CACHE)
    bad_mc = column["mc"].at[0, 0, 0].set(0.1)
    with jax.disable_jit(), pytest.raises(Exception, match="active column domain: inactive mc"):
        with installed():
            hy.hydrol_soil_all_tiles_explicit_step(**{**column, "mc": bad_mc})
    assert original == (
        hy.hydrol_module_explicit_step,
        hy.hydrol_soil_all_tiles_explicit_step,
        hy.hydrol_soil_tile_explicit_step,
        hy.hydrol_alt_residual_all_tiles_from_results,
        hy._hydrol_module_closure_core_jit,
    )
    assert caches == (driver._COMPILED_SECHIBA_SCAN_CACHE, driver._COMPILED_LATER_DAY_BLOCK_CACHE)
