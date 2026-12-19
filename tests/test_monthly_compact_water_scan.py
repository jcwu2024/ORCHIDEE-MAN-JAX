import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_water as original
from research.monthly_coarse_graining import compact_water_scan as candidate
from research.monthly_coarse_graining.causal_water import Soil


@pytest.fixture(scope="module")
def config():
    dz = jnp.asarray([0.0, 10.0, 20.0, 30.0, 50.0, 90.0, 150.0, 250.0, 350.0, 450.0, 600.0], dtype=jnp.float64)
    return original.build_config(dz, dz.cumsum())


def test_structured_tridiagonal_detects_native_value_and_derivative():
    n = 11
    e = jnp.r_[0.0, jnp.linspace(-0.12, -0.07, n - 1)]
    f = jnp.linspace(0.7, 2.0, n)
    g = jnp.r_[jnp.linspace(-0.04, -0.15, n - 1), 0.0]
    rhs = jnp.linspace(0.2, 0.4, n)
    eq = candidate.Equations(e, f, g, rhs)

    def baseline(x):
        return hy.hydrol_soil_tridiag_solve(x.e, x.f, x.g, x.rhs).mcl[0]

    tangent = jax.tree.map(lambda v: jnp.ones_like(v) * 0.01, eq)
    ref = jax.jit(lambda x, dx: jax.jvp(baseline, (x,), (dx,)))(eq, tangent)
    actual = jax.jit(lambda x, dx: jax.jvp(candidate.tridiagonal, (x,), (dx,)))(eq, tangent)
    for a, b in zip(actual, ref, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=1e-13)


def test_warm_column_dry_wet_saturated_and_residual_boundary(config):
    mc = jnp.stack((jnp.full(11, 0.25), jnp.full(11, 0.25), jnp.full(11, hy.USDA_MCS[1]), jnp.full(11, 0.059)))
    root = jnp.repeat(jnp.asarray([0.0] + [0.1] * 10)[None], 4, axis=0)
    zero = jnp.zeros(4)
    state = original.WaterState(Soil(mc, root, root), zero, zero, zero)
    ae = jnp.asarray([0.03, 0.0, 0.0, 0.02])
    ground = jnp.asarray([0.0, 0.03, 3.0, 0.0])
    penman = jnp.asarray([0.2, 0.2, 1.0, 2.0])
    exchange = original.WaterExchange(ground, zero, ae, zero, penman, penman, jnp.full(4, 0.75), jnp.full(4, 2.0))
    sink = jnp.repeat(jnp.asarray([0.0] + [0.001] * 10)[None], 4, axis=0)
    args = (config, state, exchange, ae, ground, sink, jnp.full(4, 0.25))
    in_axes = (None, 0, 0, 0, 0, 0, 0)
    expected = jax.jit(jax.vmap(original._physical, in_axes=in_axes))(*args)
    actual = jax.jit(jax.vmap(candidate.physical, in_axes=in_axes))(*args)
    for a, b in zip(actual, expected, strict=True):
        if np.asarray(a).dtype == np.bool_:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)


def test_warm_lookup_preserves_exact_bin_boundaries(config):
    tables = config.tables
    mcr, mcs = tables.mc_lin[0, 0], tables.mc_lin[-1, 0]
    bounds = tables.mc_lin[:-1, 0]
    moisture = jnp.stack((bounds, jnp.nextafter(bounds, -jnp.inf), jnp.nextafter(bounds, jnp.inf))).ravel()
    samples = jnp.repeat(moisture[:, None], config.dz.size, axis=1)

    def reference(config, mc):
        out = hy.hydrol_soil_coef_mineral_profile_from_tables(
            mc[None],
            jnp.zeros((1, 11)),
            config.root_k,
            config.tables,
            mcr[None],
            mcs[None],
            ok_freeze_cwrr=True,
        )
        return candidate.Coefficients(out.a[0], out.b[0], out.d[0], out.k[0])

    def optimized(config, mc):
        return candidate._coefficients(config, mc, mcr, mcs)

    expected = jax.jit(jax.vmap(reference, in_axes=(None, 0)))(config, samples)
    actual = jax.jit(jax.vmap(optimized, in_axes=(None, 0)))(config, samples)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_top_only_skip_retains_native_derivative_at_infiltration_tie(config):
    mc = jnp.full(11, 0.25)
    mcr, mcs = config.tables.mc_lin[0, 0], config.tables.mc_lin[-1, 0]
    room = (mcs - mc[0]) * config.dz[1] / 2

    def baseline(config, mc, flux):
        c = hy.hydrol_soil_coef_mineral_profile_from_tables(
            mc[None], jnp.zeros((1, 11)), config.root_k, config.tables, mcr[None], mcs[None], ok_freeze_cwrr=True
        )
        inf = hy.hydrol_soil_infilt_explicit(
            mc=mc[None],
            flux_infilt=flux[None],
            k=c.k,
            dz_mm=config.dz,
            dt_days=1 / 48,
            mcs=mcs[None],
            ks=hy.USDA_KS,
            kfact=config.tables.kfact.T,
            kfact_root=config.root_k,
            kfact_layout="point",
            njsc=jnp.array([2]),
            soil_tile_index=4,
            ok_freeze_cwrr=True,
            temp_hydro=jnp.full((1, 11), 273.15),
        )
        return jnp.r_[inf.mc[0], inf.ru_infilt[0]]

    def optimized(config, mc, flux):
        wet, runoff = candidate._infiltrate(config, mc, flux, mcr, mcs, unroll=1)
        return jnp.r_[wet, runoff]

    for flux in (room * 0.5, room, room * 1.5):
        tangent = (jnp.arange(11.0) * 0.001, 0.03)
        ref = jax.jit(lambda z, f: jax.jvp(lambda x, y: baseline(config, x, y), (z, f), tangent))(mc, flux)
        actual = jax.jit(lambda z, f: jax.jvp(lambda x, y: optimized(config, x, y), (z, f), tangent))(mc, flux)
        for x, y in zip(actual, ref, strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)
