"""Snow-free phase change on the paper grid. No station data or network access."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba.diffuco import cwrr_vertical_soil_grid_from_params
from research.compact_physics import transition as tr


def grid():
    g = cwrr_vertical_soil_grid_from_params(
        depth_max_h=2.0,
        depth_max_t=38.0,
        depth_topthickness=9.77517107e-4,
        depth_cstthickness=2.0,
        depth_geom=2.0,
        ratio_geom_below=1.05,
    )
    znt = jnp.asarray(g.diaglev)
    return NS(
        water=NS(zz=jnp.asarray(g.znh) * 1000, dh=jnp.asarray(g.dlh) * 1000),
        heat=NS(znt=znt, njsc=jnp.array([3]), veget_max=jnp.array([[0.0, 1.0]])),
        snow={"snowdz": jnp.zeros((1, 3))},
    )


def test_thermal_inputs_drive_distinct_normal_and_alternate_fractions():
    s = grid()
    ptn = jnp.full((1, 32, 2), 280.0).at[0, :2, :].set(jnp.array([[273.9660264836269], [274.12191667788585]]))
    # D6 249 full JAX at 18482 and 18483, tile 4. dh is dlh*1000, never dz.
    mc = jnp.array(
        [
            0.06998844189733824,
            0.06672536640128227,
            0.06524970836605379,
            0.06537981212426099,
            0.06748434751661045,
            0.0694596330740279,
            0.06809790976669648,
            0.07173239958439903,
            0.07031751630811475,
            0.1368148698236087,
            0.1333277988802028,
        ]
    )
    water = jnp.array(
        [
            0.07024532101016906,
            0.06676569474007595,
            0.06524900970586608,
            0.0653805076091425,
            0.06748411843227098,
            0.0694595302401769,
            0.06809803155788703,
            0.0717320341651842,
            0.0703190581550886,
            0.13681390721792097,
            0.1333282048077824,
        ]
    )
    ice, t = tr.entering(s, ptn, mc)
    expected, _, tmp = hy.hydrol_first_step_profil_froz_from_arrays(
        ptn=ptn,
        veget_max=s.heat.veget_max,
        mc=mc[None, :, None],
        njsc=s.heat.njsc,
        zz_mm=s.water.zz,
        dh_mm=s.water.dh,
        diaglev_m=s.heat.znt,
    )
    np.testing.assert_array_equal(t, tmp)
    np.testing.assert_array_equal(ice, expected[0, :, 0])
    assert ice[0] > 0 and ice[1:].sum() == 0
    changed = tr.refresh(s, t, water)
    np.testing.assert_allclose(changed[0], 6.158958912790712e-6, atol=1e-16, rtol=0)
    np.testing.assert_array_equal(tr.refresh(s, t, mc.at[0].set(0.066)), 0)
    np.testing.assert_array_equal(changed, tr.entering(s, ptn, water)[0])
    assert changed[0] != ice[0]
    normal = hy.hydrol_mc_to_mcl(water, ice, 0.065)[0]
    assert normal[0] < water[0] and normal[0] != hy.hydrol_mc_to_mcl(water, changed, 0.065)[0, 0]
    warm = tr.entering(s, jnp.full_like(ptn, 285.0), mc)[0]
    np.testing.assert_array_equal(warm, 0)


def test_guards_keep_air_snow_and_flood_exclusions_with_subzero_surface():
    def call(t, depth, snow, flood):
        tr.check_surface(t, depth, snow, flood, jnp.array(272.93))

    checked = jax.jit(checkify.checkify(call))
    checked(282.0, 0.0, 0.0, 0.0)[0].throw()
    for args in ((273.15, 0.0, 0.0, 0.0), (282.0, 0.02, 0.0, 0.0), (282.0, 0.0, 1e-10, 0.0), (282.0, 0.0, 0.0, 1e-10)):
        assert checked(*args)[0].get() is not None


def test_configuration_is_explicit_and_closed():
    flags = {**tr.FLAGS, **tr.CONSTANTS}

    def raw(vals):
        return "".join(f"{k} = {v}\n" for k, v in vals.items()).encode()

    tr.check_deck(raw(flags))
    for name in tr.FLAGS:
        with pytest.raises(ValueError, match=name):
            tr.check_deck(raw({**flags, name: not tr.FLAGS[name]}))
    for name in tr.CONSTANTS:
        with pytest.raises(ValueError, match=name):
            tr.check_deck(raw({**flags, name: 2.5}))
    with pytest.raises(ValueError):
        tr.check_deck(b"")


def test_phase_edges_and_latent_capacity_are_not_a_temperature_clip():
    th = tr.th
    temperatures = jnp.array([272.14, 272.15, 273.15, 274.15, 274.16])
    ptn = jnp.full((1, 32, 2), 273.15).at[0, :5, :].set(temperatures[:, None])
    result = th.thermosoil_getdiff_explicit(
        ptn=ptn,
        njsc=jnp.array([3]),
        veget_max=jnp.array([[0.0, 1.0]]),
        shum_ngrnd_permalong=jnp.full_like(ptn, 0.2),
        mc_layt=jnp.full((1, 32), 0.2),
        tmc_layt_pft=jnp.ones_like(ptn),
        snowrho=jnp.full((1, 3), 50.0),
        snowtemp=jnp.full((1, 3), 273.15),
        pb=jnp.array([101300.0]),
        dlt=jnp.full(32, 0.1),
        nslm=11,
    )
    np.testing.assert_allclose(result.profil_froz[0, :5, 1], [1.0, 1.0, 0.5, 0.0, 0.0], rtol=0, atol=1e-14)
    extra = result.pcappa_supp[0, :, 1]
    np.testing.assert_allclose(extra[1:4], 0.2 * th.LHF * th.RHO_WATER / 2.0, rtol=1e-15)
    np.testing.assert_array_equal(extra[jnp.array([0, 4])], 0.0)
    np.testing.assert_array_equal(extra[11:], 0.0)
    np.testing.assert_array_equal(result.pcapa_en, result.pcapa)
    assert extra[10] > 0 and np.isfinite(result.pkappa).all()


def test_warm_origin_cannot_substitute_total_water_for_an_icy_boundary():
    fast = NS(soil=NS(soil=NS(mc=np.full(11, 0.3))), thermal=NS(ptn=np.full((1, 32, 2), 285.0)))
    col = NS(fast=fast, clock=0)
    initial = tr.warm_origin(col)
    np.testing.assert_array_equal(initial.liquid, fast.soil.soil.mc)
    np.testing.assert_array_equal(initial.frozen, 0.0)
    fast.thermal.ptn[0, 0, 0] = 274.15
    with pytest.raises(ValueError, match="source liquid"):
        tr.warm_origin(col)


def test_restart_preserves_separate_liquid_and_ice_and_rejects_bad_inputs():
    from research.compact_physics.phase_long import restore
    from research.monthly_coarse_graining import compact_package as pkg

    # Build only the shape of the public typed packet. No scientific forcing is loaded.
    classes = pkg.classes()

    def sample(name):
        if name in classes:
            return classes[name](*(sample(f"{name}.{k}") for k in classes[name]._fields))
        if name == "column.clock":
            return np.asarray(18528)
        if name == "column.fast.soil.soil.mc":
            return np.full(11, 0.3)
        return np.asarray(0.0)

    origin = tr.Phase(sample("column"), np.full(11, 0.297), np.full(11, 0.012))
    fields = pkg.flatten(origin)
    recovered = restore(fields, 18528)
    np.testing.assert_array_equal(recovered.frozen, origin.frozen)
    np.testing.assert_array_equal(recovered.liquid, origin.liquid)
    for other in (0, 18527, 18576):
        with pytest.raises(ValueError):
            restore(fields, other)
    for name, value in (
        ("liquid", np.full(11, 0.31)),
        ("liquid", np.zeros(11)),
        ("frozen", np.full(11, 1.01)),
        ("frozen", np.zeros(10)),
        ("frozen", np.zeros(11, dtype=np.float32)),
    ):
        with pytest.raises(ValueError):
            restore({**fields, name: value}, 18528)
    with pytest.raises((TypeError, ValueError)):
        restore({k: v for k, v in fields.items() if k != "liquid"}, 18528)
