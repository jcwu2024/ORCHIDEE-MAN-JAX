"""The two-slot warm path agrees with the native PFT-axis local kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import enerbil as en
from research.monthly_coarse_graining.compact_energy import (
    EnergyInputs,
    compare_boundary,
    driver_air,
    inputs_from_frame,
    step,
)


def sample(qair=0.009):
    air = driver_air(293.0, 10.0, qair)
    return EnergyInputs(
        temp_sol=295.0,
        lwdown=360.0,
        swnet=450.0,
        pb=1000.0,
        emis=0.96,
        **air,
        qair=qair,
        soilflx=-20.0,
        rau=1.2,
        u=2.0,
        v=0.5,
        q_cdrag=0.012,
        vbeta=0.5,
        vbeta_pft=0.5,
        valpha=1.0,
        vbeta1=0.0,
        vbeta2=0.1,
        vbeta3=0.2,
        vbeta3pot=0.3,
        vbeta4=0.2,
        vbeta4_pft=0.2,
        vbeta5=0.0,
        soilcap=20000.0,
        veget_max=0.8,
    )


def native(i, nvm):
    def grid(x):
        return jnp.atleast_1d(x)

    def duplicated(x):
        return jnp.full((1, nvm), x)

    def pft(x):
        return jnp.zeros((1, nvm)).at[0, 13].set(x)

    return en.enerbil_explicit_local_step(
        temp_sol=grid(i.temp_sol),
        temp_sol_pft=duplicated(i.temp_sol),
        lwdown=grid(i.lwdown),
        swnet=grid(i.swnet),
        pb=grid(i.pb),
        emis=grid(i.emis),
        ok_laidev=(False,) * nvm,
        epot_air=grid(i.epot_air),
        petAcoef=grid(i.petAcoef),
        petBcoef=grid(i.petBcoef),
        qair=grid(i.qair),
        peqAcoef=grid(i.peqAcoef),
        peqBcoef=grid(i.peqBcoef),
        soilflx=grid(i.soilflx),
        soilflx_pft=duplicated(i.soilflx),
        rau=grid(i.rau),
        u=grid(i.u),
        v=grid(i.v),
        q_cdrag=grid(i.q_cdrag),
        q_cdrag_pft=duplicated(i.q_cdrag),
        vbeta=grid(i.vbeta),
        vbeta_pft=pft(i.vbeta_pft),
        valpha=grid(i.valpha),
        vbeta1=grid(i.vbeta1),
        vbeta2=pft(i.vbeta2),
        vbeta3=pft(i.vbeta3),
        vbeta3pot=pft(i.vbeta3pot),
        vbeta4=grid(i.vbeta4),
        vbeta4_pft=pft(i.vbeta4_pft),
        vbeta5=grid(i.vbeta5),
        soilcap=grid(i.soilcap),
        soilcap_pft=duplicated(i.soilcap),
        veget_max=pft(i.veget_max),
        dt_sechiba=1800.0,
        ok_explicitsnow=False,
    )


@pytest.mark.parametrize("qair,nvm", [(0.009, 14), (0.02, 14), (0.009, 15)])
def test_two_slot_matches_native_axis(qair, nvm):
    inputs = sample(qair)
    actual, ref = step(inputs), native(inputs, nvm)
    pairs = (
        (actual.temp_sol, ref.surftemp.temp_sol_new[0]),
        (actual.qsurf, ref.flux.qsurf[0]),
        (actual.qair, ref.surftemp.qair_new[0]),
        (actual.epot_air, ref.surftemp.epot_air_new[0]),
        (actual.qsol_sat_new, ref.surftemp.qsol_sat_new[0]),
        (actual.evapot, ref.flux.evapot[0]),
        (actual.evapot_penm, ref.evapot_corr.evapot_corr[0]),
        (actual.bare, ref.evapveg_grid.vevapnu[0]),
        (actual.wet, ref.evapveg_pft.vevapwet[0, 13]),
        (actual.transpir, ref.evapveg_pft.transpir[0, 13]),
        (actual.transpot, ref.evapveg_pft.transpot[0, 13]),
        (actual.fluxlat, ref.flux.fluxlat[0]),
        (actual.fluxsens, ref.flux.fluxsens[0]),
        (actual.netrad, ref.flux.netrad[0]),
    )
    for a, b in pairs:
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
    assert float(abs(actual.energy_residual)) < 1e-9
    assert float(abs(actual.water_residual)) < 1e-12


def test_differentiable_temperature_and_humidity_response():
    inputs = sample()
    outputs, tangents = jax.jvp(
        lambda t: jnp.stack((step(inputs._replace(temp_sol=t)).temp_sol, step(inputs._replace(temp_sol=t)).transpir)),
        (jnp.array(inputs.temp_sol),),
        (jnp.array(1.0),),
    )
    assert np.isfinite(outputs).all() and np.isfinite(tangents).all()


def test_dry_night_uses_input_humidity_and_has_finite_adjoint():
    i = sample()._replace(
        swnet=0.0, vbeta=0.0, vbeta_pft=0.0, vbeta2=0.0, vbeta3=0.0, vbeta3pot=0.0, vbeta4=0.0, vbeta4_pft=0.0
    )
    r = jax.jit(step)(i)
    np.testing.assert_array_equal(r.qair, i.qair)
    np.testing.assert_allclose(r.temp_sol, native(i, 14).surftemp.temp_sol_new[0], rtol=1e-14)
    assert float(r.vevapp) == 0.0

    def objective(q):
        a = step(q)
        return a.temp_sol + a.qsurf + a.evapot_penm + a.bare + a.transpir

    g = jax.jit(jax.grad(objective))(i)
    assert np.isfinite(g).all()
    vector = jax.tree.map(jnp.ones_like, i)
    _, dot = jax.jvp(objective, (i,), (vector,))
    np.testing.assert_allclose(sum(g), dot, rtol=1.0e-11, atol=1.0e-11)


def test_jitted_step_matches_eager():
    inputs = sample()
    compiled = jax.jit(step)(inputs)
    eager = step(inputs)
    for a, b in zip(compiled, eager, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_frame_reader_selects_active_pft_and_rejects_other_pfts():
    inputs = sample()
    pft_names = {"vbeta_pft", "vbeta2", "vbeta3", "vbeta3pot", "vbeta4_pft", "veget_max"}
    fields = {}
    for name in inputs._fields:
        value = float(getattr(inputs, name))
        if name in pft_names:
            array = np.zeros((1, 1, 1, 15))
            array[0, 0, 0, 13] = value
        else:
            array = np.array([[[value]]])
        fields["energy__" + name] = array
    fields["energy__ok_laidev"] = np.zeros((1, 1, 15), dtype=bool)
    fields["energy__dt_sechiba"] = np.array([[1800.0]])
    np.testing.assert_allclose(inputs_from_frame(fields, 0, 0), inputs)
    fields["energy__veget_max"][0, 0, 0, 2] = 0.1
    with pytest.raises(ValueError, match="another active PFT"):
        inputs_from_frame(fields, 0, 0)


def test_boundary_comparison_covers_every_frame():
    inputs = sample()
    pft_names = {"vbeta_pft", "vbeta2", "vbeta3", "vbeta3pot", "vbeta4_pft", "veget_max"}
    fields = {}
    for name in inputs._fields:
        if name in pft_names:
            x = np.zeros((1, 48, 1, 14))
            x[..., 13] = float(getattr(inputs, name))
        else:
            x = np.full((1, 48, 1), float(getattr(inputs, name)))
        fields["energy__" + name] = x
    fields["energy__ok_laidev"] = np.zeros((1, 48, 14), dtype=bool)
    fields["energy__dt_sechiba"] = np.full((1, 48), 1800.0)
    reference = native(inputs, 14)
    for group in ("surftemp", "flux", "evapot_corr", "evapveg_grid", "evapveg_pft"):
        values = getattr(reference, group)
        for name in values._fields:
            array = np.asarray(getattr(values, name))
            fields[f"energy__out_{group}_{name}"] = np.broadcast_to(array, (1, 48, *array.shape))
    report = compare_boundary(fields)
    assert report["frames_compared"] == 48 and not report["excluded"]
    assert max(report["max_abs"].values()) < 1e-12
