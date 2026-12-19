"""Causal live-driver decoder boundary without external forcing data."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining.causal_water import support
from research.monthly_coarse_graining.coupled_horizon import restore_weights
from research.monthly_coarse_graining.coupled_horizon_adapter import (
    DecoderRow,
    daily_plan,
    day_weather,
    installed,
    replace_column,
)
from research.monthly_coarse_graining.flux_replay import uptake
from research.monthly_coarse_graining.water_decoder import Dawn, Scale, init
from research.monthly_coarse_graining.water_ledger import weights


def forecast():
    x = np.arange(48).reshape(-1, 1)
    return SimpleNamespace(
        source_clock=SimpleNamespace(istp=np.arange(35041, 35089)),
        temp_air=280 + x / 10,
        pb=1000 + x / 10,
        qair=0.01 + x / 10000,
        v=0.5 + x / 20,
        u=-2 + x / 10,
        swdown=x * 10,
        lwdown=300 + x,
        precip_rain=x / 1000,
        precip_snow=np.zeros_like(x),
    )


def column():
    dz = jnp.r_[0.0, 2000.0 * 2.0 ** jnp.arange(10) / 1023.0]
    soil, _ = support(jnp.full(11, 0.2), jnp.r_[0.0, jnp.full(10, 0.1)], dz, False)
    zero = jnp.zeros((1, 6))
    area = zero.at[0, 3].set(1)

    def active(arr):
        return jnp.zeros((1, 11, 6)).at[0, :, 3].set(arr)

    one = jnp.ones((1,))
    kw = dict(
        mc=active(soil.mc),
        mcl=active(soil.mc),
        profil_froz=active(jnp.zeros(11)),
        mcr=one * hy.USDA_MCR[1],
        mcs=one * hy.USDA_MCS[1],
        mask_soiltile=area,
        soiltile=area,
        njsc=one.astype(int) * 2,
        free_drain_coef=area,
        dt_days=1 / 48,
        zmaxh_m=2.0,
        reinfiltration_soil=zero,
        irrigation_soil=zero,
        reinf_slope=(0.0,),
        water2infilt=zero,
        subsinksoil=one * 0,
        zwt_force=area + 100,
        peat_hydro=False,
        doponds=False,
        check_cwrr=False,
        tides=False,
        is_crop_soil=False,
        ok_freeze_cwrr=False,
        dz_mm=dz,
        zz_mm=dz.cumsum(),
        ae_ns=0.001 * area,
        precisol_ns=0.002 * area,
        rootsink=active(uptake(soil.us, 0.005)),
        evapot=one * 0.1,
        frac_bare_ns=area * 0.2,
        undef_sechiba=1e20,
        run2peat=None,
        run2man=None,
        wt_ab=None,
        wt_ab_tide=None,
    )
    inputs = dict(
        tot_melt=one * 0,
        vegtot=one,
        veget_max=jnp.zeros((1, 14)).at[0, 13].set(1),
        nroot=jnp.zeros((1, 14, 11)).at[0, 13].set(soil.roots),
        us=jnp.zeros((1, 14, 6, 11)).at[0, 13, 3].set(soil.us),
        transpir=jnp.zeros((1, 14)).at[0, 13].set(0.005),
    )
    return Dawn(soil, jnp.asarray(0.1)), kw, inputs


@pytest.mark.parametrize("feedback", [False, True])
def test_live_forcing_plan_is_causal(feedback):
    with jax.enable_x64():
        f = forecast()
        x = day_weather(f)
        np.testing.assert_array_equal(x[:, 1], f.pb.ravel() * 100)
        np.testing.assert_array_equal(x[:, 3], f.v.ravel())
        np.testing.assert_array_equal(x[:, 4], f.u.ravel())
        np.testing.assert_array_equal(x[:, 7], f.precip_rain.ravel() / 1800)
        state, _, _ = column()
        p, norm = restore_weights(None, None, feedback, fresh=True)
        spread = x.std(axis=0)
        norm = norm._replace(weather=Scale(x.mean(axis=0), np.where(spread > 1e-12, spread, 1.0)))
        raw, _ = daily_plan(p, norm, state, x)
        changed = x.copy()
        changed[16:, 1] *= 2
        y, _ = daily_plan(p, norm, state, changed)
        np.testing.assert_array_equal(raw[:16], y[:16])
        assert np.any(raw[16:] != y[16:])
        changed = dict(p, out=(p["out"][0], p["out"][1] + 0.1))
        z, _ = daily_plan(changed, norm, state, x)
        assert not np.array_equal(z, raw)


@pytest.mark.parametrize("feedback", [False, True])
def test_settlement_and_actual_sink(feedback):
    with jax.enable_x64():
        state, kw, inputs = column()
        p, norm = restore_weights(None, None, feedback, fresh=True)
        raw, ctx = daily_plan(p, norm, state, day_weather(forecast()))
        row = DecoderRow(p, norm, raw[0], None if ctx is None else ctx[0], 0)
        # Static switches are supplied by the runtime; make only the proposed
        # rows dynamic here. This checks both direct and feedback heads.
        run = jax.jit(checkify.checkify(lambda r, sink: replace_column(r, inputs, {**kw, "rootsink": sink})))
        err, out = run(row, kw["rootsink"])
        err.throw()
        actual = out.mc[0, :, 3]
        net = (kw["precisol_ns"] - kw["ae_ns"])[0, 3]
        residual = weights(kw["dz_mm"]) @ (actual - state.soil.mc) - net + kw["rootsink"].sum()
        residual += out.dr_ns.sum() + out.ru_ns.sum()
        np.testing.assert_allclose(residual, 0, atol=1e-11)
        changed = row._replace(raw=row.raw.at[1].add(0.01))
        err, alternative = run(changed, kw["rootsink"])
        err.throw()
        assert not np.array_equal(actual, alternative.mc[0, :, 3])
        err, _ = run(row, kw["rootsink"] * 2)
        with pytest.raises(Exception, match="live root sink mismatch"):
            err.throw()


def test_scoped_hooks_restore_after_exception():
    original_day = driver._paper_1961_later_day_half_hour_transition
    original_scan = driver._paper_compiled_sechiba_scan
    original_tiles = hy.hydrol_soil_all_tiles_explicit_step
    original_core = hy._hydrol_module_closure_core_jit
    try:
        with installed(init(17, False), None):
            assert driver._paper_1961_later_day_half_hour_transition is not original_day
            assert driver._paper_compiled_sechiba_scan is not original_scan
            assert hy.hydrol_soil_all_tiles_explicit_step is not original_tiles
            assert hy._hydrol_module_closure_core_jit is not original_core
            raise RuntimeError("test")
    except RuntimeError:
        pass
    assert driver._paper_1961_later_day_half_hour_transition is original_day
    assert driver._paper_compiled_sechiba_scan is original_scan
    assert hy.hydrol_soil_all_tiles_explicit_step is original_tiles
    assert hy._hydrol_module_closure_core_jit is original_core
