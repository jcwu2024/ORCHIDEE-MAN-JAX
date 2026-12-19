import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.compact_exchange import (
    AeroInputs,
    ExchangeInputs,
    aerodynamics,
    exchange,
    template_from_run_def,
)


@pytest.fixture(scope="module")
def template():
    # Fixed physical parameters from the source PFT14 configuration. The
    # unit test is portable without the site restart or captured trajectory.
    pft = {
        "TPHOTO_MIN": -4,
        "TPHOTO_MAX": 55,
        "OK_LAIDEV": "FALSE",
        "EXT_COEFF": 0.5,
        "A1": 0.85,
        "B1": 0.14,
        "STRESS_GS": 0,
        "E_KMC": 79430,
        "E_KMO": 36380,
        "E_SCO": -24460,
        "E_GAMMA_STAR": 37830,
        "E_RD": 46390,
        "E_JMAX": 49884,
        "D_JMAX": 200000,
        "ASJ": 659.7,
        "BSJ": -0.75,
        "E_VCMAX": 71513,
        "D_VCMAX": 200000,
        "ASV": 668.39,
        "BSV": -1.07,
        "E_GM": 49600,
        "D_GM": 437400,
        "S_GM": 1400,
        "ARJV": 2.45495497223,
        "BRJV": -0.035,
        "GM25": 0.4,
        "STRESS_GM": 0,
        "G0": 0.00625,
        "KMC25": 404.9,
        "KMO25": 278400,
        "SCO25": 2800,
        "gamma_star25": 42.75,
        "PFT_TO_MTC": 2,
        "THETA": 0.7,
        "STRESS_VCMAX": 1,
        "RVEG_PFT": 1,
        "RSTRUCT_CONST": 25,
    }
    values = {k + "__00014": str(v) for k, v in pft.items()}
    values.update(DT_SECHIBA="1800", MIN_WIND="0.1", LAIMAX="12", LAI_LEVEL_DEPTH="0.15")
    with jax.enable_x64():
        return template_from_run_def(values)


def sample():
    return ExchangeInputs(
        swdown=500.0,
        qair=0.012,
        qsurf=0.014,
        t2m=298.0,
        temp_growth=25.0,
        pb=1005.0,
        u=1.0,
        v=0.5,
        temp_sol=299.0,
        ca=375.0,
        vcmax=40.0,
        arjv=2.45,
        control_salinity=0.8,
        control_inudate=0.9,
        humrel=0.7,
        veget=0.75,
        veget_max=1.0,
        lai=1.5,
        qsintveg=0.03,
        qsintmax=0.2,
        rstruct=25.0,
        evap_bare_lim=0.1,
        q_cdrag=0.012,
        rau=1.17,
        tot_bare_soil=0.25,
    )


def test_native_wet_interception_c3_and_dew(template):
    from jax_orchidee.sechiba.diffuco import diffuco_dew_vegetation_coefficient

    x = sample()
    with jax.enable_x64():
        call = jax.jit(exchange)
        y = call(template, x)
        assert np.isfinite(np.asarray(y.leaf_ci)).all() and y.leaf_ci.shape == (20,)
        assert y.gpp > 0 and y.rstruct > 0 and y.assimilate
        assert y.vbeta2 > 0 and y.vbeta3 > 0
        assert y.vbeta4 <= x.evap_bare_lim and y.vbeta == pytest.approx(float(y.vbeta2 + y.vbeta3 + y.vbeta4))
        dry = call(template, x._replace(humrel=0.0, qsintveg=0.0))
        assert dry.gpp == 0 and dry.vbeta3 == 0 and dry.rstruct == template.parameters["rstruct_const"]
        dew = call(template, x._replace(temp_sol=285.0, qair=0.03))
        assert dew.vbeta3 == 0 and dew.humrel == 0
        assert dew.vbeta4 == x.tot_bare_soil
        expected = diffuco_dew_vegetation_coefficient(jnp.array([[0.0, x.lai]]))[0, 1] * x.veget
        assert dew.vbeta2 == pytest.approx(float(expected))


def test_aerodynamics_native_wind_and_density(template):
    from jax_orchidee.sechiba.diffuco import diffuco_aero_explicit
    from jax_orchidee.sechiba.enerbil import sechiba_air_density_from_pb_temp_air

    x = AeroInputs(2.0, -1.0, 2.0, 10.0, 0.12, 0.012, 0.5, 299.0, 298.0, 1005.0, 0.014, 0.012)
    with jax.enable_x64():
        y = jax.jit(aerodynamics)(template, x)
        u, v = [np.array([w * np.log(x.zlev / x.z0m) / np.log(x.zlevuv / x.z0m)]) for w in (x.u, x.v)]

        def grid(value):
            return np.array([value])

        expected = diffuco_aero_explicit(
            u=u,
            v=v,
            zlev=grid(x.zlev),
            z0h=grid(x.z0h),
            z0m=grid(x.z0m),
            roughheight=grid(x.roughheight),
            roughheight_pft=np.full((1, 14), x.roughheight),
            temp_sol=grid(x.temp_sol),
            temp_sol_pft=np.full((1, 14), x.temp_sol),
            temp_air=grid(x.t2m),
            qsurf=grid(x.qsurf),
            qair=grid(x.qair),
            snow=grid(0.0),
            ok_laidev=np.zeros(14, dtype=bool),
        )
        assert y.u == pytest.approx(u[0], rel=1e-14)
        assert y.v == pytest.approx(v[0], rel=1e-14)
        assert y.q_cdrag == pytest.approx(float(expected.q_cdrag[0]), rel=1e-14)
        assert y.raero == pytest.approx(float(expected.raero[0]), rel=1e-14)
        assert y.rau == pytest.approx(
            float(sechiba_air_density_from_pb_temp_air(grid(x.pb), grid(x.t2m))[0]), rel=1e-14
        )
