"""Trial reduced thermal balance around the ordinary Louis surface drag kernel."""

import json

import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import diffuco as di
from jax_orchidee.sechiba import enerbil as en

from .delivery_capture import sha, verify


def exchange_speed(env, ts, humidity, rough):
    """diffuco_aero 940-1144, fixed initial roughness, single grid drag."""
    z0m, z0h, height = rough
    t, _, q, _, _, speed, *_ = env
    zero = jnp.zeros(1)
    out = di.diffuco_aero_explicit(
        u=zero + speed,
        v=zero,
        zlev=zero + 2,
        z0h=zero + z0h,
        z0m=zero + z0m,
        roughheight=zero + height,
        roughheight_pft=jnp.zeros((1, 1)) + height,
        temp_sol=zero + ts,
        temp_sol_pft=jnp.zeros((1, 1)) + ts,
        temp_air=zero + t,
        qsurf=zero + humidity,
        qair=zero + q,
        snow=zero,
        ok_laidev=[False],
    )
    return speed * out.q_cdrag[0]


def thermal_terms(t, ts, q, sat, rho_v, beta, slope):
    """Signed incoming heat and linear damping in W/m² and W/m²/K."""
    sensible = en.CP_AIR * rho_v
    latent = en.CHALEV0 * rho_v * beta
    return sensible * (t - ts) + latent * (q - sat), sensible + latent * slope + 4 * 0.96 * en.C_STEFAN * ts**3


def features(t, ts, sw, lw, growth):
    return jnp.stack((jnp.ones_like(ts), sw, lw - en.C_STEFAN * ts**4, growth + 273.15 - ts, t - ts), axis=-1)


def update_temperature(env, ts, sat, rho_v, beta, coeff):
    """Approximate enerbil_surftemp 927-1245 using an effective thermal store."""
    t, pb, q, sw, _, _, _, lw, growth = env
    slope = en.qsat_moisture_dev_qsatcalc(jnp.atleast_1d(ts), jnp.atleast_1d(pb))[0]
    heat, damping = thermal_terms(t, ts, q, sat, rho_v, beta, slope)
    delta = (features(t, ts, sw, lw, growth) @ coeff[:-1] + heat) / (damping + coeff[-1])
    return ts + delta, sat + slope * delta


def calibrate(args):
    """Fit 109/1962 only. All increments and lagged inputs lie in days 2-59."""
    from .causal_data import from_v6

    path = args.panel.parent / "observed/109/100"
    raw = (path / "frames.npz").read_bytes()
    ref = json.loads((args.panel / "run.json").read_bytes())
    verify(sha(raw) == ref["observed"], "reference")
    x, *_, entry = from_v6(args, 1, 1962)
    verify(entry == ref["init"], "calibration deck and atmospheric forcing")
    with np.load(path / "frames.npz") as f:
        # Do not use the first temperature of day 60.
        s = slice(48, 59 * 48 - 1)

        def a(k):
            return f[k].ravel()[s]

        env = x.reshape(-1, 9)[s]
        ts = a("surface_temp")
        delta = f["surface_temp"].ravel()[49 : 59 * 48] - ts
        sat = np.asarray(en.qsat_moisture_qsatcalc(ts, a("pb")))
        slope = np.asarray(en.qsat_moisture_dev_qsatcalc(ts, a("pb")))
        v = a("rho") * a("drag") * a("wspeed")
        demand = 1800 * v * (a("qsat_new") - a("qair"))
        beta = np.divide(a("bare") + a("wet") + a("transpir"), demand, out=np.zeros_like(v), where=abs(demand) > 1e-10)
        heat, damping = thermal_terms(a("t2m"), ts, a("qair"), sat, v, beta, slope)
        design = np.column_stack((features(a("t2m"), ts, a("swdown"), env[:, 7], a("temp_growth")), -delta))
        coeff, _, rank, _ = np.linalg.lstsq(design, damping * delta - heat, rcond=None)
        verify(rank == 6 and coeff[-1] > 0, coeff)
        error = (design[:, :-1] @ coeff[:-1] + heat) / (damping + coeff[-1]) - delta
        return coeff, dict(
            n=len(delta),
            coeff=coeff.tolist(),
            temperature_rmse=float(np.mean(error**2) ** 0.5),
            reference=sha(raw),
            entry=entry,
        )
