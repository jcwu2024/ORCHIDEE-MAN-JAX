"""Separate Jan-Feb calibration, autonomous forcing and diagnostic targets."""

import json

import jax
import numpy as np

from .causal_water import Soil, Start, fit, flux_features, photo
from .delivery_capture import SLOW, verify
from .memory_swap import D, H, load_packet
from .rain_timing import rain_slots
from .water_interface import archived_year, linear, weather


def prepare_year(args, index, year):
    site, row, c, z, d = archived_year(args.root, args.archive, index, year)

    def field(key):
        (e,) = [x for x in c["static_conditions"]["landpoint_static_leaves"] if x["name"] == key]
        return z["landpoint_static"][e["start"] : e["stop"]]

    verify(field("njsc").item() == 2 and field("hydrol_reinf_slope").item() == 0, site)
    dz, zz = field("hydrol_dz_mm"), field("hydrol_zz_mm")
    met = z["forcing_native"]
    verify((met[:, 1:, 6] == 0).all(), "snow")

    def state(key):
        (e,) = [x for x in c["state_leaves"] if x["key"] == key]
        return z["state_trajectory"][:, e["start"] : e["stop"]].reshape(-1, *e["shape"])

    env, air = weather(met, field("lon").item(), field("lat").item(), 0.0, state(SLOW + ".t2m_month")[0, 0])
    wind = np.hypot(linear(met[:, :, 3]), linear(met[:, :, 4]))
    verify(c["native_forcing"]["precipitation_spread_steps"] == 6, "rain clock")
    rain = rain_slots(met[:, 1:, 5], 6)
    lw = np.repeat(met[:, 1:, 8], 12, axis=1)
    x = np.stack(
        [
            env["t2m"],
            env["pb"],
            air,
            env["swdown"],
            env["qsatt"],
            wind,
            rain,
            lw,
            np.broadcast_to(env["temp_growth"], air.shape),
        ],
        axis=-1,
    )
    return x, dz, zz, row, z["annual_conditions"][0], d, state


def packet(args, pct, day):
    meta = json.loads((args.inputs / "run.json").read_bytes())
    fields = load_packet(args, meta, pct, day).fields_by_component
    return start_from_fields(fields)


def start_from_fields(fields):
    """Project a checked full restart onto the active PFT14 column."""
    h, b = fields[H], fields[SLOW]
    mc = np.asarray(h["mc"])[0, :, 3]
    np.testing.assert_allclose(mc, h["mcl"][0, :, 3], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(h["profil_froz_hydro_ns"][0, :, 3], 0.0)
    verify(h["njsc"][0] == 2 and h["water2infilt"][0, 3] == 0 and h["free_drain_coef"][0, 3] == 1, "column")
    soil = Soil(mc, np.asarray(h["nroot"])[0, 13], np.asarray(h["us"])[0, 13, 3])
    stock = np.concatenate([np.asarray(b[k])[0, 13].reshape(-1) for k in ("biomass", "age", "leaf_age", "leaf_frac")])
    return Start(
        soil,
        stock,
        float(b["moiavail_week"][0, 13]),
        float(b["t2m_month"][0]) - 273.15,
        float(b["assim_param"][0, 13, 0]),
        float(fields[D]["qsurf"][0]),
    )


def surface(step, w, f, end):
    # Inverse diagnostic. A second pass accounts for bottom drainage and runoff.
    sl = slice(48, 48 * end)
    prev = slice(47, 48 * end - 1)

    def nodes(key):
        return f[key].reshape(-1, 11)

    s = Soil(*(nodes(k)[prev] for k in ("liquid", "roots", "uptake")))
    tr = f["transpir"].ravel()[sl]
    net = (nodes("liquid")[sl] - s.mc) @ w + tr
    solve = jax.jit(jax.vmap(step))
    _, _, dr, ru = solve(s, net, tr)
    net = net + np.asarray(dr + ru)
    out, _, _, _ = jax.device_get(solve(s, net, tr))
    mc_err = float(np.max(abs(out.mc - nodes("liquid")[sl])))
    us_err = float(np.max(abs(out.us - nodes("uptake")[sl])))
    verify(max(mc_err, us_err) < 1e-8, (mc_err, us_err))
    return s, tr, net, dict(mc_error=mc_err, us_error=us_err, n=len(tr))


def calibration_data(step, template, met, w, f, climate, end):
    s, tr, net, check = surface(step, w, f, end)
    sl = slice(48, 48 * end)
    x = met.reshape(-1, 9)[sl]

    def at(env, h, lai, vc, q):
        return photo(template, env, h, lai, vc, climate, q)

    gpp, gs = jax.device_get(jax.jit(jax.vmap(at))(x, *(f[k].ravel()[sl] for k in ("humrel", "lai", "vcmax", "qsurf"))))
    error = float(abs(gpp - f["gpp"].ravel()[sl]).max())
    verify(error < 1e-9, ("C3", error))
    design = jax.vmap(flux_features)(gs, x, s.mc)
    return tuple(map(np.asarray, design)), tr, net, dict(**check, gpp_error=error)


def calibrate(step, template, met, w, f, climate, end):
    design, tr, net, check = calibration_data(step, template, met, w, f, climate, end)
    return fit(design, tr, net), check


def from_v6(args, index, year):
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    from .delivery_capture import sha
    from .pilot_data import parameters

    x, dz, zz, row, co2, d, state = prepare_year(args, index, year)
    ref = resolve_paper_landpoint_reference(args.root, row["landpoint_id"])
    data = ref.used_run_def.read_bytes()
    deck = {
        k.strip(): v.strip()
        for line in data.decode().splitlines()
        if "=" in line and not line.startswith("#")
        for k, v in [line.split("=", 1)]
    }
    p = np.r_[parameters(ref), float(deck["MAINT_RESP_SLOPE_C__00014"]), float(deck["VCMAX25__00014"])]
    climate = np.array([float(deck["ARJV__00014"]), co2, d["control_salinity"][1], d["control_inudate"][1]])
    for k, v in zip(("control_salinity", "control_inudate"), climate[2:], strict=True):
        np.testing.assert_allclose(d[k][1:], v, atol=1e-12, rtol=0)
    stock = np.concatenate([np.asarray(d[k][1]).ravel() for k in ("biomass", "age", "leaf_age", "leaf_frac")])
    mc = d["mc"].reshape(-1, 11, 6)[:, :, 3]
    soil = Soil(mc[1], d["nroot"][1], state(H + ".us")[1, 0, 1, 3])
    np.testing.assert_allclose(soil.roots.sum(), 1)
    initial = Start(
        soil,
        stock,
        d["moiavail_week"][1],
        state(SLOW + ".t2m_month")[1, 0] - 273.15,
        state(SLOW + ".assim_param")[1, 0, 1, 0],
        state(D + ".qsurf")[1, 0],
    )
    source = dict(site=row["landpoint_id"], year=year, shard=row["shard_sha256"], deck=sha(data))
    return x, dz, zz, initial, p, climate, d, mc, source
