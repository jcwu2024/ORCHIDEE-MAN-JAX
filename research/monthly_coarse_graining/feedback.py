"""PFT14 thermal demand and Vmax readout. GPP and water limitation are supplied."""

import jax.numpy as jnp
import numpy as np

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

from .audit_v6 import SLOW, require
from .carbon_pilot import FLOOR, day
from .pilot_data import WINDOWS, load_window

PARTS = "LEAF SAPABOVE SAPBELOW HEARTABOVE HEARTBELOW ROOT FRUIT CARBRES AGRSAPST AGRSAPPN AGRHRTST AGRHRTPN".split()
RATES = (0.00235, 0.000119, 0.000119, 0.0, 0.0, 0.00167, 0.000119, 0.000119, 0.000119, 0.000119, 0.0, 0.0)


def maintenance(stock, air, root, slope):
    """stomate_resp:205–379, input temperatures in Celsius, daily rates.

    Requires constant slope and no subdaily crossing of the zero-rate cutoff.
    For the selected days verify each organ against the 48-step reference.
    """
    temps = jnp.where(
        jnp.array([False, False, True, False, True, True, False, False, False, False, False, False]), root, air
    )
    raw = stock * jnp.asarray(RATES) * jnp.maximum(1 + slope * temps, 0.0)
    lai = stock[0] * 0.0153
    active = (stock[0] > FLOOR) & (lai > FLOOR)
    factor = (0.3 * lai + 1.4 * (1 - jnp.exp(-0.5 * lai))) / jnp.where(active, lai, 1.0)
    return raw.at[0].set(jnp.where(active, raw[0] * factor, 0.0))


def canopy(state, vcmax25):
    """Post-migration state gives next day's potential Vcmax, stomate_vmax:320–356."""
    rel = state[13:17] / 730.0
    eff = jnp.clip(jnp.minimum(0.3 + 0.7 * rel / 0.03, 1 - 0.7 * (rel - 0.5) / 0.5), 0.3, 1.0)
    return jnp.array([state[0] * 0.0153, vcmax25 * (eff @ state[17:])])


def feedback_day(state, forcing, params):
    """Use the simulated entry stocks. No recorded demand enters this path."""
    gpp, air, root, resource = forcing
    parts = maintenance(state[:12], air, root, params[2])
    return day(state, jnp.concatenate((gpp[None], parts, resource[None])), params[:2])


def extra_fields(z, contract, d):
    (t,) = [k for k in contract["fast_day_target_leaves"] if k["key"] == "daily_interface.t2m_daily"]
    (lev,) = [k for k in contract["static_conditions"]["landpoint_static_leaves"] if k["name"] == "diaglev"]
    (assim,) = [k for k in contract["state_leaves"] if k["key"] == SLOW + ".assim_param"]
    require(assim["shape"] == [1, 2, 1] and t["shape"] == [1] and lev["shape"] == [11], "axes")
    depths = z["landpoint_static"][lev["start"] : lev["stop"]]
    # sechiba_main:989 and stomate_resp:213–230. PFT14 rprof = 1/0.8.
    weights = -np.diff(np.exp(-np.r_[0.0, depths] * 0.8)) / (1 - np.exp(-depths[-1] * 0.8))
    require((weights > 0).all() and abs(weights.sum() - 1) < 1e-12, "soil profile")
    return dict(
        air=z["fast_day_target"][:, t["start"]] - 273.15,
        root=d["tsoil_daily"] @ weights - 273.15,
        vcmax=z["state_trajectory"][1:, assim["start"] + 1],
    )


def load_pair(root, archive, name, *, window=None):
    window = WINDOWS[name] if window is None else window
    ref = resolve_paper_landpoint_reference(root, window[0])
    deck = {
        k.strip(): v.strip()
        for x in ref.used_run_def.read_text().splitlines()
        if "=" in x and not x.strip().startswith("#")
        for k, v in [x.split("=", 1)]
    }
    expected = {
        "MAINT_RESP_MIN_VMAX": 0.3,
        "MAINT_RESP_COEFF": 1.4,
        "HYDROL_HUMCSTE__00014": 0.8,
        "MAINT_RESP_SLOPE_A__00014": 0.0,
        "MAINT_RESP_SLOPE_B__00014": 0.0,
    }
    expected.update({"CM_ZERO_" + k + "__00014": v for k, v in zip(PARTS, RATES, strict=True)})
    for k, v in expected.items():
        require(float(deck[k]) == v, k)
    slope = float(deck["MAINT_RESP_SLOPE_C__00014"])
    vcmax25 = float(deck["VCMAX25__00014"])
    fixed = load_window(root, archive, name, extra_fields=extra_fields, window=window)
    r = fixed.reference
    x = np.column_stack((fixed.forcing[:, 0], r["air"], r["root"], fixed.forcing[:, -1]))
    require(np.isfinite(x).all() and (1 + slope * x[:, 1:3] > 0).all(), "daily rate cutoff")
    return fixed, fixed._replace(forcing=x, params=np.r_[fixed.params, slope]), vcmax25
