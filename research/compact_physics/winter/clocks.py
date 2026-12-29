"""Independent array checks on actual window observations. No evaluator imports."""

import numpy as np

from ..global_validation.domain_readback import require
from .compare import peak


def spans(k, mask):
    """Inclusive runs. Distinguish an observed interval from an entire campaign."""
    times = np.asarray(k)[mask]
    if not len(times):
        return []
    return [[int(g[0]), int(g[-1])] for g in np.split(times, np.nonzero(np.diff(times) != 1)[0] + 1)]


def changed(a, b):
    require(a.dtype == b.dtype and a.shape == b.shape, "carry schema")

    def raw(z):
        return np.ascontiguousarray(z).view("uint8").reshape(len(z), -1)

    return np.any(raw(a) != raw(b), axis=1)


def handoff(x):
    """A public restart recovers the previous water and US, not the previous root type."""
    k = x["clock"]
    np.testing.assert_array_equal(np.diff(k), 1)
    mc = "mc" if "mc" in x else "moisture"
    pairs = [
        (mc, "previous_mc"),
        ("liquid", "previous_liquid"),
        ("exit_humrel", "humrel"),
        ("us", "us_in"),
        ("wet_long", "wet_in"),
        ("store_out", "store_in"),
        ("exit_qsurf", "qsurf"),
    ]
    if "snow_mass" in x:
        pairs.extend(
            [
                ("snow_mass", "previous_snow"),
                ("snowdz", "previous_snowdz"),
                ("cover", "cover_in"),
                ("surface", "skin_in"),
                ("albedo", "albedo_in"),
                ("soilcap", "soilcap_in"),
                ("soilflx", "soilflx_in"),
                ("z0m", "z0m_in"),
                ("gtemp", "gtemp_in"),
            ]
        )
    bits = {a: spans(k[1:], changed(x[a][:-1], x[b][1:])) for a, b in pairs}
    temp = np.stack((x["bare_temperature"], x["temperature"]), axis=-1)[:, None]
    bits["ptn"] = spans(k[1:], changed(temp[:-1], x["previous_ptn"][1:]))
    changed_roots = changed(x["roots"][:-1], x["roots_in"][1:])
    annual = k[:-1] % 17520 == 0
    bits["within_year_roots"] = spans(k[1:], changed_roots & ~annual)
    stopped = x["previous_ptn"] <= 274.15
    wet = x["wet_long"] - x["wet_in"]
    us = x["us_in"]
    total = us.sum(1, keepdims=True)
    weights = np.divide(us, total, out=np.zeros_like(us), where=total > 1e-8)
    uptake = peak(x["rootsink"] - x["transpir"][:, None] * weights)
    return dict(
        mismatch={k: v for k, v in bits.items() if v},
        annual_root_rebuilds=spans(k[1:], changed_roots & annual),
        subthreshold=int(stopped.sum()),
        updated_while_cold=int(np.count_nonzero(wet[stopped])),
        max_us_normalization_error=uptake,
        us_sum_humrel_gap=peak(total[:, 0] - x["humrel"]),
        all_ok=not any(bits.values()) and not np.count_nonzero(wet[stopped]) and uptake < 1e-8,
    )


def activity(x, grid):
    """Recompute the threshold indices, reset and maximum directly from PTN and clock."""
    k = x["clock"]
    state = {key.split(".")[1]: v[:, 0] for key, v in x.items() if key.startswith("active_layer.")}
    ptn = np.stack((x["bare_temperature"], x["temperature"]), axis=-1)
    # altcalc_DOC 2481-2503 exits at the first frozen level, stops at 31 if all thawed.
    index = np.minimum(np.cumprod(ptn > 273.15, axis=1).sum(1), 31)
    expected = np.r_[0.0, grid.znt][index]
    resets = k % 17520
    mask = (resets >= 48) & (resets <= 95)
    np.testing.assert_array_equal(mask, x["dayno"] == 2)
    reset = mask[1:, None]
    change = resets[1:, None] == 1
    results = {}
    for key, read in (("alt", expected), ("alt_ind", index)):
        kind = "_ind" if key == "alt_ind" else ""
        m = state["altmax" + kind]
        last = state["altmax" + kind + "_lastyear"]
        a = np.maximum(m[:-1], read[1:])
        expect = np.where(reset, read[1:], a)
        prior = np.where(reset, a, np.where(change, m[:-1], last[:-1]))
        results[key] = peak(read - state[key])
        results["maximum" + kind] = peak(expect - m[1:])
        results["previous" + kind] = peak(prior - last[1:])
    return dict(
        errors=results,
        reset=spans(k, mask),
        min_depth=float(expected[:, 1].min()),
        min_maximum=float(state["altmax"][:, 1].min()),
        max_maximum=float(state["altmax"][:, 1].max()),
        all_ok=not any(results.values()),
    )


def events(x):
    k = x["clock"]
    t = x["temperature"][:, 0]
    mc = x.get("mc", x.get("moisture"))
    fields = dict(
        soil_zero=t <= 273.15,
        band=(t >= 272.15) & (t <= 274.15),
        water_ice=x["frozen"].max(1) > 0,
        mc_above_mcl=np.any(mc > x["liquid"], axis=1),
        memory_paused=x["previous_ptn"][:, 0, 0, 1] <= 274.15,
    )
    if "thermal_ice" in x:
        fields.update(thermal_ice=x["thermal_ice"].max(1) > 0, entering_ice=x["entering"].max(1) > 0)
    return {name: spans(k, flag) for name, flag in fields.items()}


def at(x, clock):
    k = x["clock"]
    idx = np.searchsorted(k, clock)
    require(k[idx] == clock, "event clock")

    def next_step(mask):
        found = k[mask & (k > clock)]
        return int(found[0]) if len(found) else None

    mc = x.get("mc", x.get("moisture"))
    return dict(
        clock=int(clock),
        top_kelvin=float(x["temperature"][idx, 0]),
        surface_kelvin=float(x["surface"][idx]),
        coldest_kelvin=float(x["temperature"][idx].min()),
        hydro_ice=float(x["frozen"][idx].max()),
        max_mc_minus_mcl=float((mc[idx] - x["liquid"][idx]).max()),
        humrel=float(x["humrel"][idx]),
        next_supply=float(x["exit_humrel"][idx]),
        growth=float(x["growth"][idx]),
        roots_in=int((x["roots_in"][idx] > 0).sum()),
        roots_out=int((x["roots"][idx] > 0).sum()),
        gpp=float(x["gpp"][idx]),
        uptake=float(x["rootsink"][idx].sum()),
        next_no_hydro=next_step(x["frozen"].max(1) == 0),
        next_all_liquid=next_step((mc == x["liquid"]).all(1)),
        next_memory_change=next_step(x["wet_in"][:, 0, 0, 1] != x["wet_long"][:, 0, 0, 1]),
        next_positive_gpp=next_step(x["gpp"] > 0),
        next_positive_uptake=next_step(x["rootsink"].sum(1) > 0),
    )
