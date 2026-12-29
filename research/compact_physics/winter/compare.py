"""Original daily and pointwise gates. Do not infer identity outside an overlap."""

import numpy as np

from ..global_validation.domain_readback import require
from .records import join


def peak(x):
    return float(np.max(np.abs(x)))


def compare(reference, actual, clock):
    require(
        reference.shape == actual.shape
        and len(clock) == len(actual)
        and reference.dtype == actual.dtype
        and np.isfinite(actual).all()
        and np.isfinite(reference).all(),
        "schema or values",
    )
    gap = abs(actual.astype(float) - reference.astype(float))
    score = gap / (1e-8 + 1e-10 * abs(reference)) if reference.dtype.kind == "f" else (gap > 0).astype(float) * 2
    idx = np.unravel_index(score.argmax(), gap.shape)
    above = np.flatnonzero(np.any((score > 1).reshape(len(clock), -1), axis=1))
    return dict(
        n=int(gap.size),
        peak=peak(gap),
        scaled=peak(score),
        at=int(clock[idx[0]]),
        coordinate=list(map(int, idx[1:])),
        over=int((score > 1).sum()),
        first=int(clock[above[0]]) if len(above) else None,
    )


def daily(reference, actual, start):
    """Ten common daily columns in native units. Growth always uses December endpoints."""
    n = min(len(reference), len(actual) - start + 1)
    a = actual[start - 1 : start - 1 + n]
    b = reference[:n]
    require(a.shape == b.shape == (n, 10) and n > 0 and np.isfinite(a).all() and np.isfinite(b).all(), "days")
    gap = abs(a - b)
    iz = np.flatnonzero((a[:, 0] == 0) != (b[:, 0] == 0))
    above = np.flatnonzero(np.any(gap > 1e-8, axis=1))
    days = np.arange(start, start + n)
    ends = days % 365 == 0
    biomass = a[ends, 2:4]
    ref = b[ends, 2:4]
    annual = {}
    if len(biomass):
        annual.update(
            first=1960 + int(days[ends][0] // 365),
            last=1960 + int(days[ends][-1] // 365),
            endpoint=biomass[-1].tolist(),
            max_abs=np.max(abs(biomass - ref), axis=0).tolist(),
        )
    if len(biomass) > 1:
        growth = np.diff(biomass, axis=0)
        native = np.diff(ref, axis=0)
        annual.update(
            growth_peak=np.max(abs(growth - native), axis=0).tolist(),
            growth_sign_changes=(np.sign(growth) != np.sign(native)).sum(0).tolist(),
            net=(biomass[-1] - biomass[0]).tolist(),
            net_gap=((biomass[-1] - biomass[0]) - (ref[-1] - ref[0])).tolist(),
        )
    return dict(
        first=start,
        last=int(days[-1]),
        n=n,
        max_abs=gap.max(0).tolist(),
        over=int((gap > 1e-8).sum()),
        first_over=int(days[above[0]]) if len(above) else None,
        zero_gpp_errors=len(iz),
        zero_gpp=int((a[:, 0] == 0).sum()),
        signs=int((np.sign(a[:, 0]) != np.sign(b[:, 0])).sum()),
        last_biomass=a[-1, 2:4].tolist(),
        annual=annual,
    )


def events(z):
    x = z["temperature"].min(1)
    mc = z["moisture"] if "moisture" in z else z["mc"]
    masks = {
        "phase_band": (x <= 274.15) & (x >= 272.15),
        "soil_zero": x <= 273.15,
        "water_ice": np.max(z["frozen"], axis=1) > 0,
        "liquid_gap": (mc > z["liquid"]).any(1),
        "root_active": z["roots"] > 0,
        "gpp_sign": np.sign(z["gpp"]),
    }
    if "snowdz" in z:
        masks["snow_layer"] = z["snowdz"].sum(1) > 0
    if "melt" in z:
        masks["melt"] = z["melt"] > 0
    for k in (
        "melt_by_layer",
        "refreeze_by_layer",
        "snowliq",
        "subsinksoil",
        "vevapsno",
        "temp_sol_add",
        "rootsink",
        "transpir",
    ):
        if k in z:
            masks[k] = np.sign(z[k])
    return masks


def half_hours(native, obs):
    lo = max(native["clock"][0], obs["clock"][0])
    hi = min(native["clock"][-1], obs["clock"][-1])
    require(hi >= lo, "no step overlap")
    clock = np.arange(lo, hi + 1)

    def trim(z):
        idx = np.flatnonzero((z["clock"] >= lo) & (z["clock"] <= hi))
        np.testing.assert_array_equal(z["clock"][idx], clock)
        return {k: v[idx] for k, v in z.items() if len(v) == len(z["clock"])}

    a, b = map(trim, (native, obs))
    transfer = {
        "moisture": "mc",
        "veget": "vegetation",
        "snow": "snow_mass",
        "old_snow": "previous_snow",
        "soil_sink": "subsinksoil",
        "exit_snowdz": "snowdz",
    }
    fields, missing = {}, []
    for k in a:
        if k == "clock":
            continue
        if k in ("tile_mc", "tile_liquid"):
            np.testing.assert_array_equal(a[k][:, :, 3], a["moisture" if k == "tile_mc" else "liquid"])
            continue
        dest = transfer.get(k, k)
        if dest not in b:
            missing.append(k)
            continue
        fields[k] = compare(a[k], b[dest], clock)
    require(
        {"moisture", "temperature", "roots", "us", "gpp", "liquid", "frozen", "humrel"} <= fields.keys(),
        "missing state",
    )
    ev1, ev2 = events(a), events(b)
    diff = {k: int((v != ev2[k]).sum()) for k, v in ev1.items() if k in ev2}
    return dict(
        first=int(lo),
        last=int(hi),
        n=len(clock),
        fields=fields,
        unpaired=missing,
        events=diff,
        values=sum(v["n"] for v in fields.values()),
        over=sum(v["over"] for v in fields.values()),
        largest=max(fields, key=lambda k: fields[k]["scaled"]),
    )


def balance(x, weights, rain=None):
    """Nodal CWRR storage and independent fluxes. No algebraic sum of reported residuals."""
    if rain is None:
        rain = x["rain"]
    mc = x["mc"] if "mc" in x else x["moisture"]
    delta = (mc - x["previous_mc"]) @ weights
    sink = x["rootsink"].sum(1)
    melt = x.get("melt", 0)
    runoff = x["runoff"] + x["drainage"]
    delta_top = x["store_out"] - x["store_in"]
    soil = delta + x["ae"] + sink + runoff - x["ground"]
    canopy = delta_top + x["wet"] + x["ground"] - melt - rain
    a = dict(soil=peak(soil), canopy=peak(canopy), uptake=peak(sink - x["transpir"]))
    if "snow_mass" in x:
        snow = x["snow_mass"] - x["previous_snow"]
        sub = x["vevapsno"]
        partition = x["potential_sub"] - sub - x["subsinksoil"]
        tally = snow + sub + melt - x["precip_snow"]
        # Use pre-limit atmospheric exchange, NOT both the tile debit and atmospheric demand.
        total = delta + delta_top + snow + x["wet"] + x["transpir"] + x["bare_charge"] + x["potential_sub"] + runoff
        total -= x["precip_snow"] + rain
        a.update(
            snow=peak(tally),
            snow_sum=float(tally.sum()),
            subdivision=peak(partition),
            combined=peak(total),
            combined_sum=float(total.sum()),
        )
    return a


def strict(run, full=None):
    """Bounded score only. Missing independent provenance and partial output are explicit."""
    arm = run.arm
    obs = run.read("window")
    actual = run.read("daily")["days"]
    grid = run.grid
    weights = grid.dlh * 1000
    result = dict(
        site=run.site,
        arm=arm,
        commit=run.meta["code"],
        completed=run.meta["finished"],
        controls=run.meta["ctrl_exact"],
        original_rejections=run.meta["original_rejections"],
        closure=run.meta["audit"]["closure"],
        water=balance(obs, weights),
        release=False,
    )
    if arm in ("cross", "repeat"):
        require(full is not None, "missing native intervention")
    if full is not None:
        require(
            full.arm == "full-" + arm and full.meta["finished"] and full.meta["ctrl_exact"], "independent arm missing"
        )
        run.match(full)
        native = full.read("daily")
        days = native["days"]
        annual = arm in ("cross", "repeat", "neighbor", "warm")
        view = join([full.read("steps-1961"), full.read("steps-1962")]) if annual else full.read("window")
        np.testing.assert_array_equal(view["clock"], obs["clock"])
        result["full_water"] = balance(view, weights, view.get("rain", obs["rain"]))
        if annual:
            mid = obs["clock"] % 48 == 0
            k = obs["clock"][mid]
            result["altmax"] = compare(native["altmax"][k // 48 - 1], obs["active_layer.altmax"][mid, 0], k)
        else:
            for key in ("temp_air", "rain", "precip_snow"):
                np.testing.assert_array_equal(view[key], obs[key])
        result["native_closure"] = full.meta["audit"]["closure"]
        result["native_commit"] = full.meta["code"]
        result.update(platform="Explore / Explore", drivers="identical input, raw and half-hour hashes")
        start = 1
    else:
        days, view, start = run.windows()
        result.update(
            platform="Explore / Windows", drivers="matched deck after path relocation, no byte claim on all steps"
        )
    result["days"] = d = daily(days, actual, start)
    result["steps"] = h = half_hours(view, obs)
    result["window_scope"] = dict(
        compact_days=len(actual),
        native_days=len(days),
        compact_steps=len(obs["clock"]),
        native_steps=len(view["clock"]),
    )
    result["overlap_only"] = not (d["first"] == 1 and d["last"] == len(actual) and h["n"] == len(obs["clock"]))
    result["paired_values_ok"] = not (
        d["over"]
        or d["zero_gpp_errors"]
        or d["signs"]
        or h["over"]
        or any(h["events"].values())
        or result.get("altmax", {}).get("over")
    )
    result["water_ok"] = all(abs(v) < 1e-8 for group in ("water", "full_water") for v in result.get(group, {}).values())
    return result
