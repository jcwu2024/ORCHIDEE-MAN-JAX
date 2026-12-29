"""Reduce already sealed observations. Durations are uninterrupted half-hours, never reconstructed states."""

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from ..winter import findings
from . import events


def first(x):
    indices = np.flatnonzero(x)
    return int(indices[0]) + 1 if len(indices) else None


def spans(mask):
    q = np.r_[False, np.ravel(mask), False]
    return np.flatnonzero(q[1:] != q[:-1]).reshape(-1, 2)


def longest(mask):
    pairs = spans(mask)
    if not len(pairs):
        return dict(n=0, length=0, first=None, last=None)
    intervals = pairs[:, 1] - pairs[:, 0]
    left, right = pairs[intervals.argmax()]
    return dict(n=len(pairs), length=int(right - left), first=int(left) + 1, last=int(right))


def recovery(ice, positive, outlet, blocked, *, ambiguous=None):
    """Count clear intervals, never treating ambiguous exit as established thaw."""
    after = []
    ends = spans(ice)
    starts = np.flatnonzero(positive)
    skipped = 0
    for j, (lo, hi) in enumerate(ends):
        end = min(len(ice), hi + 48, ends[j + 1, 0] if j + 1 < len(ends) else len(ice))
        if ambiguous is not None:
            gap = first(ambiguous[hi:end])
            if gap:
                end = hi + gap - 1
        pos = starts.searchsorted(hi)
        if hi == end:
            skipped += 1
            continue
        uptake = int(starts[pos]) + 1 if pos < len(starts) and starts[pos] < end else None
        out = first(outlet[hi:end])
        after.append(
            dict(
                ice_first=int(lo) + 1,
                last_ice=int(hi),
                clear=int(hi) + 1,
                steps=int(hi - lo),
                block=int(blocked[lo:hi].sum()),
                blocked_next_no_flux=int((blocked[lo:hi] & ~positive[lo + 1 : hi + 1]).sum()),
                supply=out + int(hi) if out else None,
                clear_steps=int(end - hi),
                uptake=uptake,
            )
        )
    return dict(
        intervals=len(after),
        skipped=skipped,
        with_uptake=sum(row["uptake"] is not None for row in after),
        with_block=sum(row["block"] > 0 for row in after),
        with_block_then_uptake=sum(row["block"] > 0 and row["uptake"] is not None for row in after),
        longest=max(after, key=lambda row: row["steps"]) if after else None,
        examples=[row for row in after if row["block"]][:8],
    )


def phase_check(total, liquid, frozen, mcr):
    """A diagnostic null for hydrol_soil 6316–6328. Never change recorded water.

    The refreshed post-solve diagnostic need not equal the entering fraction.
    Only a same-layer witness is counted here. No mass tolerance is introduced.
    """
    verify(total.shape == liquid.shape == frozen.shape and total.shape[-1] == 11, "liquid section")
    verify(total.dtype == liquid.dtype == frozen.dtype == np.float64 and 0 < mcr < 1, "water units")
    gap = total > liquid
    null = np.minimum(total, mcr + (total - mcr))
    supported = (null > liquid) & (frozen > 0)

    def steps(mask):
        return int(mask.any(-1).sum())

    return dict(
        entries=total.size,
        different=int(gap.sum()),
        raw=steps(gap),
        same_layer=steps(gap & (frozen > 0)),
        corroborated=steps(supported),
        matches_zero_fraction=steps(gap & (liquid == null)),
        not_explained=steps(gap & (liquid != null) & (frozen == 0)),
        live_equals_null=bool(np.array_equal(liquid, null)),
        largest=float((total - liquid).max()),
        refresh=float(frozen.max()),
    )


def episodes(h):
    """Find a necessary same-state difference, then inspect subsequent *actual* flux."""
    word = h["bits"].ravel()

    def flag(k):
        return events.flag(word, k)

    verify(not any(flag(k).any() for k in events.BAD), "failed step in sealed period")
    ice = flag("actual_ice")
    snow = flag("layer")
    positive = flag("uptake")
    inlet = flag("supply_in")
    outlet = flag("supply_out")
    lifted = flag("no_ice_supply")
    verify(
        len(word) == len(h["clock"]) * 48 and not flag("in_snow")[0] and np.array_equal(snow[:-1], flag("in_snow")[1:]),
        "snow phase",
    )
    np.testing.assert_array_equal(outlet[:-1], inlet[1:])
    verify(not np.any(lifted & ~ice), "off-event intervention")
    # One diagnostic read at the *exit*, not a new trajectory. Never attribute
    # naturally occurring zeros before the freeze or long after it to freezing.
    blocked = ice & ~outlet & lifted
    mask = flag("no_ice_new_layer")
    # 'actual_ice' in the archived bit stream is defined ONLY by mc > mcl.
    # A nonzero gap can also be reproduced by the zero-fraction arithmetic.
    # The bit stream resolves half-hours, not co-location within a layer.
    fraction = flag("hydro_fraction")
    joint = ice & fraction
    result = {}
    for name, arr in (
        ("hydro_ice", ice),
        ("concurrent", joint),
        ("concurrent_supply_block", joint & blocked),
        ("concurrent_root_loss", joint & mask),
        ("concurrent_uptake", joint & positive),
        ("layer", snow),
        ("below_zero", flag("below_zero")),
        ("deep_ice", flag("deep_ice")),
        ("supply_block", blocked),
        ("local_root_loss", mask),
        ("coincident_zero", ice & ~outlet),
        ("ice_and_uptake", ice & positive),
        ("departure", ice & outlet & ~lifted),
    ):
        result[name] = dict(steps=int(arr.sum()), first_k=first(arr), **longest(arr))
    # Report subsequent observations through 48 half-hours, before any renewed ice.
    # These are readback descriptors. There is no threshold on success.
    result["after"] = recovery(ice, positive, outlet, blocked)
    result["after_joint"] = recovery(joint, positive, outlet, blocked, ambiguous=ice ^ fraction)
    for k in (
        "solid_input",
        "liquid_snow",
        "refreeze",
        "melt",
        "root_cut",
        "snow_uptake",
        "thermal_fraction",
        "hydro_fraction",
        "uptake",
        "positive_gpp",
        "active",
    ):
        f = flag(k)
        result[k] = dict(steps=int(f.sum()), first_k=first(f))
    result["aux_only"] = int((flag("hydro_fraction") & ~ice).sum())
    result["gap_only"] = int((ice & ~flag("hydro_fraction")).sum())
    return result


def pool_log(h):
    """Separate low leaf, true zero, loss of projected area, and retained woody stocks."""
    c = h["carbon"]
    n = len(c)
    verify(c.shape == (n, 21) and np.isfinite(c).all() and np.all(c[:, :12] >= 0), "physical stock")
    np.testing.assert_allclose(c[:, :12].sum(1), h["days"][:, 6], rtol=0, atol=1e-10)
    x = c[:, 0]
    tiny = (x > 0) & (x < 1e-8)
    leafless = x == 0
    # PFT area in this record is read by the *following* day's exchange.
    area = h["vegetation"][1:]
    folded = first((x[:-1] > 0) & (area == 0))
    read_no_leaf = x[:-1] * 0.0153 <= 0.01
    return dict(
        first_tiny=first(tiny),
        tiny_days=int(tiny.sum()),
        first_zero=first(leafless),
        zero_days=int(leafless.sum()),
        recovery_zero=first(np.r_[False, leafless[:-1] & ~leafless[1:]]),
        positive_without_area=folded,
        no_fractions_positive=int(((x > 0) & (c[:, 17:].sum(1) == 0)).sum()),
        deactivated=int(read_no_leaf.sum()),
        inactive_gpp_nonzero=int(((h["days"][1:, 0] != 0) & read_no_leaf).sum()),
        tiny_to_green=int((tiny[:-1] & (x[1:] >= 1e-8)).sum()),
        end_leaf=float(x[-1]),
        end_stems=c[-1, 1:5].tolist(),
        end_fine_root=float(c[-1, 5]),
        end_reserve=float(c[-1, 7]),
        negative_maintenance_inactive_days=int((read_no_leaf & (h["days"][1:, 4] < 0)).sum()),
        zero_inlet_turnover=float(h["days"][1:, 9][leafless[:-1]].sum()),
        zero_inlet_death=float(h["days"][1:, 8][leafless[:-1]].sum()),
        positive_leaf_zero_area_days=int(((x[:-1] > 0) & (area == 0)).sum()),
    )


def december(h, dec, log):
    """Observe status before a year *with a successor*, not at the end of 2010 alone."""
    n = len(dec["column.clock"])
    verify(n * 365 == len(h["days"]), "year count")
    np.testing.assert_array_equal(dec["column.clock"], np.arange(1, n + 1) * 17520)
    np.testing.assert_array_equal(dec["column.plant.carbon"], h["carbon"][364::365])
    gap = dec["column.fast.soil.soil.mc"] - dec["liquid"]
    mass = dec["pack.snow"][:, 0]
    full = gap.max(1) > 0
    extra = dec["frozen"].max(1) > 0
    total = dec["column.fast.soil.soil.mc"]
    mcr = log["input"]["materials"]["mcr"]
    cold = ((np.minimum(total, mcr + (total - mcr)) > dec["liquid"]) & (dec["frozen"] > 0)).any(1)
    alt = dec["active.altmax"][:, 0, 1]
    np.testing.assert_array_equal(mass, h["swe_end"][364::365])
    np.testing.assert_array_equal(alt, h["altmax"][364::365])
    np.testing.assert_array_equal(full, h["ice_end"][364::365] > 0)
    np.testing.assert_array_equal(h["supply_end"][364::365][:-1], h["supply_first"][365::365])
    np.testing.assert_array_equal(dec["column.fast.humrel"], h["supply_end"][364::365])
    if n > 1:
        np.testing.assert_array_equal(full[:-1], events.flag(h["bits"][364::365][:-1, -1], "actual_ice"))
        np.testing.assert_array_equal(mass[:-1] > 0, events.flag(h["bits"][365::365, 0], "in_snow"))
    result = []
    zz = np.asarray(log["input"]["znh_m"]).ravel()
    verify(zz.shape == (11,), "hydrology nodes")
    for i in range(n - 1):
        y = 1961 + i
        d = (i + 1) * 365
        replay = log["restarts"].get(str(y))
        # hydrol_var_init excludes the surface node. ALT=0 does not crop.
        count = 10 if alt[i] == 0 else int((zz[1:] < alt[i]).sum())
        verify(count == h["roots_first"][d], "annual root geometry")
        if full[i] or mass[i] > 0 or y in (1961, 1990, 1995, 2009):
            verify(replay and replay["bits_different"] == 0, "missing witnessed handoff")
        result.append(
            dict(
                year=y,
                gap=bool(full[i]),
                actual=bool(cold[i]),
                joint=bool(full[i] and extra[i]),
                aux=bool(extra[i]),
                water_mm=float(h["ice_end"][d - 1]),
                swe_mm=float(mass[i]),
                first_out_snow=bool(events.flag(h["bits"][d, 0], "layer")),
                first_out_ice=bool(events.flag(h["bits"][d, 0], "actual_ice")),
                altmax=float(alt[i]),
                depth_limits=bool(0 < alt[i] <= zz[-1]),
                roots_last=int((dec["column.fast.soil.soil.roots"][i] > 0).sum()),
                roots_expected=count,
                roots_first=int(h["roots_first"][d]),
                supply_last=float(h["supply_end"][d - 1]),
                supply_after=float(h["supply_after"][d]),
                restarted=bool(replay),
            )
        )
    return result


def survey(h, jan, dec, log):
    n = len(h["days"])
    verify(h["days"].shape == (n, 10) and h["bits"].shape == (n, 48) and n == log["validated_days"], "daily fields")
    np.testing.assert_array_equal(h["clock"], np.arange(1, n + 1) * 48)
    np.testing.assert_array_equal(jan["column.clock"], np.arange(n // 365) * 17520 + 48)
    np.testing.assert_array_equal(jan["column.plant.carbon"], h["carbon"][::365])
    budget = findings.budget(h["days"])
    verify(
        budget["all_ok"]
        and h["water_peak"].max() < 1e-8
        and h["snow_error"].max() < 1e-8
        and h["uptake_error"].max() < 1e-12
        and h["energy"].max() < 1e-7
        and h["soil"].max() < 1e-8,
        "strict native conservation",
    )
    close = log["closure"]["closure"]
    for key in ("soil", "evaporation", "canopy", "energy"):
        verify(close[key] < (1e-7 if key == "energy" else 1e-8), "bad budget")
    links = december(h, dec, log)
    stats = dict(
        events=episodes(h),
        pools=pool_log(h),
        restarted=list(log["restarts"]),
        budget=budget,
        closure=close,
        uptake_error=float(h["uptake_error"].max()),
        water_max=float(h["water_peak"].max()),
        snow_error=float(h["snow_error"].max()),
        ice_mm=float(h["ice_peak"].max()),
        swe_mm=float(h["swe_peak"].max()),
        cumulative_mm={k: float(h[k].sum()) for k in ("sub", "melt", "refreeze", "uptake")},
        max_supply_gain=float(h["h_max"].max()),
        min_supply_gain=float(h["h_min"].min()),
        us_effect=float(h["us_gap"].max()),
        negative=int((h["days"][:, 0] < 0).sum()),
        zero=int((h["days"][:, 0] == 0).sum()),
        min_soil=float(h["heat_min"].min()),
        min_air=float(h["air_min"].min()),
        min_surface=float(h["surface_min"].min()),
        ice_years=[z for z in links if z["gap"] or z["aux"]],
        snow_years=[z for z in links if z["swe_mm"] > 0],
        alt_years=[z for z in links if z["depth_limits"]],
        minimum_alt=min((z["altmax"] for z in links), default=None),
        resupply=sum(z["supply_last"] == 0 and z["supply_after"] > 0 for z in links),
    )
    return stats, links
