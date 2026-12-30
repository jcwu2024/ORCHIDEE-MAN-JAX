"""Numeric, source-timed window handoff. No training or model fallback.

Snowf is an additional channel. The existing 13 predictor positions
keep their meanings. Never infer a snow rate from rainfall or temperature.
"""

import numpy as np

from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity, phase_scan
from ..renewal import records
from .core import day_number

SCHEMA = 1
STATS = ("thermal", "hydro", "latent", "surface", "entry", "liquid_gap", "snow_balance", "total_balance", "snow_depth")


def atmosphere(days):
    """Legacy meteorology (incl. log1p rain per step and CO2) plus log1p snow per step."""
    met = np.asarray(days.met)
    rain = np.asarray(days.air.precip_rain)
    mass = np.asarray(days.precip_snow)
    verify(
        met.shape == mass.shape + (13,)
        and rain.shape == mass.shape
        and mass.shape[-1] == 48
        and mass.dtype == met.dtype == rain.dtype == np.float64
        and np.isfinite(met).all()
        and np.all(rain >= 0)
        and np.all(mass >= 0),
        "invalid precipitation schema",
    )
    np.testing.assert_array_equal(met[..., 7], rain / 1800.0)
    np.testing.assert_array_equal(met[..., 8], mass / 1800.0)
    x = np.concatenate(
        (
            met[..., :7],
            np.log1p(met[..., 7:8] * 1800.0),
            met[..., 9:],
            np.asarray(days.air.ccanopy)[..., None],
            np.log1p(mass)[..., None],
        ),
        axis=-1,
    )
    verify(x.shape == mass.shape + (14,) and np.isfinite(x).all(), "forcing width")
    return dict(weather=x, rain_mm=rain, snow_mm=mass, Snowf=met[..., 8])


def take(fields, group):
    tag = group + "."
    return {k[len(tag) :]: v for k, v in fields.items() if k.startswith(tag)}


def state_parts(data):
    extra = (
        {"liquid", "frozen"}
        | {"active." + k for k in activity.AltCalcDocResult._fields}
        | {"pack." + k for k in activity.snow.Pack._fields}
    )
    verify(
        len(data) == 70 and len(extra) == 25 and extra.issubset(data) and len(take(data, "column")) == 45,
        "missing full phase state",
    )
    return extra


def force_prefix(entries, n):
    def named(tag, cls):
        sample = take(entries, tag)
        verify(set(sample) == set(cls._fields), "prefix " + tag)
        return cls(**sample)

    a = named("forcing", carbon.CompactCarbonForcing)
    b = named("ledger", model.Ledger)
    stats = take(entries, "stats")
    verify(set(stats) == set(STATS) and entries["ice"].shape == (n, 11), "prefix phase")
    p = phase_scan.Prefix(a, b, entries["ice"], stats)
    schema = pkg.flatten(p)
    verify(
        schema.keys() == entries.keys()
        and all(v.shape[0] == n for v in schema.values())
        and a.gpp.shape == (n,)
        and a.stempdiag.shape == a.shumdiag.shape == (n, 11),
        "incomplete daily prefix",
    )
    return p


def identity(start, day, deck_hash, code):
    from research.monthly_coarse_graining.delivery_capture import sha

    verify(len(code) == 40 and len(deck_hash) == 64, "code or driver receipt")
    content = dict(
        version=SCHEMA,
        code=code,
        deck=deck_hash,
        initial=records.tree_signature(pkg.flatten(start)),
        day=records.tree_signature(pkg.flatten(day)),
    )
    return sha(records.encode(content))


def checkpoint(state, prefix, start, day, deck_hash, code):
    """A named record after the last interval applied. No truth fields from later steps."""
    k = int(state.clock)
    n = k % 48
    verify(0 < n < 48 and k - n + 48 == int(day.end_clock) and day.new_year == ((k - n) % 17520 == 0), "window clock")
    fields = pkg.flatten(state)
    state_parts(fields)
    force_prefix(pkg.flatten(prefix), n)
    np.testing.assert_array_equal(prefix.ice[-1], state.frozen)
    np.testing.assert_array_equal(day.dayno, day_number(k - n + np.arange(1, 49)))
    np.testing.assert_array_equal(day.air.temp_air[:n], prefix.forcing.air)
    return pkg.flatten(
        dict(
            version=SCHEMA,
            k=k,
            dt=1800,
            identity=np.frombuffer(bytes.fromhex(identity(start, day, deck_hash, code)), np.uint8),
            state=state,
            prefix=prefix,
            active_moisture=prefix.forcing.shumdiag > 0,
            met=atmosphere(day),
            istp=k - n + np.arange(1, 49),
            dayno=day.dayno,
            new_year=day.new_year,
            params=start["params"],
            optics=start["site"].snow["optics"],
            arjv=start["site"].arjv,
            usda=start["site"].heat.njsc,
            salinity_control=start["site"].salt,
            tide=start["site"].tide,
        )
    )


def restore(data, expected_clock, start, day, deck_hash, code, prototype):
    """Static data and meteorology must be supplied by the same authenticated reader."""
    verify(int(data["k"]) == expected_clock and data["version"] == SCHEMA and data["dt"] == 1800, "wrong cut")
    raw = take(data, "state")
    state_parts(raw)
    state = activity.restore(raw, expected_clock, prototype, within_day=True)
    prior = force_prefix(take(data, "prefix"), expected_clock % 48)
    want = checkpoint(state, prior, start, day, deck_hash, code)
    verify(records.tree_signature(want) == records.tree_signature(data), "wrong weather, static inputs or mask")
    return state, prior
