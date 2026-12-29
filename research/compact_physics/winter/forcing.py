"""Bounded test arms on source-clock DIM2 weather, shared by both integrations."""

import json
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np

from jax_orchidee.driver import domain as dm
from jax_orchidee.driver import orchestration as driver
from research.monthly_coarse_graining import compact_driver as cd
from research.monthly_coarse_graining import teacher50_source as source
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity, snow
from ..global_validation import drivers
from ..global_validation import inventory as inv
from ..supply.quota import RT

TR = RT / "transfer" / ("compact-669-" + inv.PLAN[:12])
COLUMNS = "db6a767ffec72f08039c933132ad35811fac2950bb5f419b9478cd256496f60b"
POINTS = {
    "warm": "141.0-075.0",
    "natural": "249.0-113.0",
    "neighbor": "249.0-115.0",
    "cross": "249.0-113.0",
    "repeat": "249.0-113.0",
    "plus": "249.0-113.0",
    "snow319": "319.0-057.0",
    "snow329": "329.0-053.0",
    "shift089": "089.0-119.0",
}


def snow_boundary(base, donor, year, *, repeat_d11=False):
    """D5–10 then D11–15 originally. D6–11 then D11–15 only for the separate carry test."""
    verify(year in (1961, 1962), "two-year diagnostic only")
    dec = slice(20, 44) if repeat_d11 else slice(16, 40)
    dst, src = (slice(-24, None), dec) if year == 1961 else (slice(20), slice(40, 60))
    fields = {}
    for name in source.RAW:
        a, b = np.asarray(getattr(base, name)), np.asarray(getattr(donor, name))
        verify(a.shape == b.shape == (1460, 1, 1), name)
        v = a.copy()
        v[dst] = b[src]
        verify(np.isfinite(v).all() and (name != "Snowf" or v[dst].sum() > 0), "missing wet storm")
        fields[name] = v
    return replace(base, **fields)


def transpose(base, donor):
    """Move the *joint* 1962 D16–21 samples to 1961 D360–365. No derived states."""
    fields = {}
    for name in source.RAW:
        a, b = np.asarray(getattr(base, name)), np.asarray(getattr(donor, name))
        verify(a.shape == b.shape == (1460, 1, 1), name)
        q = a.copy()
        q[-24:] = b[60:84]
        if name in ("Rainf", "Snowf"):
            verify(not a[-24:].any() and not q[-24:].any(), "wet donor or recipient")
        verify(np.isfinite(q).all(), name)
        fields[name] = q
    return replace(base, **fields)


def repeat_cold(base):
    """Move D21–23 to D1–3. DIM2 starts from record four of the NEW year.

    Repeating D21 keeps that sample equal to the end of the transposed
    December, without overriding any step of the source interpolator.
    """
    fields = {}
    for name in source.RAW:
        a = np.asarray(getattr(base, name))
        verify(a.shape == (1460, 1, 1), name)
        q = a.copy()
        q[:12] = a[80:92]
        if name in ("Rainf", "Snowf"):
            verify(not a[:12].any() and not q[:12].any(), "wet January donor or recipient")
        verify(np.isfinite(q).all(), name)
        fields[name] = q
    return replace(base, **fields)


@contextmanager
def bind(name, temp, log, *, years=2, sunlight=None, repeat_d11=False):
    """No access to archived labels or trajectories, including the independent split."""
    if repeat_d11:
        verify(name == "shift089" and years == 2 and sunlight is None, "bounded repeat storm")
        log["repeat_d11"] = True
    plan = json.loads(inv.pinned(TR / "population.json", inv.PLAN))
    point = "221.0-107.0" if name == "leaf221" else POINTS[name]
    row = plan["sites"][point]
    verify(row["site"] == point and row["isolation"] == "train", "training input only")
    inv.pinned(TR / "decks.zip", plan["decks"])
    receipt = json.loads(inv.pinned(TR / "raw-01/receipt.json", COLUMNS))
    verify(receipt["plan"] == inv.PLAN and receipt["order"] == list(plan["sites"]), "column manifest")
    weather = drivers.weather_reader(TR / "decks.zip")
    records = drivers.assets(RT, plan)
    log.update(name=name, site=point, deck=row["paper"]["deck"], plan=inv.PLAN, columns=COLUMNS)
    with drivers.raw_reader(TR, receipt, row, records):
        original = dm._read_forcing_land_cache

        @lru_cache(maxsize=3)
        def select(config, year, indices):
            base = original(config, year, indices)
            if name == "shift089":
                return snow_boundary(base, original(config, 1962, indices), year, repeat_d11=repeat_d11)
            if name in ("cross", "repeat") and year == 1961:
                return transpose(base, original(config, 1962, indices))
            if name == "repeat" and year == 1962:
                return repeat_cold(base)
            return base

        raw_year = source.raw_year

        def checked(ctx, year, records):
            # First authenticate the unmodified series including both raw
            # NetCDF endpoints. Only the private in-memory DIM2 view changes.
            with patch.object(dm, "_read_forcing_land_cache", original):
                raw = raw_year(ctx, year, records)
            december = name in ("cross", "repeat", "shift089") and year == 1961
            if december or (name in ("repeat", "shift089") and year == 1962):
                log["unaltered_raw" if december else "january_raw"] = drivers.arrays_sha(raw)
                indices = tuple(map(tuple, ctx.first_step_bundle.domain.forcing_indices_zero_based))
                altered = select(str(Path(ctx.config_path).resolve()), year, indices)
                for key in source.RAW:
                    array = np.asarray(getattr(altered, key)).reshape(365, 4)
                    stable = slice(None, -6) if december else slice(5 if name == "shift089" else 3, None)
                    np.testing.assert_array_equal(raw[key][stable], array[stable])
                    if name == "shift089":
                        study = original(str(Path(ctx.config_path).resolve()), 1962, indices)
                        source_values = np.asarray(getattr(study, key)).reshape(365, 4)
                        if december:
                            selected = source_values[5:11] if repeat_d11 else source_values[4:10]
                            np.testing.assert_array_equal(selected, array[-6:])
                        else:
                            np.testing.assert_array_equal(source_values[10:15], array[:5])
                    elif not december:
                        np.testing.assert_array_equal(raw[key][20:23], array[:3])
                    raw[key] = array
            return raw

        with patch.object(dm, "_read_forcing_land_cache", select), patch.object(source, "raw_year", checked):
            start, ctx, payload = drivers.cold_inputs(RT, TR, row, temp, log)
            verify(ctx.hydrol_humcste[13] == 0.8 and ctx.hydrol_ok_leak and not ctx.hydrol_ok_pc, "root controls")
            binding = driver._source_clock_setup(ctx).runtime.binding
            pieces, manifests = [], []
            log["weather"] = []
            if sunlight is not None:
                from . import solar

                verify(name in ("natural", "warm", "plus", "cross"), "unsupported radiation control")
                adjust = solar.control(row["site"], log, sunlight)
            for entry, raw, part in islice(weather(ctx, payload, records), years):
                if sunlight is not None:
                    entry, part = adjust(entry, raw, part)
                log["weather"].append(
                    dict(
                        year=entry["year"],
                        original_sha=entry["forcing_sha256"],
                        raw=drivers.arrays_sha(raw),
                        half=drivers.arrays_sha(part),
                        min_air=float(part["temp_air"].min()),
                        rain=float(part["precip_rain"].sum()),
                        snow=float(part["precip_snow"].sum()),
                    )
                )
                manifests.append({k: entry[k] for k in ("year", "co2", "first_forcing")})
                pieces.append(part)
            verify(len(pieces) == years, "missing driver years")
            if name == "repeat" or repeat_d11:
                # readdim2.f90:1424–1444 and 1552–1556. Do not force an
                # artificial continuous value: check the unmodified operator.
                for k in ("temp_air", "qair", "u", "v", "lwdown"):
                    last = pieces[0][k][-1, -1]
                    jan = pieces[1][k][0]
                    np.testing.assert_array_equal(last, jan[-1])
                    np.testing.assert_array_equal((jan[11] - last) * (1 / 12) + last, jan[0])
            data = source.join(pieces)
            for k in source.STATIC:
                np.testing.assert_array_equal(data[k], getattr(payload, k))
            days = unpack(data, binding)
            log["reset_steps"] = days.end_clock[0].item() - 47 + np.flatnonzero(days.dayno[:365] == 2)
            log["reset_steps"] = log["reset_steps"].tolist()
            verify(len(log["reset_steps"]) == 48, "expected exactly one day of altcalc reset")
            params = start["params"].copy()
            if name == "plus":
                verify(params[0] == 55.9375, "unmatched VCMAX25")
                params[0] *= 1.1
            log.update(
                parameters=params.tolist(),
                arjv=float(start["site"].arjv),
                intervention=name in ("cross", "repeat", "shift089"),
                dz_mm=np.asarray(start["site"].water.dz).tolist(),
                znh_m=(np.asarray(start["site"].water.zz) / 1000).tolist(),
                executed=dict(log["effective"], VCMAX25=float(params[0])),
            )
            options = snow.optics(ctx.run_def_values)
            log["optics"] = {k: np.asarray(v).tolist() for k, v in options["albedo"].items()}
            log["optics"]["snowcri_alb"] = options["cri"]
            yield dict(start, params=params, optics=options, january=manifests), days, ctx


def unpack(data, binding):
    istp = data["istp"]
    n = len(istp)
    verify(binding.calendar == "noleap" and binding.dt == 1800 and n % 365 == 0, "source calendar")
    np.testing.assert_array_equal(istp, np.arange(1, 48 * n + 1).reshape(n, 48))
    np.testing.assert_array_equal(data["new_year"], np.arange(n) % 365 == 0)

    def source_day(k):
        _, month, day, _ = binding.provider.itau2ymds(int(k), binding.dt)
        return (month - 1) * 30 + day

    # IOIPSL on the absolute istp (including midnight), never the ordinal of the row.
    frame = np.array([source_day(i) for i in range(1, 17521)], np.int32)
    for year in range(n // 365):
        for k in (1, 47, 48, 49, 95, 96, 97, 17520):
            clock = binding.clock_at_istp(17520 * year + k)
            verify(frame[k - 1] == (clock.month - 1) * 30 + clock.day, "calendar changed")
    dayno = np.tile(frame, n // 365).reshape(n, 48)
    for k in (*cd.Atmosphere._fields, "precip_snow"):
        a = data[k]
        verify(a.shape == (n, 48) and a.dtype == np.float64 and np.isfinite(a).all(), k)
    for k in ("qair", "swdown", "lwdown", "precip_rain", "precip_snow"):
        verify((data[k] >= 0).all(), k)
    for k in ("temp_air", "zlev", "zlevuv", "pb", "ccanopy"):
        verify((data[k] > 0).all(), k)
    met = cd.weather(dict(data, t2m=data["temp_air"], rain=data["precip_rain"]))
    return activity.Days(
        cd.Atmosphere(*(data[k] for k in cd.Atmosphere._fields)),
        met,
        data["new_year"],
        istp[:, -1],
        dayno,
        data["precip_snow"],
    )
