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
    "plus": "249.0-113.0",
    "snow319": "319.0-057.0",
    "snow329": "329.0-053.0",
}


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


@contextmanager
def bind(name, temp, log, *, years=2):
    """No access to archived labels or trajectories, including the independent split."""
    plan = json.loads(inv.pinned(TR / "population.json", inv.PLAN))
    row = plan["sites"][POINTS[name]]
    verify(row["site"] == POINTS[name] and row["isolation"] == "train", "training input only")
    inv.pinned(TR / "decks.zip", plan["decks"])
    receipt = json.loads(inv.pinned(TR / "raw-01/receipt.json", COLUMNS))
    verify(receipt["plan"] == inv.PLAN and receipt["order"] == list(plan["sites"]), "column manifest")
    weather = drivers.weather_reader(TR / "decks.zip")
    records = drivers.assets(RT, plan)
    log.update(name=name, site=POINTS[name], deck=row["paper"]["deck"], plan=inv.PLAN, columns=COLUMNS)
    with drivers.raw_reader(TR, receipt, row, records):
        original = dm._read_forcing_land_cache

        @lru_cache(maxsize=3)
        def select(config, year, indices):
            base = original(config, year, indices)
            if name == "cross" and year == 1961:
                return transpose(base, original(config, 1962, indices))
            return base

        raw_year = source.raw_year

        def checked(ctx, year, records):
            # First authenticate the unmodified series including both raw
            # NetCDF endpoints. Only the private in-memory DIM2 view changes.
            with patch.object(dm, "_read_forcing_land_cache", original):
                raw = raw_year(ctx, year, records)
            if name == "cross" and year == 1961:
                log["unaltered_raw"] = drivers.arrays_sha(raw)
                indices = tuple(map(tuple, ctx.first_step_bundle.domain.forcing_indices_zero_based))
                altered = select(str(Path(ctx.config_path).resolve()), year, indices)
                for key in source.RAW:
                    array = np.asarray(getattr(altered, key)).reshape(365, 4)
                    np.testing.assert_array_equal(raw[key][:-6], array[:-6])
                    raw[key] = array
            return raw

        with patch.object(dm, "_read_forcing_land_cache", select), patch.object(source, "raw_year", checked):
            start, ctx, payload = drivers.cold_inputs(RT, TR, row, temp, log)
            verify(ctx.hydrol_humcste[13] == 0.8 and ctx.hydrol_ok_leak and not ctx.hydrol_ok_pc, "root controls")
            binding = driver._source_clock_setup(ctx).runtime.binding
            pieces = []
            log["weather"] = []
            for entry, raw, part in islice(weather(ctx, payload, records), years):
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
                pieces.append(part)
            verify(len(pieces) == years, "missing driver years")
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
                intervention=name == "cross",
                dz_mm=np.asarray(start["site"].water.dz).tolist(),
                znh_m=(np.asarray(start["site"].water.zz) / 1000).tolist(),
                executed=dict(log["effective"], VCMAX25=float(params[0])),
            )
            options = snow.optics(ctx.run_def_values)
            log["optics"] = {k: np.asarray(v).tolist() for k, v in options["albedo"].items()}
            log["optics"]["snowcri_alb"] = options["cri"]
            yield dict(start, params=params, optics=options), days, ctx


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
