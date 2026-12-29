"""Offline attribution tests. Never feed replays or the native observer to a column."""

import io
import json

import numpy as np

from ..global_validation.domain_readback import require
from . import annual, compare, findings, radiation, solar
from . import longterm as lt
from .records import WINTER


def sunlight(run, original):
    """Authenticate pre/post weather every year. Keep both native and pack coverage explicit."""
    a, b = original.meta["input"], run.meta["input"]
    q = run.meta["sunlight"]
    require(run.arm.startswith("sun-") and run.meta["finished"] and not run.meta["release"], "invalid shortwave test")
    require(a == dict(b, weather=a["weather"]) and len(a["weather"]) == len(b["weather"]), "other site changes")
    data = run.archive.read(WINTER / "deploy" / solar.CAPSULE, solar.PIN)
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        pack = json.loads(z[run.site + ".meta"].tobytes())
    require(q["file"] == solar.PIN and q["input"] == pack["source"] and pack["site"] == run.site, "other solar file")
    require(pack["date0"] == b["date0"] and pack["indices"] == b["forcing_indices"], "clock or cell")
    i0 = 2 if run.arm == "sun-cross" else 0
    require(len(q["rows"]) == len(b["weather"]) - i0 and a["weather"][:i0] == b["weather"][:i0], "altered prefix")
    for old, now, row, issued, jan in zip(
        a["weather"][i0:], b["weather"][i0:], q["rows"], pack["years"][i0:], run.meta["january"][i0:], strict=True
    ):
        require(
            old == dict(now, half=row["prior"])
            and now["raw"] == issued["raw"]
            and now["half"] == issued["half"] == row["current"]
            and row["year"] == now["year"]
            and not annual.meteorology(jan, issued),
            "unverified forcing change",
        )
        require(
            0 <= row["gate"] <= row["count"] <= 17520 and np.isfinite(row["peak"]) and row["peak"] >= 0,
            "bad solar record",
        )
    original_pack = None
    if i0 == 0:
        original_pack = radiation.check(run)
        require(
            not original_pack["half_hash_different"]
            and not original_pack["first_day_digest_changes"]
            and not original_pack["observed"]["differing"],
            "mismatched weather window",
        )
    return dict(
        file=solar.PIN,
        parent=original.label,
        first=1961 + i0,
        years=len(q["rows"]),
        differing=sum(r["count"] for r in q["rows"]),
        peak=max(r["peak"] for r in q["rows"]),
        activations=sum(r["gate"] for r in q["rows"]),
        signed_J_m2=sum(r["signed_J_m2"] for r in q["rows"]),
        source_pack=original_pack,
        full_weather_byte_claim=False,
    )


def aligned(run):
    """Own cold start, live days, sealed Decembers and independent replays of the first days."""
    b = run.meta
    require(
        run.arm in ("sun-check", "sun-natural", "sun-plus")
        and b["finished"]
        and b["ctrl_exact"]
        and not b["release"]
        and b["january_exact"],
        "failed cold run",
    )
    n = 758 if run.arm == "sun-check" else 18250
    days = run.read("daily")
    table = days["days"]
    require(
        table.shape == (n, 10)
        and days["carbon.valid"].all()
        and b["audit"]["days"] == n
        and b["audit"]["last_clock"] == n * 48
        and table[0, 7] == b["audit"]["amount"],
        "daily integrity",
    )
    np.testing.assert_array_equal(days["clock"], np.arange(1, n + 1) * 48)
    np.testing.assert_array_equal(days["obs"], table[:, :6])
    for j, k in ((6, "live_carbon"), (8, "death"), (9, "turnover")):
        np.testing.assert_array_equal(days["carbon." + k], table[:, j])
    fields = run.read("years")
    dec = [lt.endpoint(fields, y) for y in range(1961, 1961 + n // 365)]
    dawn = run.read("dawn")
    count = 1 + (n - 1) // 365
    require(
        len(dawn["column.clock"]) == count
        and set(b["january_controls"]) == {str(1961 + i) for i in range(1, count)}
        and not any(t["bits_different"] for t in b["january_controls"].values()),
        "January",
    )
    for i, state in enumerate(dec):
        require(not lt.same_record(state, days, 365 * (i + 1) - 1)["differences"], "December")
    for i in range(count):
        require(not lt.same_record(annual.row(dawn, i), days, 365 * i)["differences"], "first day or replay")
    require(not lt.same_record(run.read("end"), days, -1)["differences"], "last day")
    if n == 18250:
        require(not findings.bits(run.read("end"), dec[-1])["differences"], "terminal state")
    expected = [y for y in (1961, 1962, 1990, 1995, 2009) if y < 1960 + count]
    for year in expected:
        key = "before-" + str((year - 1960) * 365)
        require(
            not b["restores"][key]["bits_different"]
            and not findings.bits(run.read(key), dec[year - 1961])["differences"],
            "December replay",
        )
    soil = {k: compare.peak(days["ledger." + k]) for k in lt.PHYSICAL}
    require(all(v == b["audit"]["closure"][k] for k, v in soil.items()), "heat or water audit")
    world = b["snow_maxima_after_first_day"]
    require(not world["snow_depth"] and not any(row["snow"] for row in b["input"]["weather"]), "unexpected snow")
    carbon = findings.budget(table)
    native, ref = annual.check(run, dec, dawn, table)
    checks = dict(
        annual=not ref["beyond"],
        daily=ref["daily_ok"],
        weather=ref["weather_equal"],
        reference_budget=ref["native_budget"]["all_ok"],
        carbon=carbon["all_ok"],
        energy=soil["energy"] < 1e-7,
        water=max(soil[k] for k in lt.PHYSICAL[:-1]) < 1e-8 and max(world.values()) < 1e-8,
        january=True,
    )
    return dict(daily=days, table=table, dec=dec, dawn=dawn, reference=native[:n]), dict(
        n=n,
        checks=checks,
        closure=soil,
        combined_after_day1=world,
        live=carbon,
        native=ref,
        independent_long=n == 18250,
        restart_years=expected,
        decembers=len(dec),
        january=count,
        observed_checks=all(checks.values()),
        original_rejections=b["original_rejections"],
        zero_gpp=int((table[:, 0] == 0).sum()),
        negative_days=int((table[:, 0] < 0).sum()),
        cold_days=(np.flatnonzero(days["ledger.heat_min"] <= 273.15) + 1).tolist(),
        min_temperature=float(days["ledger.heat_min"].min()),
        release=False,
        training=False,
    )


def verify_history(runs):
    """Only the documented weather intervals and parameter can differ."""
    original = runs["natural"].meta
    check = original["input"]
    summary = {}
    for key, years in (
        ("natural", []),
        ("cross", [1961]),
        ("repeat", [1961, 1962]),
        ("plus", []),
        ("sun-natural", []),
        ("sun-plus", []),
        ("sun-cross", [1961, 1962]),
    ):
        m = runs[key].meta
        expected = runs["sun-natural"].meta if key.startswith("sun-") else original
        x = m["input"]
        tag = key.removeprefix("sun-")
        allowed = {"name", "weather", "parameters", "executed", "intervention", "unaltered_raw", "january_raw"}

        def keep(p):
            return {k: v for k, v in p.items() if k not in allowed}

        params = check["parameters"].copy()
        if tag == "plus":
            params[0] *= 1.1
        require(
            keep(x) == keep(check)
            and x["name"] == tag
            and x["parameters"] == params
            and x["executed"] == dict(check["executed"], VCMAX25=params[0])
            and x["intervention"] == (tag in ("cross", "repeat")),
            "configuration or ecological parameters changed",
        )
        different = []
        for y, left, right, j, k in zip(
            range(1961, 2011),
            expected["input"]["weather"],
            x["weather"],
            expected["january"],
            m["january"],
            strict=True,
        ):
            require(
                y == left["year"] == right["year"] == j["year"] == k["year"]
                and j["co2"] == k["co2"]
                and left["original_sha"] == right["original_sha"],
                "year, source or CO2",
            )
            if left != right:
                different.append(y)
            else:
                require(j == k, "same half-hour weather with a different January record")
        require(different == years, "unexpected weather years")
        summary[key] = dict(
            baseline=expected["arm"],
            years_with_different_drivers=years,
            matching_years=50 - len(years),
            vcmax25=params[0],
        )
    return summary


def date(i):
    return [1961 + int(i) // 365, 1 + int(i) % 365]


def first(mask):
    hit = np.flatnonzero(mask)
    return dict(n=len(hit), first=date(hit[0]) if len(hit) else None)


def landmark(x, i):
    """Water availability counts daylight intervals with HUMREL, not uptake."""
    return dict(
        year_day=date(i),
        available_intervals=int(x["ledger.water_available"][i]),
        min_soil_K=float(x["ledger.heat_min"][i]),
        positive_root_nodes_at_midnight=(np.flatnonzero(x["roots"][i] > 0) + 1).tolist(),
        water_growth=float(x["carbon.growth_water"][i]),
        gpp_npp=x["days"][i, :2].tolist(),
        agb_bgb=x["days"][i, 2:4].tolist(),
    )


def feedback(base, other, *, begin=0, reference=False):
    """Descriptive scales and timings only. No replacement acceptance criteria."""
    a, b = base["daily"], other["daily"]
    for z in (a, b):
        np.testing.assert_array_equal(z["ledger.active_roots"], (z["roots"] > 0).sum(1))
        require(z["days"].shape == (18250, 10) and 0 <= begin < 18250, "whole daily record")
    after = np.arange(18250) >= begin
    flags = dict(
        water_intervals=a["ledger.water_available"] != b["ledger.water_available"],
        active_count=a["ledger.active_roots"] != b["ledger.active_roots"],
        active_mask=np.any((a["roots"] > 0) != (b["roots"] > 0), axis=1),
        growth_wet=(a["carbon.growth_water"] > 0) != (b["carbon.growth_water"] > 0),
        gpp_zero=(a["days"][:, 0] == 0) != (b["days"][:, 0] == 0),
        npp_sign=np.sign(a["days"][:, 1]) != np.sign(b["days"][:, 1]),
    )
    summary = {}
    for k, mask in flags.items():
        hits = after & mask
        stat = summary[k] = first(hits)
        if stat["n"]:
            i = np.flatnonzero(hits)[0]
            stat.update(baseline=landmark(a, i), alternative=landmark(b, i))
    scale = {}
    d = b["days"] - a["days"]
    for j, name in enumerate(("gpp", "npp", "agb", "bgb")):
        delta = abs(d[:, j])
        index = begin + np.argmax(delta[begin:])
        scale[name] = dict(
            peak=delta[index].item(),
            signed=d[index, j].item(),
            date=date(index),
            above={str(t): first(after & (delta > t)) for t in [1e-8, 0.01, 0.1]},
        )
    return dict(
        from_inclusive=date(begin),
        gates=summary,
        scales=scale,
        full_carbon_difference=dict(
            gpp=float(d[:, 0].sum()),
            npp=float(d[:, 1].sum()),
            death=float(d[:, 8].sum()),
            turnover=float(d[:, 9].sum()),
            seed=float(d[:, 7].sum()),
            last_live=float(d[-1, 6]),
            residual=float(d[-1, 6] - d[:, 7].sum() - d[:, 1].sum() + d[:, 8].sum() + d[:, 9].sum()),
        ),
        yearly_gate_differences={key: mask.reshape(50, 365).sum(1).tolist() for key, mask in flags.items()},
        annual=lt.effect(base, other, reference=reference),
        no_causal_claim=True,
    )


def control(data, reference):
    """Read-only response checks for the aligned weather against this host's original."""
    # Both arms must refer to exactly the same saved independent full trajectory.
    np.testing.assert_array_equal(data["reference"], reference["reference"][: len(data["table"])])
    delta = compare.daily(reference["table"], data["table"], 1)
    if len(data["table"]) == 18250:
        delta["trajectory"] = feedback(reference, data)
    return delta


def compare_prefix(short, long):
    day = short["daily"]
    n = len(day["clock"])
    require(1 < n < len(long["table"]), "comparison length")
    return findings.bits(day, {k: v[:n] for k, v in long["daily"].items()})
