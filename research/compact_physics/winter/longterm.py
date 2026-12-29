"""Same-column extension, observational controls, annual stocks and paired response."""

import numpy as np

from ..global_validation.domain_readback import require
from . import annual, compare, findings
from .records import digest, join

YEARS = np.arange(1961, 2011)
PHYSICAL = ["soil", "canopy", "evaporation", "energy"]
BIO = ["AGB", "BGB"]


def field_views(state):
    return {
        "clock": state["column.clock"],
        "roots": state["column.fast.soil.soil.roots"],
        "moisture": state["column.fast.soil.soil.mc"],
        "temperature": state["column.fast.thermal.ptn"][0, :, 1],
        "inundation": state["column.inundation"],
    }


def same_record(state, source, i):
    common = field_views(state)
    return findings.bits(common, {k: source[k][i] for k in common})


def endpoint(fields, year):
    prefix = f"y{year}."
    z = {k.removeprefix(prefix): v for k, v in fields.items() if k.startswith(prefix)}
    require(z and int(z["column.clock"]) == (year - 1960) * 17520, "prefix clock")
    return z


def integrity(prev, run):
    a, b = prev.meta, run.meta
    p = b["prefix"]
    name = a["arm"]
    n = p["days"]
    stop = 2 * 365 + 28 if run.arm == "resume" else 18250
    require(
        run.arm == "tail-" + name
        or (run.arm == "resume" and name == "natural")
        or (run.arm == "sun-cross" and name == "cross" and "sunlight" in b),
        "suffix arm",
    )
    require(
        p["label"] == prev.label
        and p["sha"] == digest((prev.archive.folder / prev.home / "run.json").read_bytes())
        and a["code"] == p["revision"]
        and b["ctrl_exact"]
        and a["ctrl_exact"]
        and a["finished"]
        and b["finished"]
        and not a["release"]
        and not b["release"],
        "prefix link",
    )
    require(
        len(b["input"]["weather"]) == 50
        and dict(b["input"], weather=b["input"]["weather"][: len(a["input"]["weather"])]) == a["input"],
        "inputs",
    )
    years = [1962] if stop < 18250 else [1991, 1995, 2009]
    exact = {"origin", "daily", "end", *(f"handoff-{y}" for y in years)}
    require(set(b["exact"]) == exact and not any(v["bits_different"] for v in b["exact"].values()), "restart")
    require(
        set(b["restores"]) == {f"dec-{y}" for y in years}
        and not any(v["bits_different"] for v in b["restores"].values()),
        "December serialization",
    )
    prior = prev.read("daily")
    tail = run.read("daily")
    require(
        len(prior["obs"]) == n
        and n == a["audit"]["days"]
        and stop == b["audit"]["days"]
        and b["location"] == [n * 48 + 1, stop * 48],
        "length or boundary",
    )
    daily = join([prior, tail])
    table = daily["days"]
    require(table.shape == (stop, 10) and daily["carbon.valid"].all(), "daily input")
    np.testing.assert_array_equal(daily["clock"], 48 * np.arange(1, stop + 1))
    np.testing.assert_array_equal(table[:, :6], daily["obs"])
    np.testing.assert_array_equal(
        table[:, [6, 8, 9]], np.stack([daily["carbon." + k] for k in ("live_carbon", "death", "turnover")], axis=1)
    )
    require(table[0, 7] == b["audit"]["amount"] == a["audit"]["amount"], "initial carbon")
    first = prev.read("years")
    later = run.read("dec")
    require(b["annual"] == list(range(1961 + n // 365, 1961 + stop // 365)), "annual coverage")
    dec = [endpoint(first, year) for year in range(1961, 1961 + n // 365)]
    dec.extend(annual.row(later, j) for j in range(len(b["annual"])))
    require(len(dec) == stop // 365, "missing December")
    for y in years:
        z = run.read("dec-" + str(y))
        require(not findings.bits(z, dec[y - 1961])["differences"], "restart source")
    if stop == 18250:
        require(not findings.bits(run.read("end"), dec[-1])["differences"], "terminal snapshot")
    for i, z in enumerate(dec):
        require(not same_record(z, daily, 365 * (i + 1) - 1)["differences"], "December not in live record")
    dawn = run.read("dawn")
    controls = b["january_controls"]
    count = 1 + (stop - 1) // 365
    require(
        len(dawn["column.clock"]) == count and sorted(controls) == [str(y) for y in range(1962, 1961 + count)],
        "first days",
    )
    bad = [y for y, v in controls.items() if v["bits_different"]]
    require(b["january_exact"] == (not bad), "inconsistent January control")
    edge = run.read("jan")
    for i in range(count):
        if str(1961 + i) in bad:
            continue
        z = annual.row(dawn, i)
        require(not same_record(z, daily, 365 * i)["differences"], "January not in live record")
        j = i - 1 - n // 365
        if j >= 0:
            checks = {
                "us": "column.fast.soil.soil.us",
                "frozen": "frozen",
                "liquid": "liquid",
                "next_humrel": "column.fast.humrel",
                "next_qsurf": "column.fast.qsurf",
                "store": "column.fast.soil.store",
                "carbon": "column.plant.carbon",
            }
            require(
                not findings.bits({k: z[t] for k, t in checks.items()}, {k: edge[k][j] for k in checks})["differences"],
                "January edge",
            )
    soil = {k: compare.peak(daily["ledger." + k]) for k in PHYSICAL}
    require(all(v == b["audit"]["closure"][k] for k, v in soil.items()), "closure audit")
    stats = run.read("stats")
    require(len(stats["hydro_steps"]) == stop - n, "suffix metrics")
    merged = {
        k: float(max(stats[k].max(), a["snow_maxima_after_first_day"][k]))
        for k in ("snow_balance", "total_balance", "snow_depth")
    }
    require(not merged["snow_depth"] and all(e["snow"] == 0 for e in b["input"]["weather"]), "unexpected snow in 249")
    balance = findings.budget(table)
    checks = dict(
        january=not bad,
        water=max(soil[k] for k in PHYSICAL[:-1]) < 1e-8 and max(merged.values()) < 1e-8,
        energy=soil["energy"] < 1e-7,
        carbon=balance["all_ok"],
    )
    return dict(daily=daily, dec=dec, dawn=dawn, table=table, stats=stats), dict(
        n=stop,
        prefix=p,
        checks=checks,
        closure=soil,
        combined_after_day1=merged,
        live=balance,
        january_changes=bad,
        restart_years=years,
        replays=b["exact"],
        decembers=len(dec),
        january=count,
        original_rejections=a["original_rejections"] + b["original_rejections"],
        cold_days=(np.flatnonzero(daily["ledger.heat_min"] <= 273.15) + 1).tolist(),
        min_temperature=float(daily["ledger.heat_min"].min()),
        negative_days=int((table[:, 0] < 0).sum()),
        low_days=int((daily["ledger.heat_min"] <= 274.15).sum()),
        zero_gpp=int((table[:, 0] == 0).sum()),
        suffix_ice_steps=int(stats["hydro_steps"].sum()),
        suffix_peak_hydro=float(stats["hydro"].max()),
        suffix_peak_gap=float(stats["liquid_gap"].max()),
        suffix_peak_thermal=float(stats["thermal"].max()),
        release=False,
        training=False,
    )


def evaluate(prefix, run, *, observe_december=None):
    data, report = integrity(prefix, run)
    if run.arm in ("tail-natural", "tail-plus", "resume"):
        full, comparison = annual.check(
            run, data["dec"], data["dawn"], data["table"], observe_december=observe_december
        )
        report["native"] = comparison
        data["reference"] = full[: len(data["table"])]
        report["checks"].update(
            annual=not comparison["beyond"],
            daily=comparison["daily_ok"],
            weather=comparison["weather_equal"],
            reference_budget=comparison["native_budget"]["all_ok"],
        )
    else:
        require(run.arm in ("tail-cross", "tail-repeat", "sun-cross"), "unclassified continuation")
    report["independent_long"] = run.arm in ("tail-natural", "tail-plus")
    report["observed_checks"] = all(report["checks"].values())
    return data, report


def stocks(table):
    ends = table[364::365, 2:4]
    require(ends.shape == (50, 2), "incomplete station")
    return ends, np.diff(ends, axis=0, prepend=np.zeros((1, 2)))


def yearly(name, data):
    table = data["table"]
    stocks_c, growth = stocks(table)
    if "reference" in data:
        stocks_f, diff_f = stocks(data["reference"])
    days = data["daily"]
    for i, year in enumerate(YEARS):
        s = slice(i * 365, (i + 1) * 365)
        state = data["dec"][i]
        row = dict(
            arm=name,
            year=int(year),
            last=int(state["column.clock"]),
            min_soil_K=float(days["ledger.heat_min"][s].min()),
            min_end_depth_m=float(state["active.altmax"].min()),
            pft14_max_depth_m=float(state["active.altmax"][0, 1]),
            max_ice_dec=float(state["frozen"].max()),
            mc_minus_mcl_dec=float((field_views(state)["moisture"] - state["liquid"]).max()),
            supply_dec=float(state["column.fast.humrel"]),
            supply_jan=float(data["dawn"]["column.fast.humrel"][i]),
            GPP=float(table[s, 0].sum()),
            NPP=float(table[s, 1].sum()),
            live_carbon=float(table[s, 6][-1]),
            establishment=float(table[s, 7].sum()),
            death=float(table[s, 8].sum()),
            turnover=float(table[s, 9].sum()),
            daylight_with_supply=int(days["ledger.water_available"][s].sum()),
            days_no_daylight_supply=int((days["ledger.water_available"][s] == 0).sum()),
            zero_GPP=int((table[s, 0] == 0).sum()),
            gpp_error="",
            npp_error="",
            paired="reference" in data,
        )
        for k, col in enumerate(BIO):
            row[col] = float(stocks_c[i, k])
            # The first endpoint includes entry biomass. It has no predecessor.
            row["growth_" + col] = float(growth[i, k]) if i else ""
            row["error_" + col] = row["growth_error_" + col] = ""
            if row["paired"]:
                row["error_" + col] = float(stocks_c[i, k] - stocks_f[i, k])
                if i:
                    row["growth_error_" + col] = float(growth[i, k] - diff_f[i, k])
        if row["paired"]:
            day_gap = table[s, :2] - data["reference"][s, :2]
            row.update(gpp_error=compare.peak(day_gap[:, 0]), npp_error=compare.peak(day_gap[:, 1]))
        yield row


def effect(base, perturbed, reference=False):
    """Responses relative to each engine's own original trajectory. Day 1 has no growth predecessor."""
    day = perturbed["table"] - base["table"]
    annual = day[364::365, 2:4]
    samples = {}
    for y in (1961, 1962, 1964, 1966, 1990, 1991, 1995, 1996, 2010):
        i = y - 1961
        sl = slice(i * 365, (i + 1) * 365)
        samples[y] = dict(
            agb_bgb=annual[i].tolist(),
            gpp_npp=day[sl, :2].sum(axis=0).tolist(),
            supply_delta=perturbed["dec"][i]["column.fast.humrel"].item() - base["dec"][i]["column.fast.humrel"].item(),
        )
    a = dict(
        effects=samples,
        growth_abs_max=np.max(abs(np.diff(annual, axis=0)), axis=0).tolist(),
        net_response=(annual[-1] - annual[0]).tolist(),
        peak=np.max(abs(annual), axis=0).tolist(),
        terminal=annual[-1].tolist(),
        annual_peak_year=(1961 + np.argmax(abs(annual), axis=0)).tolist(),
    )
    if reference:
        full = perturbed["reference"] - base["reference"]
        endpoint = full[364::365, 2:4]
        a.update(
            native_terminal=endpoint[-1].tolist(),
            terminal_error=(annual[-1] - endpoint[-1]).tolist(),
            peak_response_error=np.max(abs(annual - endpoint), axis=0).tolist(),
            annual_response_signs=(np.sign(annual) != np.sign(endpoint)).sum(0).tolist(),
            peak_daily_error=np.max(abs(day - full), axis=0).tolist(),
            growth_response_error=np.max(abs(np.diff(annual - endpoint, axis=0)), axis=0).tolist(),
        )
    return a
