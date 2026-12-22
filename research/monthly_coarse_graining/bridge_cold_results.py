"""Score the fixed three-site 1961 diagnostic and verify its independent controls.

All estimates use chronological trajectories without annual reinitialization of
learned memory. The old and new hybrid are each scored against their own
compact physical start. The full driver is an additional direct cross-check.
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_audit as a
from . import bridge_cold_native as native
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FIELDS = ("AGB", "BGB", "GPP", "NPP")
PAIRS = (
    ("hybrid", "physical"),
    ("old_hybrid", "old_physical"),
    ("hybrid", "old_hybrid"),
    ("physical", "old_physical"),
    ("physical", "native"),
    ("hybrid", "native"),
    ("old_physical", "native"),
)
WINDOWS = ((1961, 1962), (1963, 2010), (1963, 1986), (1987, 2010), (1986, 2010), (1961, 2010), (2010, 2010))
START = {"old_physical": 1963, "old_hybrid": 1963, "physical": 1961, "hybrid": 1961, "native": 1961}


def annual(data):
    """End-of-year AGB/BGB (t DM ha−1) and annual GPP/NPP (g C m−2)."""
    verify(
        len(data) > 0 and len(data) % 365 == 0 and data.shape == (len(data), 10) and np.isfinite(data).all(),
        "whole noleap years",
    )
    years = data.reshape(-1, 365, 10)
    return np.column_stack((years[:, -1, 2:4], years[:, :, :2].sum(axis=1)))


def window(y, x):
    """Chronologically paired years. Signed changes always use y minus x."""
    verify(
        y.shape == x.shape
        and y.ndim == 2
        and len(y) > 0
        and y.shape[1] == len(FIELDS)
        and np.isfinite(y).all()
        and np.isfinite(x).all(),
        "annual pair",
    )
    delta = y - x
    out = {}
    for j, key in enumerate(FIELDS):
        out.update(
            {
                key + "_mae": float(abs(delta[:, j]).mean()),
                key + "_bias": float(delta[:, j].mean()),
                key + "_last": float(delta[-1, j]),
                key + "_refmean": float(x[:, j].mean()),
            }
        )
    return out


def interval(data, key, first, last):
    lower = first - START[key]
    upper = last + 1 - START[key]
    verify(0 <= lower < upper <= len(data[key]), "study interval")
    return data[key][lower:upper]


def trajectory(site, series, through, tables):
    yr = {k: annual(v) for k, v in series.items()}
    verify(
        yr.keys() == START.keys()
        and all(len(v) == (through if k == "native" else 2010) + 1 - START[k] for k, v in yr.items()),
        "common time bases",
    )
    for year in range(1961, 2011):
        t = dict(site=site, year=year)
        for key in START:
            i = year - START[key]
            for j, name in enumerate(FIELDS):
                t[key + "_" + name] = yr[key][i, j] if 0 <= i < len(yr[key]) else None
        tables["annual"].append(t)
    for first, last in WINDOWS:
        for candidate, ref in PAIRS:
            if first < max(START[candidate], START[ref]) or (ref == "native" and last > through):
                continue
            y = interval(yr, candidate, first, last)
            x = interval(yr, ref, first, last)
            result = window(y, x)

            def gpp(k):
                offset = (first - START[k]) * 365
                return series[k][offset : offset + len(x) * 365, 0]

            yz, xz = (gpp(k) == 0 for k in (candidate, ref))
            tables["windows"].append(
                dict(
                    site=site,
                    first=first,
                    last=last,
                    candidate=candidate,
                    reference=ref,
                    **result,
                    zero_gpp=int(yz.sum()),
                    reference_zero=int(xz.sum()),
                    mask_diff=int((yz != xz).sum()),
                )
            )
    summary = dict(site=site, through_native=through)
    for j, name in enumerate(FIELDS):
        for year in (1962, 2010):
            for key in ("physical", "hybrid", "old_physical", "old_hybrid"):
                if year >= START[key]:
                    summary[f"{name}_{key}_{year}"] = yr[key][year - START[key], j]
        y = yr["hybrid"][2:, j]
        prev = yr["old_hybrid"][:, j]
        new_error = y - yr["physical"][2:, j]
        old_error = prev - yr["old_physical"][:, j]
        cols = {
            "error_1962": yr["hybrid"][1, j] - yr["physical"][1, j],
            "error_2010": new_error[-1],
            "change_2010": y[-1] - prev[-1],
            "old_mae": abs(old_error).mean(),
            "new_mae": abs(new_error).mean(),
            "mean_change": (y - prev).mean(),
            "max_abs_change": abs(y - prev).max(),
            "year_max_change": 1963 + int(abs(y - prev).argmax()),
        }
        summary.update({f"{name}_{k}": v for k, v in cols.items()})
    tables["summary"].append(summary)


def date365(year, day):
    if day is None:
        return None
    verify(day > 0, "day index")
    inc, d = divmod(day - 1, 365)
    for m, n in enumerate((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31), 1):
        if d < n:
            return f"{year + inc:04d}-{m:02d}-{d + 1:02d}"
        d -= n
    raise ValueError("noleap date")


def check_row(site, tag, start, x):
    return dict(
        site=site,
        check=tag,
        first_year=start,
        days=x["days"],
        passed=x["passed"],
        over_days=x["over_days"],
        zero_mismatch=x["zero_mismatch"],
        max_abs=x["max_abs"],
        date_max=date365(start, x["extreme_day"]),
        date_first_failure=date365(start, x["first_failed_day"]),
        **x["by_field"],
    )


def matched_atmosphere(root, path, weather):
    """Hash actual first-day samples in the two numeric input files, including static controls."""
    site = weather["inputs"]["site"]
    old = root / a.inputs.OLD / site
    later = json.loads(a.checked(old / "run.json", a.inputs.WEATHER[site]))
    for r, p in ((weather, path / "weather.npz"), (later, old / "atmosphere.npz")):
        fields = a.package.read_npz(p, r["forcing"])
        for i, year in enumerate(r["years"]):
            hashes = {}
            for k in year["first_forcing"]:
                x = fields[k]
                values = np.repeat(x[None], 48, axis=0) if k in ("salinity", "tide_height") else x[i * 365]
                hashes[k] = sha(np.ascontiguousarray(values).tobytes())
            verify(len(hashes) == 14 and hashes == year["first_forcing"], ("first weather", site, year["year"]))
    return dict(years=50, first_fields=14, weather=later["forcing"])


def snapshot(packets, files, old, replay):
    """Keep both the raw AE discrepancy and the area-matched audit (hydrol.f90 9063–9067)."""
    out = {"C108": a.fields_match(old, packets["1962"])}
    for key, x in packets.items():
        y = files[key] if key == "step1" else a.carried(files[key])
        if key in ("1961", "1962"):
            out[key + "_raw"] = a.fields_match(x, y)
            area = replay["area"]["years"][key]
            ae = "column.fast.soil.ae"
            verify(
                area["native_grid"] == x[ae]
                and area["tile"] == y[ae]
                and area["projected"] == area["tile"] * area["bare_fraction"],
                "area projection receipt",
            )
            y = {**y, ae: np.asarray(area["projected"])}
        out[key] = a.fields_match(x, y)
        verify(not out[key]["beyond"], ("state beyond tolerance", key))
    return out


def record_cost(site, name, tables, *rows):
    def sum_if(k):
        return sum(v[k] for v in rows) if all(k in v for v in rows) else None

    tables["cost"].append(
        dict(
            site=site,
            case=name,
            segments=len(rows),
            cpu_ids=",".join(map(str, sorted({v["cpu"] for v in rows}))),
            peak_mib=max(v["peak_mib"] for v in rows),
            **{
                k: sum_if(k)
                for k in ("cpu_s", "wall_s", "load_wall_s", "build_wall_s", "simulate_cpu_s", "simulate_wall_s")
            },
        )
    )


def entry_rows(site, tables, record, pack, previous, short, hybrid):
    """EOY snapshots, local day one and annual handoffs. No model inputs are written."""
    for year, key in ((1961, "day1"), (1961, "1961"), (1962, "1962")):
        i = {"day1": 0, "1961": 364, "1962": 729}[key]
        origin = pack[key]
        c = origin["column.plant.carbon"]
        cold = a.stocks(origin)
        np.testing.assert_allclose(cold, short[i, 2:4], rtol=0, atol=1e-10)
        old = a.stocks(previous) if key == "1962" else (None, None)
        row = dict(
            site=site,
            when=key,
            year=year,
            clock=48 * (i + 1),
            co2=record[str(year)]["co2"],
            physical_AGB=cold[0],
            physical_BGB=cold[1],
            hybrid_AGB=hybrid[i, 2],
            hybrid_BGB=hybrid[i, 3],
            source_gC=short[i, 7],
            live_gC=short[i, 6],
            hybrid_live_gC=hybrid[i, 6],
            lai=origin["column.plant.lai"].item(),
            age=c[12],
            soil_water_mean=origin["column.fast.soil.soil.mc"].mean(),
            C108_AGB=old[0],
            C108_BGB=old[1],
            C108_carbon_diff_max=float(abs(previous["column.plant.carbon"] - c).max()) if key == "1962" else None,
        )
        tables["initial"].append(row)


def balance(site, model, new, old, origin):
    """Partition the same model's terminal shift into 1962 carry and subsequent net flows.

    Carbon is in g C m−2 throughout, independent of the dry-mass reporting
    convention. Fruit and reserves are part of live carbon but not AGB/BGB.
    """
    verify(new.shape == (18250, 10) and old.shape == (17520, 10), "1963 overlap")
    np.testing.assert_array_equal(new[730:, 7], 0.0)
    np.testing.assert_array_equal(old[:, 7], 0.0)
    before = float(origin["column.plant.carbon"][:12].sum())
    first = new[729, 6] - before
    delta = new[730:] - old
    gpp, npp = delta[:, :2].sum(axis=0)
    death, turnover = delta[:, 8:10].sum(axis=0)
    final = delta[-1, 6]
    residual = final - first - npp + death + turnover
    verify(abs(residual) < 1e-8, "paired carbon difference")
    first_dm = new[729, 2:4] - a.stocks(origin)
    end_dm = delta[-1, 2:4]
    return dict(
        site=site,
        model=model,
        initial_live=first,
        delta_gpp=gpp,
        delta_npp=npp,
        delta_death=death,
        delta_turnover=turnover,
        net_after_1962=npp - death - turnover,
        final_live=final,
        residual=residual,
        initial_AGB=first_dm[0],
        initial_BGB=first_dm[1],
        final_AGB=end_dm[0],
        final_BGB=end_dm[1],
        initial_excluded=first - first_dm.sum() / 0.02,
        final_excluded=final - end_dm.sum() / 0.02,
    )


def analyze(root, site, through, rep, tables):
    folder, weather, start, _, proof = a.entry(root, site)
    case = folder / ("input02" if site == native.SITES[0] else "input01")
    met = matched_atmosphere(root, case, weather)
    short, pack, n = a.control(folder / "native01", weather)
    state_1962, _, base, old, prior = a.previous(root, site, start, weather)
    physical, files, phys = a.paired(folder, site, "physical", proof, start)
    learned, _, hyb = a.paired(folder, site, "hybrid", proof, start)
    verify(
        rep["origin"] == n["report"]
        and rep["historical"] == prior["report"]
        and rep["inputs"] == proof[50]
        and rep["compact"] == phys["full"]["report"]
        and rep["strict"]["fields"]["different"] == 0
        and rep["area"]["daily"]["different"] == rep["area"]["end"]["different"] == 0,
        "zero-change controls",
    )
    states = snapshot(pack, files, state_1962, rep)
    verify(not states["C108"]["beyond"], "historical state discrepancy")
    full, tail = a.read_tail(root, folder, n, weather, short, through)
    p = a.run.ledger(physical, weather["seed_gC"])
    h = a.run.ledger(learned, weather["seed_gC"])
    old_p = a.suffix_ledger(base)
    old_h = a.suffix_ledger(old)
    for kind, new, prior_data in (("physical", p, old_p), ("hybrid", h, old_h)):
        tables["balance"].append(balance(site, kind, new, prior_data, state_1962))
    for x in (h, p):
        np.testing.assert_allclose(x[0], short[0], rtol=0, atol=1e-8)
    entry_rows(site, tables, n, pack, state_1962, short, h)
    trajectory(site, dict(native=full, physical=p, hybrid=h, old_physical=old_p, old_hybrid=old_h), through, tables)
    for length in (1, 7, 365, 730):
        q = a.ten(short[:length], p[:length])
        verify(q["passed"], "native prefix")
        tables["checks"].append(check_row(site, "physical_vs_native", 1961, q))
    for name, first, ref, cmp in (
        ("physical_vs_native", 1961, full, p[: len(full)]),
        ("old_physical_vs_native", 1963, full[730:], old_p[: len(full) - 730]),
        ("physical_vs_old_physical", 1963, old_p, p[730:]),
    ):
        if len(ref):
            tables["checks"].append(check_row(site, name, first, a.ten(ref, cmp)))
    tables["checks"].append(check_row(site, "old_hybrid_control", 1963, rep["strict"]["daily"]))
    record_cost(site, "input", tables, weather)
    record_cost(site, "native_to_" + str(through), tables, n["timing"], *(v["timing"] for v in tail["chain"].values()))
    for kind, part in (("physical", phys), ("hybrid", hyb)):
        for label in ("early", "full"):
            record_cost(site, kind + "_" + label, tables, part[label]["timing"])
    return dict(
        input=proof[50],
        source=weather["inputs"],
        atmosphere=met,
        old=prior,
        native=n,
        continuation=tail,
        physical=phys,
        hybrid=hyb,
        state=states,
        inputs_timing=a.timing(weather),
    )


def export(folder, name, rows):
    path = folder / (name + ".tsv")
    columns = tuple(rows[0])
    verify(all(tuple(v) == columns for v in rows), "table schema")
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with path.open(encoding="utf8", newline="") as stream:
        actual = list(csv.DictReader(stream, delimiter="\t"))
    verify(actual == [{k: "" if x is None else str(x) for k, x in v.items()} for v in rows], "table serialization")
    return dict(rows=len(rows), sha256=sha(path.read_bytes()))


def run(args):
    t, c = perf_counter(), process_time()
    args.output.mkdir(exist_ok=False, parents=True)
    verify(1962 <= args.through <= 2010, "native bound")
    proc, env = runtime(args)
    replay, seal = a.sealed(args.root / a.COLD / "replay02")
    sources = scripts(("bridge_cold_audit", "bridge_cold_replay", *a.run.sources()))
    verify(
        replay["runtime"] == env
        and replay["source"] == sources
        and replay["model"] == a.run.MODEL
        and set(replay["sites"]) == set(native.SITES),
        "replay identity",
    )
    result = identity(args)
    result.update(
        runtime=env,
        source=scripts((*sources, "bridge_cold_continuation", "bridge_cold_results")),
        sites={},
        model=a.run.MODEL,
        through=args.through,
        replay=seal,
        controls=replay["sites"],
    )
    tables = {k: [] for k in ("annual", "windows", "summary", "checks", "initial", "cost", "balance")}
    for site in native.SITES:
        result["sites"][site] = analyze(args.root, site, args.through, replay["sites"][site], tables)
        print(
            site, "native through", args.through, "end AGB shift", tables["summary"][-1]["AGB_change_2010"], flush=True
        )
    record_cost("all", "replay", tables, replay)
    result["tables"] = {k: export(args.output, k, v) for k, v in tables.items()}
    result.update(wall_s=perf_counter() - t, cpu_s=process_time() - c, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
    print("verified", args.through, result["tables"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--through", type=int, default=2010, help="last complete year of the full-driver control to verify")
    run(p.parse_args())
