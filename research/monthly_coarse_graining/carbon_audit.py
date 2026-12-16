"""Diagnose monthly aggregation errors using existing v6 records only.

No integration or parameter changes. Allocation is inferred by stock inversion
and tested against independent annual Fortran and daily CPU diagnostics.
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import netCDF4
import numpy as np

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

from .audit_v6 import EDGES, MANIFEST, MONTHS, SITES, V6, digest, extract, maxabs, read_year, require, write_csv

SAP = [1, 2, 8, 9]
HEART = [3, 4, 10, 11]
ALLOCATION = {"LEAF": 0, "SAP_AB": 1, "SAP_BE": 2, "ROOT": 5, "FRUIT": 6, "RES": 7}
TAX, GROWTH, TAU, FLOOR = 0.8, 0.28, 730.0, 1e-8
EPS = 1e-10  # diagnostic classification only, not a change to physical thresholds


def demand_parts(z, contract):
    def read(group, array, key):
        (leaf,) = [item for item in contract[group] if item.get("key", item.get("name")) == key]
        require(leaf["shape"] == [1, 2, 12], key)
        return z[array][:, leaf["start"] : leaf["stop"]].reshape(-1, 2, 12)[:, 1, :]

    parts = read("fast_day_target_leaves", "fast_day_target", "daily_interface.resp_maint_part")
    np.testing.assert_array_equal(parts, read("diagnostic_leaves", "diagnostics", "daily_fold.resp_maint_part"))
    require(np.isfinite(parts).all() and (parts >= 0).all() and not parts[:, HEART].any(), "maintenance layout")
    return parts


def withdrawals(gpp, parts):
    """Before any floor correction. GPP = 0 debits reserves only."""
    demand = parts.sum(1)
    require((gpp >= 0).all(), "negative GPP outside sample")
    short = np.maximum(demand - TAX * gpp, 0)
    fraction = np.divide(short, demand, out=np.zeros_like(short), where=demand > 0)
    amount = parts * fraction[:, None]
    zero = gpp == 0
    amount[zero] = 0
    amount[zero, 7] = demand[zero]
    return amount


def invert(d, parts, mort):
    """Undo recorded turnover, internal conversion, gap mortality and floor corrections."""
    g = d["GPP"]
    # The first state carries yesterday's fluxes, including cold-start establishment.
    require(d["pft_present"].all() and (d["veget_max"] == 1).all() and not d["co2_to_bm"][1:].any(), "PFT context")
    demand = parts.sum(1)
    pump = withdrawals(g, parts)
    dead = d["bm_to_litter"][1:]
    turn = d["turnover_daily"][1:]
    bm = d["biomass"]
    require(not turn[:, SAP + HEART].any(), "unexpected wood turnover")
    after_gap = bm[1:] + turn
    converted = after_gap[:, SAP] / (TAU - 1.0)
    after_gap[:, SAP] += converted
    after_gap[:, HEART] -= converted
    pre_gap = after_gap + dead
    gap_error = maxabs(dead - mort * pre_gap)
    require(gap_error < EPS, "other mortality or fire")
    credit = demand - d["MAINT_RESP"]
    require(credit.min() >= -EPS, "unexplained maintenance adjustment")
    # Identify a corrected part only if exactly one pre-gap stock is at min_stomate.
    corrected = credit > EPS
    hit = np.isclose(pre_gap, FLOOR, rtol=0, atol=1e-15)
    require((hit[corrected].sum(1) == 1).all(), "ambiguous floor credit")
    repair = hit * np.where(corrected, credit, 0.0)[:, None]
    require(np.array_equal(repair[:, 7] > 0, g == 0), "reserve credit requires review")
    require(not repair[:, [0, 1, 2, 3, 4, 6, 8, 9, 10, 11]].any(), "new floor regime")
    # Conditional on no unobserved redistribution before NPP. Test rather than
    # treat this residual as an independently observed allocation label.
    allocation = pre_gap - bm[:-1] + pump - repair
    require(maxabs(allocation[:, HEART]) < EPS, "heartwood source")
    if (g == 0).any():
        require(maxabs(allocation[g == 0]) < EPS, "zero-GPP redistribution")
    positive = np.maximum(allocation, 0).sum(1)
    negative = np.maximum(-allocation, 0).sum(1)
    predicted_growth = GROWTH / (1 - GROWTH) * positive
    available = g - demand + pump.sum(1)
    errors = dict(
        gap=gap_error,
        growth=maxabs(predicted_growth - d["GROWTH_RESP"]),
        available=maxabs(allocation.sum(1) + d["GROWTH_RESP"] - available),
        npp=maxabs(d["NPP"] - g + d["MAINT_RESP"] + d["GROWTH_RESP"]),
        signed=maxabs(d["GROWTH_RESP"] - GROWTH * (available + negative)),
    )
    require(max(errors.values()) < EPS, errors)
    return dict(raw=demand, draw=pump, repair=repair, alloc=allocation, negative=negative), errors


def wood_timing(bm, change, mort):
    """Exact end-of-month weights under constant mortality and sap conversion.

    Compare with *the same* monthly net inputs spread uniformly across days.
    The two trajectories are not physical model calls.
    """
    n = len(change)
    total = bm[:, SAP] + bm[:, HEART]
    combined = change[:, SAP] + change[:, HEART]
    biases = []
    for stock, flux, q in [(total, combined, 1 - mort), (bm[:, SAP], change[:, SAP], (1 - mort) * (1 - 1 / TAU))]:
        weights = q ** np.arange(n, 0, -1)
        end = stock[0] * q**n + weights @ flux
        np.testing.assert_allclose(end, stock[-1], rtol=0, atol=EPS)
        biases.append(weights.sum() * flux.mean(0) - weights @ flux)
    return float(biases[0].sum()), maxabs(biases[1])


def isolate(g, raw, reference_npp):
    """Keep exact totals. Only change which daily fluctuations are visible to the threshold."""
    daily_g = g - g.mean()
    daily_r = raw - raw.mean()
    avg = raw.mean() - TAX * g.mean()
    out = {}
    for key, contrast in (
        ("totals", np.zeros_like(g)),
        ("daily_gpp", -TAX * daily_g),
        ("daily_demand", daily_r),
        ("both", daily_r - TAX * daily_g),
    ):
        draw = np.maximum(avg + contrast, 0).sum()
        growth = GROWTH * (g.sum() - raw.sum() + draw)
        out[key] = g.sum() - raw.sum() - growth - reference_npp
    require(abs(out["both"]) < EPS, "daily control")
    return out


def summarize(d, inv, sl, mort):
    g = d["GPP"][sl]
    raw = inv["raw"][sl]
    pump = inv["draw"][sl]
    repair = inv["repair"][sl]
    alloc = inv["alloc"][sl]
    balance = raw - TAX * g
    missed = np.maximum(balance, 0).sum() - max(balance.sum(), 0.0)
    np.testing.assert_allclose(
        missed, min(np.maximum(balance, 0).sum(), np.maximum(-balance, 0).sum()), rtol=0, atol=EPS
    )
    npp = d["NPP"][sl].sum()
    clean = (g > 0).all() and maxabs(repair) < EPS and maxabs(inv["negative"][sl]) < EPS
    # Evaluate the collapsed budget only for the ordinary allocation regime.
    collapsed = None
    if clean:
        collapsed = g.sum() - raw.sum() - GROWTH * (g.sum() - min(raw.sum(), TAX * g.sum()))
        require(abs(collapsed - npp - GROWTH * missed) < EPS, "collapsed budget")
    wood, sap = wood_timing(d["biomass"][sl.start : sl.stop + 1], alloc - pump + repair, mort)
    return dict(
        days=len(g),
        gpp=g.sum(),
        raw_maint=raw.sum(),
        reported_maint=d["MAINT_RESP"][sl].sum(),
        growth=d["GROWTH_RESP"][sl].sum(),
        npp=npp,
        below_maint_days=(g < d["MAINT_RESP"][sl]).sum(),
        positive_gpp_pump_days=((g > 0) & (balance > 0)).sum(),
        zero_gpp_days=(g == 0).sum(),
        pump_positive_gpp=pump[g > 0].sum(),
        pump_reserve_zero_gpp=pump[g == 0].sum(),
        pump_leaf=pump[:, 0].sum(),
        pump_root=pump[:, 5].sum(),
        pump_sapwood=pump[:, SAP].sum(),
        reserve_credit=repair[:, 7].sum(),
        root_credit=repair[:, 5].sum(),
        root_floor_days=(repair[:, 5] > 0).sum(),
        root_alloc=alloc[:, 5].sum(),
        negative_root_days=(alloc[:, 5] < -EPS).sum(),
        gross_threshold_gap=missed,
        clean=int(clean),
        collapsed_npp=collapsed,
        collapsed_bias=collapsed - npp if clean else None,
        uniform_wood_bias=wood,
        max_abs_sap_bias=sap,
    )


def allocation_checks(ref, year, alloc, root):
    if year == 1961:
        return []
    cpu = None
    if ref.landpoint_id == SITES[2] and year == 1963:
        path = (
            root
            / "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ordinary/runs/base/daily.json"
        )
        cpu = json.loads(path.read_bytes())
    checks = []
    with netCDF4.Dataset(ref.output_dir / f"stomate_history_{year}.nc") as nc:
        for name, index in ALLOCATION.items():
            field = "BM_ALLOC_" + name
            target = float(nc[field][0, 13, 0, 0])
            estimate = alloc[:, index].mean()
            cpu_error = maxabs(alloc[:, index] - cpu[field]) if cpu is not None and field in cpu else None
            checks.append(
                dict(
                    site=ref.landpoint_id,
                    year=year,
                    field=field,
                    inferred_mean=estimate,
                    fortran_mean=target,
                    abs_error=abs(estimate - target),
                    cpu_daily_max=cpu_error,
                    fortran_root_stock=float(nc["ROOT_M"][0, 13, 0, 0]) if name == "ROOT" else None,
                )
            )
    return checks


def settings(ref):
    deck = {
        k.strip(): v.strip()
        for line in ref.used_run_def.read_text().splitlines()
        if "=" in line and not line.lstrip().startswith("#")
        for k, v in [line.split("=", 1)]
    }
    require(
        deck["STOMATE_OK_DGVM"] == "FALSE" and deck["LPJ_GAP_CONST_MORT"] == deck["FIRE_DISABLE"] == "TRUE",
        "LPJ controls",
    )
    for key, expected in [("TAX_MAX", TAX), ("FRAC_GROWTHRESP__00014", GROWTH), ("TAU_SAP__00014", TAU)]:
        require(float(deck[key]) == expected, key)
    return 1 / (365 * float(deck["RESIDENCE_TIME__00014"]))


def run(root, archive, output):
    manifest = (root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    require(digest(manifest) == MANIFEST, "manifest version")
    m = json.loads(manifest)
    require(m["teacher_git_head"] == V6 and m["markov_contract"]["active_pft_indices"] == [0, 13], "v6 scope")
    require(
        json.loads((archive / "teacher-storage.json").read_bytes())["dataset_manifest_sha256"] == MANIFEST, "archive"
    )
    months, years, checks, example, sensitivity = [], [], [], [], []
    for site in SITES:
        ref = resolve_paper_landpoint_reference(root, site)
        require(ref.layout == "raw_server_copy", "reference")
        mort = settings(ref)
        path = archive / "points" / (site + ".sqlite")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            for year, selected in MONTHS.items():
                (row,) = [r for r in m["shards"] if r["landpoint_id"] == site and r["year"] == year]
                z = read_year(db, row, m["markov_contract_sha256"])
                d = extract(z, m["markov_contract"])
                parts = demand_parts(z, m["markov_contract"])
                inv, errors = invert(d, parts, mort)
                years.append(dict(site=site, year=year, shard=row["shard_sha256"], mort=mort, **errors))
                checks.extend(allocation_checks(ref, year, inv["alloc"], root))
                offset = z["day_index"][0] - 1
                for month in range(1 + offset, 13):
                    sl = slice(*(EDGES[month - 1 : month + 1] - offset))
                    months.append(
                        dict(
                            site=site,
                            year=year,
                            month=month,
                            primary=int(month in selected),
                            **summarize(d, inv, sl, mort),
                        )
                    )
                    if months[-1]["clean"]:
                        bias = isolate(d["GPP"][sl], inv["raw"][sl], months[-1]["npp"])
                        require(abs(bias["totals"] - months[-1]["collapsed_bias"]) < EPS, "monthly control")
                        sensitivity.append(
                            dict(site=site, year=year, month=month, primary=int(month in selected), **bias)
                        )
                    if (site, year, month) == (SITES[1], 1990, 12):
                        for day, i in enumerate(range(sl.start, sl.stop), 1):
                            example.append(
                                dict(
                                    day=day,
                                    gpp=d["GPP"][i],
                                    limit=TAX * d["GPP"][i],
                                    raw=inv["raw"][i],
                                    draw=inv["draw"][i].sum(),
                                    npp=d["NPP"][i],
                                )
                            )
    require(len(months) == 177 and sum(r["days"] for r in months) == 5382, "month sample")
    require(sum(r["days"] for r in months if r["primary"]) == 723, "primary sample")
    require(len(checks) == 72 and all(r["abs_error"] < 1e-6 for r in checks), "annual allocation mismatch")
    cpu_errors = [r["cpu_daily_max"] for r in checks if r["cpu_daily_max"] is not None]
    require(len(cpu_errors) == 2 and max(cpu_errors) < EPS, "daily CPU allocation mismatch")
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [
        ("months", months),
        ("years", years),
        ("allocation_checks", checks),
        ("109_dec1990", example),
        ("timing", sensitivity),
    ]:
        write_csv(output / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "archive", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    run(args.root, args.archive, args.output)
