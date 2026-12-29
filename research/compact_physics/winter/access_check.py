"""Recorded supply at year boundaries. No time advance, relabeling or new inputs."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import Records, require
from . import clocks, compare, layer_check, leaf_check, review
from .records import WINTER, digest

LEAVES = "a909e43818af31c75a6a55cb06fbcf2279b99abf240c931e7813bdb1ba10c3e8"
R = leaf_check.WATER + "roots"
H = "column.fast.humrel"
U = leaf_check.WATER + "us"


def gained(last, first):
    """Nodes not positive in December. US is a supply factor, never a withdrawal."""
    a, b, u = last[R], first[R], first[U]
    require(a.shape == b.shape == u.shape == (11,), "root grid")
    h = float(first[H])
    require(np.all((a >= 0) & (b >= 0) & (u >= 0)) and np.all(u[b == 0] == 0), "negative or inactive")
    require(abs(u.sum() - h) < 1e-8 and h >= 0, "US / HUMREL")
    new = (a == 0) & (b > 0)
    extra = float(u[new].sum())
    return dict(
        december=layer_check.nodes(a > 0),
        january=layer_check.nodes(b > 0),
        added=layer_check.nodes(new),
        old_H=float(last[H]),
        new_H=h,
        added_US=extra,
        share=extra / h if h > 1e-8 else None,
    )


def years(tag, native, column):
    for year in range(1962, 2011):
        outcomes = []
        for states in (native, column):
            older, current = states[year - 1, "last"], states[year, "first"]
            k = 17520 * (year - 1961)
            require(int(older["column.clock"]) == k and int(current["column.clock"]) == k + 48, "wrong endpoints")
            outcomes.append(gained(older, current))
        a, b = outcomes
        for key in ("december", "january", "added"):
            require(a[key] == b[key], "different root sets")
        for key in ("old_H", "new_H", "added_US"):
            require(abs(a[key] - b[key]) < 1e-8 and (a[key] > 1e-8) == (b[key] > 1e-8), "different supply")
        if a["new_H"] > 1e-8:
            require((a["share"] > 0.5) == (b["share"] > 0.5), "different majority")
        yield dict(
            case=tag,
            year=year,
            **{k: a[k] for k in ("december", "january", "added")},
            **{
                p + k: s[k] for s, p in ((a, "full_"), (b, "compact_")) for k in ("old_H", "new_H", "added_US", "share")
            },
        )


def reread(x, dz, texture, i):
    """Read only the current liquid, with old vs rebuilt root mask. Same solved water."""
    k = x["clock"]
    require(0 < i < len(k) and k[i - 1] % 17520 == 0 and k[i] == k[i - 1] + 1, "not annual first call")

    def read(roots):
        return layer_check.factors(x["liquid"][i : i + 1], dz, roots[None], texture)

    baseline, available = read(x["roots_in"][i])
    identical, _ = read(x["roots_in"][i].copy())
    prior, _ = read(x["roots"][i - 1])
    for key, value in baseline.items():
        require(identical[key].tobytes() == value.tobytes(), "non-identical re-read")
        require(
            compare.peak(value[0] - x[key][i]) < 1e-8 and np.array_equal(value[0] > 0, x[key][i] > 0), "unobserved gate"
        )
    return dict(
        k=int(x["clock"][i]),
        eligible=layer_check.nodes(available[0] > 0),
        eligible_before=layer_check.nodes(
            layer_check.factors(x["liquid"][i - 1 : i], dz, x["roots_in"][i - 1 : i], texture)[1][0] > 0
        ),
        prior=layer_check.nodes(x["roots"][i - 1] > 0),
        inlet=layer_check.nodes(x["roots_in"][i] > 0),
        outlet=layer_check.nodes(x["roots"][i] > 0),
        incoming=x["humrel"][i],
        exit=x["exit_humrel"][i],
        fixed_previous_mask=prior["exit_humrel"][0],
        growth=x["growth"][i],
        fixed_previous_growth=prior["growth"][0],
    )


def dry_edge(run):
    """First five complete 1962 days, plus the observed 29-day exits and first actual ice."""
    x, days = layer_check.read(run), run.read("daily")["days"]
    k = x["clock"]
    np.testing.assert_array_equal(k, np.arange(17377, 18913))
    i = int(np.searchsorted(k, 17521))
    sl = slice(i, i + 240)
    daily = days[365:370]
    info = run.meta["input"]
    require(info["flags"]["dyn_nroot_larix"] and not info["flags"]["NEW_WATSTRESS"], "wrong root process")
    require(clocks.handoff(x)["all_ok"], "annual handoff")
    local = reread(x, run.grid.dnh * 1000, info["njsc"], i)
    mc = x["mc"] if "mc" in x else x["moisture"]
    # No assumption on interception-store sign. Integrate nodal storage with DH, not DZ.
    soil_delta = (mc[sl.stop - 1] - x["previous_mc"][i]) @ (run.grid.dlh * 1000)
    sink = x["rootsink"][sl].sum(0)
    losses = {k1: x[k1][sl].sum() for k1 in ("ae", "runoff", "drainage")}
    balance = soil_delta + sum(losses.values()) + sink.sum() - x["ground"][sl].sum()
    gpp = x["gpp"][sl].reshape(5, 48).sum(1)
    live = daily[-1, 6] - days[364, 6]
    carbon = live - daily[:, 1].sum() - daily[:, 7].sum() + daily[:, 8:10].sum()
    require(
        max(abs(balance), abs(carbon), compare.peak(daily[:, 0] - gpp), abs(x["transpir"][sl].sum() - sink.sum()))
        < 1e-8,
        "five-day ledger",
    )
    require(
        not x["ground"][sl].any() and not x["snowdz"][sl].any() and np.array_equal(mc[sl], x["liquid"][sl]),
        "wet or icy start",
    )

    def spans(condition):
        return clocks.spans(k[i:], condition[i:])

    return dict(
        local=local,
        within_step_root_reentries=int(np.sum((x["roots_in"] == 0) & (x["roots"] > 0))),
        H_positive_exit=spans(x["exit_humrel"] > 1e-8),
        H_positive_inlet=spans(x["humrel"] > 1e-8),
        GPP_positive=spans(x["gpp"] > 0),
        uptake_positive=spans(x["rootsink"].sum(1) > 0),
        ice=spans((mc > x["liquid"]).any(1)),
        canopy_min_mm=x["store_out"].min(),
        negative_canopy_steps=int((x["store_out"] < 0).sum()),
        five_days=dict(
            storage_change_mm=soil_delta,
            losses_mm=losses,
            uptake_mm=sink.sum(),
            by_node_mm=sink.tolist(),
            water_error_mm=balance,
            gpp_daily_error_gC_m2=compare.peak(gpp - daily[:, 0]),
            GPP_gC_m2=gpp.sum(),
            NPP_gC_m2=daily[:, 1].sum(),
            live_change_gC_m2=live,
            carbon_error_gC_m2=carbon,
            AGB_BGB_change_Mg_ha=(daily[-1, 2:4] - days[364, 2:4]).tolist(),
        ),
    )


def check(store):
    table, summary = [], {}

    def examine(tag, native, column):
        rows = list(years(tag, native, column))
        table.extend(rows)
        summary[tag] = dict(
            pairs=len(rows),
            gained_nodes=sum(bool(r["added"]) for r in rows),
            with_supply=sum(r["compact_added_US"] > 1e-8 for r in rows),
            majority=sum(2 * r["compact_added_US"] > r["compact_new_H"] for r in rows if r["compact_new_H"] > 1e-8),
            recovered=[r["year"] for r in rows if r["compact_old_H"] <= 1e-8 < r["compact_new_H"]],
            peak_US_gap=max(abs(r["compact_added_US"] - r["full_added_US"]) for r in rows),
        )

    leaf, _, _ = leaf_check.examine(store, observe=examine)
    require(digest(review.encode(leaf)) == LEAVES, "leaf provenance")
    raw = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(raw) == layer_check.INDEX, "receipts")
    m = json.loads(raw)
    pair = m["arms"]["neighbor"]
    runs = review.load(store, dict(m, runs={pair[s]: m["runs"][pair[s]] for s in ("case", "full")}))
    a, b = (runs[pair[s]] for s in ("case", "full"))
    aligned = compare.strict(a, b)
    require(a.site == "249.0-115.0" and aligned["water_ok"] and aligned["paired_values_ok"], "independent match")
    x = layer_check.read(a)
    require(not x["rain"].any() and not x["precip_snow"].any(), "rain or snow")
    case, full = dry_edge(a), dry_edge(b)
    require(
        all(
            case[key] == full[key]
            for key in ("H_positive_exit", "H_positive_inlet", "GPP_positive", "uptake_positive", "ice")
        ),
        "events disagree",
    )
    require(
        not case["within_step_root_reentries"] and not full["within_step_root_reentries"],
        "root mask expanded within a step",
    )
    cold = {}
    for label in ("cross", "repeat"):
        p = m["arms"][label]
        runs = review.load(store, dict(m, runs={p[s]: m["runs"][p[s]] for s in ("case", "full")}))
        current, reference = (runs[p[s]] for s in ("case", "full"))
        current.match(reference)
        views = {}
        for name, run in (("Full", reference), ("Compact", current)):
            z = layer_check.read(run)
            j = int(np.searchsorted(z["clock"], 17521))
            views[name] = reread(z, run.grid.dnh * 1000, run.meta["input"]["njsc"], j)
        for key, observed in views["Full"].items():
            second = views["Compact"][key]
            require(
                observed == second if isinstance(observed, str) else abs(observed - second) < 1e-8,
                "different mask response",
            )
        cold[label] = views
    return dict(
        neighbor=dict(Compact=case, Full=full, site=a.site, weather=a.meta["input"]["weather"][1]["half"]),
        endpoints=summary,
        cold_year_readout=cold,
        leaves=LEAVES,
        records=layer_check.INDEX,
        release=False,
        training=False,
        scope="Neighbor after k17520 to k18912. Rain and snowfall from Compact with matched inputs, "
        "soil input on both. Signed canopy extrema cover k17377-18912. Annual rows are "
        "249.0-113.0 December and Jan 1 exits only. US is not uptake. No is_under_mcr "
        "observation or counterfactual trajectory.",
    ), table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    args = parser.parse_args()
    store = Records(args.compact_outputs.resolve(strict=True))
    result, table = check(store)
    report = review.encode(result)
    if args.write:
        require(re.fullmatch("access-[0-9]{2}", args.write), "name")
        folder = store.folder / WINTER / args.write
        require(folder.resolve() == folder and folder.parent.is_dir(), "path")
        folder.mkdir()
        with (folder / "report.json").open("xb") as f:
            f.write(report)
        with (folder / "endpoints.tsv").open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    print(digest(report), result["endpoints"], "release=False")


if __name__ == "__main__":
    main()
