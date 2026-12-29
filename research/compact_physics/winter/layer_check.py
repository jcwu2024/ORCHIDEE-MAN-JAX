"""Read-only identity checks on measured 11-layer liquid and water uptake.

Isolate one read at fixed MC, entering nroot and all other inputs.
No new hydrology, assimilation, state transition or cross-engine restart.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from jax_orchidee.sechiba.hydrol import USDA_MCF, USDA_MCW, USDA_PCENT

from ..global_validation.domain_readback import Records, require
from . import clocks, compare, review
from .effects import integrated
from .records import WINTER, digest, join

INDEX = "820f26cae50705a59edfab853b6c178a97b44a39aa2320f5e5955700c4e6aca7"


def factors(water, dz, prior, texture):
    """Read-only source identities for this mineral tile, not a time step.

    F hydrol_soil 6584–6602, 6665–6684. Only a tree on a present
    tile with DYN_NROOT_LARIX, no peat and NEW_WATSTRESS disabled.
    Returns pre-is_under_mcr factors. That switch is not in the series.
    """
    require(water.shape == prior.shape and water.shape[1:] == (11,) and dz.shape == (11,), "grid")
    require(1 <= texture <= len(USDA_MCW) and np.all(np.isfinite(water)) and np.all(water > 0), "mineral series")
    sm = integrated(water, dz)
    cap = integrated(np.full_like(water, USDA_MCF[texture - 1]), dz)
    wilt = integrated(np.full_like(water, USDA_MCW[texture - 1]), dz)
    span = cap - wilt
    require((span > 0).all(), "thresholds")
    avail = np.clip((sm - wilt) / (USDA_PCENT[texture - 1] * span) * span / span, 0, 1)
    avail[:, 0] = 0
    wet = (prior > 0) * avail
    total = wet.sum(1, keepdims=True)
    roots = np.divide(wet, total, out=prior.copy(), where=total > 0)
    us = avail * roots
    stress = (np.clip((sm - wilt) * span / (span**2), 0, 1) * roots).sum(1)
    return dict(roots=roots, us=us, exit_humrel=us.sum(1), growth=stress), avail


def split(us, transpir):
    h = us.sum(1, keepdims=True)
    return np.divide(us, h, out=np.zeros_like(us), where=h > 1e-8) * transpir[:, None]


def nodes(mask):
    return ",".join(str(n + 1) for n in np.flatnonzero(mask))


def audit(x, dz, texture):
    """Report the direct liquid read, then the weight change, in that order.

    The second diagnostic is conditional on the actual demand next step.
    Do not present it as the model's predicted demand under changed water.
    """
    k = x["clock"]
    require(k.ndim == 1 and len(k) > 1 and np.all(np.diff(k) == 1), "sequential intervals")
    mc = x["mc"] if "mc" in x else x["moisture"]
    liq = x["liquid"]
    gap = mc - liq
    layer = integrated(gap, dz)
    require((gap >= 0).all() and (x["roots_in"] >= 0).all(), "negative storage or roots")
    base, _ = factors(liq, dz, x["roots_in"], texture)
    comparison = {name: compare.compare(x[name], v, k) for name, v in base.items()}
    comparison["sink"] = compare.compare(x["rootsink"], split(x["us_in"], x["transpir"]), k)
    # The annual root geometry may change. The US and HUMREL handoff must not.
    for name, target in [("us", "us_in"), ("exit_humrel", "humrel")]:
        require(not clocks.changed(x[name][:-1], x[target][1:]).any(), "handoff " + name)
    # Do not guess an is_under_mcr flag for rows where it could suppress
    # positive supply. If encountered, require a new observation of it.
    require(
        not any(z["over"] for z in comparison.values())
        and np.array_equal(base["roots"] > 0, x["roots"] > 0)
        and np.array_equal(base["us"] > 0, x["us"] > 0)
        and np.array_equal(base["exit_humrel"] > 0, x["exit_humrel"] > 0),
        "unexplained root or supply transition",
    )
    other, avail = factors(mc, dz, x["roots_in"], texture)
    fixed = (avail * base["roots"]).sum(1)
    direct = fixed - base["exit_humrel"]
    weights = other["exit_humrel"] - fixed
    dh = other["exit_humrel"] - base["exit_humrel"]
    ds = other["us"] - base["us"]
    # Ice-free rows are their own zero control.
    iced = (gap > 0).any(1)
    require(not any(np.any(other[name][~iced] != v[~iced]) for name, v in base.items()), "control")
    demand = x["transpir"][1:]
    sink = split(base["us"][:-1], demand)
    corrected = split(other["us"][:-1], demand)
    err = compare.compare(x["rootsink"][1:], sink, k[1:])
    require(not err["over"], "next withdrawal")
    pieces = []
    for start, end in clocks.spans(k, iced):
        ii = np.flatnonzero((k >= start) & (k <= end))
        select = ii[np.argmax(abs(dh[ii]))]
        j = ii[-1] + 1
        again = np.flatnonzero(iced[j:])
        post = np.arange(j, min(j + 48, j + int(again[0]) if len(again) else len(k)))
        live = ii[ii + 1 < len(k)]
        peak_idx = live[np.argmax(abs(sink[live] - corrected[live]).max(1))] if len(live) else None
        num = peak_idx if peak_idx is not None and (sink[peak_idx] != corrected[peak_idx]).any() else None
        local = gap[ii] > 0
        reach = layer[ii] > 0
        actual = x["rootsink"][ii]
        drift = np.abs(ds[select])
        pieces.append(
            dict(
                first=start,
                last=end,
                nodes=nodes(local.any(0)),
                integrated_layers=nodes(reach.any(0)),
                actual_uptake_layers=nodes((actual > 0).any(0)),
                uptake_mm=float(actual.sum()),
                uptake_indexed_on_icy_node_mm=float(actual[local].sum()),
                uptake_in_ice_adjacent_layer_mm=float(actual[reach].sum()),
                steps_with_zero_inlet_supply=int((x["humrel"][ii] == 0).sum()),
                minimum_exit_supply=float(x["exit_humrel"][ii].min()),
                at=int(k[select]) if dh[select] != 0 else None,
                direct_H=float(direct[select]),
                weight_H=float(weights[select]),
                total_H=float(dh[select]),
                growth_change=float(other["growth"][select] - base["growth"][select]),
                largest_us_node=int(drift.argmax() + 1) if drift.max() else None,
                changed_root_mask=int(((base["roots"][ii] > 0) != (other["roots"][ii] > 0)).sum()),
                changed_supply_gate=int(((base["exit_humrel"][ii] > 1e-8) != (other["exit_humrel"][ii] > 1e-8)).sum()),
                next_demand_steps=len(live),
                next_sink_clock=int(k[num] + 1) if num is not None else None,
                max_next_sink_change_mm=compare.peak(sink[live] - corrected[live]) if len(live) else None,
                thaw_steps_observed=len(post),
                first_thawed_uptake=next((int(k[n]) for n in post if (x["rootsink"][n] > 0).any()), None),
                thawed_uptake_mm=float(x["rootsink"][post].sum()) if len(post) else None,
                thawed_gpp=float(x["gpp"][post].sum()) if len(post) else None,
            )
        )
    return dict(
        first=int(k[0]),
        last=int(k[-1]),
        intervals=len(k),
        ice_steps=int(iced.sum()),
        zero_control=int((~iced).sum()),
        observed=comparison,
        next_step=err,
        episodes=pieces,
        under_mcr_observed=False,
    )


def read(run):
    if "window" in run.meta["files"]:
        return run.read("window")
    return join([run.read("steps-1961"), run.read("steps-1962")])


def summarize(store):
    raw = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(raw) == INDEX, "unbound winter series")
    m = json.loads(raw)
    labels = [v[s] for v in m["arms"].values() for s in ("case", "full") if s in v]
    sims = review.load(store, dict(m, runs={k: m["runs"][k] for k in labels}))
    results, table = {}, []
    for tag, loc in m["arms"].items():
        for label in ("case", "full"):
            if label not in loc:
                continue
            sim = sims[loc[label]]
            if label == "full":
                sims[loc["case"]].match(sim)
            info = sim.meta["input"]
            flags = info["flags"]
            require(info["name"] == tag and not flags["NEW_WATSTRESS"] and flags["dyn_nroot_larix"], "binding")
            series = read(sim)
            z = audit(series, sim.grid.dnh * 1000, info["njsc"])
            engine = "Compact" if label == "case" else "Full"
            results[sim.label] = dict(site=sim.site, engine=engine, texture=info["njsc"], **z)
            table.extend(dict(site=sim.site, arm=tag, engine=engine, **row) for row in z["episodes"])
    return dict(
        index=INDEX,
        records=results,
        pins=store.pins,
        release=False,
        training=False,
        contrast="Diagnostic total minus actual liquid. No time propagation. Hold the next actual transpiration fixed.",
        thaw="Up to 48 intervals from first fully liquid exit, censored at refreeze or window end.",
    ), table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    args = parser.parse_args()
    store = Records(args.compact_outputs.resolve(strict=True))
    report, table = summarize(store)
    raw = review.encode(report)
    if args.write:
        require(re.fullmatch("layers-[0-9]{2}", args.write), "name")
        target = store.folder / WINTER / args.write
        require(target.resolve() == target and target.parent.is_dir(), "archive")
        target.mkdir()
        with (target / "report.json").open("xb") as f:
            f.write(raw)
        with (target / "episodes.tsv").open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    print("SHA256", digest(raw), "series", len(report["records"]), "ice episodes", len(table), "release=False")


if __name__ == "__main__":
    main()
