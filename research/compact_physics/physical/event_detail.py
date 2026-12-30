"""Decode the signed, independent F (full JAX) and C (Compact) dry-down probes.

No integration or model generation. Keep single-step replay, actual trajectories,
two Fortran inlets and the post-hoc arithmetic experiment distinct.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from ..renewal import records
from . import route_audit as audit
from . import source_control as literal

# A small set of consecutive neighborhoods. The 1983 continuous-only switch
# at k388552 must not acquire hypothetical intervention results.
EXAMPLES = {
    ("181.0-097.0", 1983): (387136, 387181, 387602, 387902, 389166),
    ("181.0-097.0", 1984): (405138, 405188, 405285, 405291, 405503, 405956),
    ("185.0-097.0", 1968): (122641, 122658, 122688),
    ("185.0-097.0", 1969): (142148,),
    ("231.0-115.0", 1962): (31871, 31877, 32168),
}
SIDES = (("F", "native"), ("C", "compact"))


def passes(m, x):
    """Compare literal first transfer with a pre-divide and one-round analogue.

    Only the transfer to node two and its own upward correction to mcr.
    Subsequent redistribution can change that node again. Never use these
    numbers as forcing or infer the compiler's emitted instructions.
    """
    a, b = map(float, x[:2])
    dz = m["input"]["dz_mm"]
    lower = m["input"]["materials"]["mcr"]
    overflow = max(lower - a, 0.0)
    p, q = dz[0] + dz[1], dz[1] + dz[2]
    ratio = p / q
    for label, v in (
        ("mul_div", b - overflow * p / q),
        ("predivide", b - overflow * ratio),
        ("one_round_prediv", float(Fraction(b) - Fraction(overflow) * Fraction(ratio))),
    ):
        value = v + max(lower - v, 0.0)
        yield dict(
            order=label,
            node1=a,
            node2=b,
            excess=overflow,
            p=p,
            q=q,
            intermediate_hex=v.hex(),
            node2_corrected=value,
            above=value - lower,
        )


def register(total, offset, table, x, y, key, pos):
    """Count ALL switched supports and original absolute excursions; no rescaling."""
    a, b = np.asarray(x), np.asarray(y)
    verify(
        a.shape == b.shape and len(a) == len(pos) and np.isfinite(a).all() and np.isfinite(b).all(),
        "conformable arrays",
    )
    err = np.abs(a.astype(float) - b.astype(float))
    flips = (a > 0) != (b > 0)
    i = np.unravel_index(err.argmax(), err.shape)
    total.append(
        dict(
            **offset,
            name=key,
            values=a.size,
            peak=err[i],
            peak_k=pos[i[0]],
            over=np.count_nonzero(err > 1e-8),
            positive_switch=np.count_nonzero(flips),
            exact_zero_diff=np.count_nonzero((a == 0) != (b == 0)),
        )
    )
    for j in np.argwhere(flips | ((a == 0) != (b == 0)) | (err > 1e-8)):
        p = tuple(j)
        table.append(
            dict(
                **offset,
                name=key,
                k=pos[p[0]],
                index_1based=",".join(str(q + 1) for q in p[1:]),
                target=a[p],
                control=b[p],
                abs=err[p],
                positive_switch=bool(flips[p]),
                exact_zero_diff=bool((a[p] == 0) != (b[p] == 0)),
            )
        )


def transfers(out, m, arm, name, side, r, w, rows):
    k = arm["clock"]
    observable = {h[7:]: x for h, x in arm.items() if h.startswith("actual.")}
    comp = {h: r["replay." + name + "." + h] for h in observable}
    fields = dict(site=m["key"], year=m["year"], arm=side)
    details = []
    for key, x in observable.items():
        register(
            details, dict(**fields, comparison="trajectory_vs_C_same_input"), out["exceptions"], x, comp[key], key, k
        )
    record = m[str(m["year"])]["same"]["same" if side == "F" else "self"]
    verify(sum(b["over"] for b in details) == record["above_absolute"], "same step tally")
    out["tests"].extend(details)
    for method, trial in (("layer", observable), ("smooth", observable if side == "F" else comp)):
        col = name + "." + method + "."
        data = w[col + "clock"]
        ii = np.searchsorted(k, data)
        np.testing.assert_array_equal(k[ii], data)
        for h in literal.TARGET:
            label = "self_vs_smooth" if side == "C" and method == "smooth" else "trajectory_vs_" + method
            register(
                out["tests"], dict(**fields, comparison=label), out["exceptions"], trial[h][ii], w[col + h], h, data
            )
    joined = np.flatnonzero(np.diff(k) == 1)
    for x, y in (("exit_humrel", "humrel"), ("roots", "soil.soil.roots"), ("mc", "soil.soil.mc")):
        np.testing.assert_array_equal(observable[x][joined], arm["full.fast." + y][joined + 1])
    metrics = dict(
        **fields,
        steps=len(k),
        adjacent=len(joined),
        root_writes=int((observable["roots"] > 0).sum()),
        last_root_max=float(np.max(observable["roots"][-1])),
    )
    out["continuity"].append(metrics)
    pre = arm["full.fast.soil.soil.roots"]
    tri = observable["tri"] if side == "F" else r["replay.compact.tri"]
    for i in rows:
        stamp = dict(**audit.index(m, k, i), arm=side)
        if k[i] == 122658:
            for p in passes(m, tri[i]):
                out["order"].append(
                    dict(
                        **stamp,
                        **p,
                        step_node2=observable["mc"][i, 1],
                        smooth_node2=w[name + ".smooth.mc"][np.searchsorted(w[name + ".smooth.clock"], k[i]), 1],
                    )
                )
        for j in range(11):
            line = dict(
                **stamp,
                layer=j + 1,
                root_in=pre[i, j],
                node_in=arm["full.fast.soil.soil.mc"][i, j],
                tri=tri[i, j],
                tri_origin="observed" if side == "F" else "own_replay",
                rootsink=observable["rootsink"][i, j],
            )
            for h in literal.LAYOUT[:-1]:
                line[h] = observable[h][i, j]
                line["C_same_" + h] = comp[h][i, j]
            for tag in ("layer", "smooth"):
                q = name + "." + tag + "."
                pos = np.flatnonzero(w[q + "clock"] == k[i])
                if len(pos):
                    for h in literal.LAYOUT:
                        line[tag + "_" + h] = w[q + h][pos[0], j]
                    for h in literal.TAIL:
                        line[tag + "_" + h] = w[q + h][pos[0]]
            out["layers"].append(line)


def flux_summary(a, b):
    """F minus C arithmetic totals over observed days, not trajectory attribution."""
    a, b = np.asarray(a), np.asarray(b)
    verify(a.shape == b.shape and a.shape[1] == 6 and a.shape[0] in (1, 365), "daily columns")
    pos = (a[:, 0] > 0) != (b[:, 0] > 0)
    zero = (a[:, 0] == 0) != (b[:, 0] == 0)
    d = a - b
    row = dict(
        days=len(a),
        positive_switch=int(pos.sum()),
        zero_switch=int(zero.sum()),
        F_negative=int((a[:, 0] < 0).sum()),
        C_negative=int((b[:, 0] < 0).sum()),
        switched_days=",".join(str(j + 1) for j in np.flatnonzero(pos)),
    )
    for label, mask in (("all", np.ones(len(a), bool)), ("switch", pos), ("other", ~pos)):
        for j, k in ((0, "gpp"), (1, "npp"), (4, "maint"), (5, "growth")):
            row[label + "_" + k] = d[mask, j].sum()
    return row, pos


def case(out, base, folder, token, info):
    home = base / folder
    verify(home.resolve() == home and home.is_relative_to(base) and info["pin"] == token, "wrong input")
    m = records.data(home / "run.json", token)
    key, year = m["key"], m["year"]
    verify(
        info["label"] == key + "-" + str(year) and m["matched"] and not m["release"] and not m["teacher"], "unsigned"
    )

    def read(name):
        return records.load(home, m, name)

    f, c, r, s = map(read, ("native", "compact", "paired-" + str(year), "supply"))
    with np.load(base / "literal-01" / (info["label"] + ".npz"), allow_pickle=False) as file:
        w = dict(file)
    clocks = f["clock"]
    for d in (c, r, s, w):
        np.testing.assert_array_equal(clocks, d["clock"])
    centers = EXAMPLES[key, year]
    verify(np.isin(centers, clocks).all() and np.all(np.diff(clocks) > 0), "clock points")
    ii = np.flatnonzero(np.min(abs(clocks[:, None] - np.array(centers)[None, :]), axis=1) <= 2)
    for (side, label), arm in zip(SIDES, (f, c), strict=True):
        transfers(out, m, arm, label, side, r, w, ii)
    for i, row in zip(ii, audit.transition_rows(m, (f, c), r, s, ii), strict=True):
        for side, variant in (("F", "native"), ("C", "compact")):
            for name in ("exit_humrel", "gpp", "under"):
                row[side + "_C_same_" + name] = r["replay." + variant + "." + name][i]
        for name in ("thermal", "ground_temperature", "plant", "store", "limit"):
            row["F_swap_" + name + "_h"] = r["replay." + name + ".exit_humrel"][i]
        out["handoff"].append(row)
    if "continuous" in m["files"]:
        allsteps = read("continuous")
        a, b = (allsteps["daily." + tag][:, :6] for _, tag in SIDES)
        days = read("debit")
        row, flip = flux_summary(a, b)
        verify(np.isin(np.flatnonzero(flip) + 1, days["day"]).all(), "missing flip charge")
        for (_, tag), orig in zip(SIDES, (a, b), strict=True):
            np.testing.assert_array_equal(days[tag + ".day"], orig[days["day"] - 1])
        for entry in audit.ledger(m, days):
            if entry["positive_switch"]:
                out["charges"].append(entry)
    else:
        verify(year == 1968 and len(clocks) == 48, "unknown short day")
        row, _ = flux_summary(f["daily"][None, :6], c["daily"][None, :6])
    out["fluxes"].append(dict(site=key, year=year, **row))


def inspect(home, pin, dest):
    doc = literal.read(home / "literal-01", pin)
    spec = records.data(home / "deploy" / "literal-cases.json", doc["manifest"])
    verify(doc["source"] == spec["digest"] and len(spec["cases"]) == len(EXAMPLES), "source provenance")
    tables = defaultdict(list)
    for label, token in spec["cases"].items():
        case(tables, home, label, token, doc["cases"][Path(label).name])
    verify({(r["site"], r["year"]) for r in tables["fluxes"]} == set(EXAMPLES), "set of years")
    dest.mkdir()
    manifest = {
        k: dict(count=len(rows), sha=audit.write_table(dest / (k + ".tsv"), rows)) for k, rows in tables.items()
    }
    return records.write(
        dest / "index.json", records.encode(dict(source=pin, tables=manifest, teacher=False, release=False))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(inspect(args.root.resolve(), args.source, args.dest.resolve()))
