"""Read the paired dry-event archives. No integration, mutation or tolerance changes."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from jax_orchidee.sechiba.hydrol import USDA_MCW
from research.monthly_coarse_graining.delivery_capture import verify

from ..renewal import records


def write_table(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("empty table")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, keys, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return records.write(path, buf.getvalue().encode())


def first(clock, mask):
    positions = np.flatnonzero(mask)
    return int(clock[positions[0]]) if positions.size else None


def norm(v):
    v = np.asarray(v, dtype=np.float64)
    return np.max(abs(v.reshape(len(v), -1)), axis=1)


def gap(a, b):
    return norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))


def volume(liquid, dz):
    # hydrol_soil 6474, 6492-6496, 6520. Interior nodes span both neighbors.
    m = np.asarray(liquid)
    dz = np.asarray(dz, dtype=float)
    verify(m.shape[-1] == 11 and dz.shape == (11,) and dz[0] == 0, "CWRR geometry")
    out = np.zeros_like(m, dtype=float)
    out[..., 1:] = dz[1:] * (3 * m[..., 1:] + m[..., :-1]) / 8
    out[..., :-1] += dz[1:] * (3 * m[..., :-1] + m[..., 1:]) / 8
    return out


def index(meta, clock, ix):
    k = int(clock[ix])
    d, t = divmod(k - (meta["year"] - 1961) * 17520 - 1, 48)
    return dict(site=meta["key"], year=meta["year"], day=d + 1, step=t + 1, k=k)


def transition_rows(m, arms, r, s, selected):
    f, c = arms
    k = f["clock"]
    dz = m["input"]["dz_mm"]
    wilt = USDA_MCW[m["input"]["njsc"] - 1]
    residual = [volume(a["actual.liquid"], dz) - volume(np.full(11, wilt), dz) for a in arms]
    for i in selected:
        row = index(m, k, i)
        row.update(
            pre_mc=gap(f["full.fast.soil.soil.mc"][i : i + 1], c["full.fast.soil.soil.mc"][i : i + 1])[0],
            incoming_roots=gap(f["full.fast.soil.soil.roots"][i : i + 1], c["full.fast.soil.soil.roots"][i : i + 1])[0],
            tri_full_vs_C_replay=np.max(abs(f["actual.tri"][i] - r["replay.compact.tri"][i])),
            same_inlet_tri=np.max(abs(f["actual.tri"][i] - r["replay.native.tri"][i])),
            same_inlet_mc=np.max(abs(f["actual.mc"][i] - r["replay.native.mc"][i])),
            same_inlet_h=float(f["actual.exit_humrel"][i] - r["replay.native.exit_humrel"][i]),
            same_inlet_gpp=float(f["actual.gpp"][i] - r["replay.native.gpp"][i]),
            post_mc=np.max(abs(f["actual.mc"][i] - c["actual.mc"][i])),
            node=int(abs(f["actual.mc"][i] - c["actual.mc"][i]).argmax() + 1),
        )
        # Identify the layer that most changes actual water stress. If all are
        # equal, use the wettest supported layer (the support can also be empty).
        diff = abs(f["actual.us"][i] - c["actual.us"][i])
        weights = np.maximum(f["actual.roots"][i], c["actual.roots"][i])
        j = int((diff if np.any(diff) else weights).argmax())
        row["layer"] = 1 + j
        for n, (prefix, label, arm) in enumerate((("F", "native", f), ("C", "compact", c))):
            key = prefix + "_"

            def put(name, v):
                row[key + name] = v

            for name in ("under", "exit_humrel", "gpp", "transpir", "limit", "growth"):
                put(name, arm["actual." + name][i])
            put("h_in", arm["full.fast.humrel"][i])
            put("rootset", ",".join(str(p + 1) for p in np.flatnonzero(arm["actual.roots"][i] > 0)))
            put("root_in", arm["full.fast.soil.soil.roots"][i, j])
            put("root_out", arm["actual.roots"][i, j])
            put("us", arm["actual.us"][i, j])
            put("node_liquid", arm["actual.liquid"][i, j])
            put("mm_above_wilt", residual[n][i, j])
            put("wet", arm["actual.shumdiag"][i, j])
            for name in ("measured", "profile", "flag", "roots", "profile_flag"):
                put("h_" + name, s[label + "." + name + ".exit_humrel"][i])
            for name in ("humrel", "moisture", "profile_mc", "profile_us", "profile_roots"):
                tag = "replay." + name + ("_reverse" if n else "") + "."
                if tag + "gpp" in r:
                    put("swap_" + name + "_gpp", r[tag + "gpp"][i])
                    put("swap_" + name + "_h", r[tag + "exit_humrel"][i])
                    put("swap_" + name + "_under", r[tag + "under"][i])
        yield row


def ledger(m, d):
    for i, day in enumerate(d["day"]):
        row = dict(site=m["key"], year=m["year"], day=int(day))
        for arm, prefix in (("native.", "F_"), ("compact.", "C_")):
            for name in ("demand", "reserve", "balance", "valid"):
                row[prefix + name] = d[arm + "measured." + name][i]
            for label, src in (("", "day"), ("self_", "measured.obs"), ("swap_", "swap.obs")):
                for j, label2 in ((0, "gpp"), (1, "npp"), (4, "maint")):
                    row[prefix + label + label2] = d[arm + src][i, j]
        row["positive_switch"] = (row["F_gpp"] > 0) != (row["C_gpp"] > 0)
        yield row


def differences(m, allsteps, *, selected):
    def row(name, x, y, clock):
        a = gap(x, y)
        i = int(a.argmax())
        masks = {
            "first_nonzero": a > 0,
            "first_gt_1em10": a > 1e-10,
            "first_gt_1em8": a > 1e-8,
            "first_gt_1em6": a > 1e-6,
            "support": np.any(((x > 0) != (y > 0)).reshape(len(x), -1), axis=1),
        }
        yield dict(
            site=m["key"],
            year=m["year"],
            scope=selected,
            name=name,
            count=len(a),
            peak=float(a[i]),
            peak_k=int(clock[i]),
            **{k: first(clock, v) for k, v in masks.items()},
        )

    clock = allsteps["clock"]
    for name in allsteps:
        if name.startswith("native."):
            tag = name[7:]
            yield from row(tag, allsteps[name], allsteps["compact." + tag], clock)


def analyze(home):
    pin = (home / "receipt").read_text().strip()
    m = records.data(home / "run.json", pin)
    y = m["year"]
    reading = json.loads((home / "read.json").read_bytes())
    verify(
        reading.get("pin", reading.get("receipt")) == pin
        and reading["code"] == m["code"]
        and reading["year"] == y
        and reading["key"] == m["key"]
        and not reading["eligible"]
        and reading["matched"] == m["matched"]
        and m["status"] == "probe"
        and not m["release"]
        and not m["teacher"],
        "case receipt",
    )

    def read(name):
        return records.load(home, m, name)

    f, c, r, s = map(read, ("native", "compact", "paired-" + str(y), "supply"))
    k = f["clock"]
    for a in (c, r, s):
        np.testing.assert_array_equal(k, a["clock"])
    verify(np.all(np.diff(k) > 0), "clock order")
    matched = m[str(y)]["same"]
    controls = dict(
        site=m["key"],
        year=y,
        code=m["code"],
        run=pin,
        clocks=len(k),
        matched=m["matched"],
        full_original=m["observed_native"]["identical"],
        compact_original=m["observed_compact"]["identical"],
        measured_scalars=matched["same"]["values"],
        one_step_max=matched["same"]["max_abs"],
        same_over=matched["same"]["above_absolute"],
        same_discrete=matched["same"]["discrete"],
        repeat=sum(q["bits_different"] for q in matched["repeat"].values()),
        self_max=matched["self"]["max_abs"],
        self_over=matched["self"]["above_absolute"],
        supply_F=m["diagnostic"]["native"]["max_abs"],
        supply_C=m["diagnostic"]["compact"]["max_abs"],
    )
    both = {"clock": k}
    for name in f:
        if name.startswith(("actual.", "full.")) and name in c:
            both["native." + name] = f[name]
            both["compact." + name] = c[name]
    gaps = list(differences(m, both, selected="selected"))
    events = np.zeros(len(k), bool)
    for x in ("actual.under", "actual.exit_humrel", "actual.gpp", "actual.roots"):
        switch = np.any(((f[x] > 0) != (c[x] > 0)).reshape(len(k), -1), axis=1)
        events |= switch
        controls["switch_" + x[7:]] = int(switch.sum())

    def peak(name):
        return gap(f[name], c[name]).argmax()

    events[[peak("actual." + name) for name in ("roots", "us", "exit_humrel", "gpp", "mc", "transpir")]] = True
    if "continuous" in m["files"]:
        obs = read("continuous")
        np.testing.assert_array_equal(obs["clock"], (y - 1961) * 17520 + np.arange(49, 17521))
        for side in ("native", "compact"):
            np.testing.assert_array_equal(obs[side + ".humrel"][1:], obs[side + ".exit_humrel"][:-1])
        gaps.extend(differences(m, obs, selected="continuous_D2_D365"))
        dg = obs["daily.native"][:, :6] - obs["daily.compact"]
        flip = (obs["daily.native"][:, 0] > 0) != (obs["daily.compact"][:, 0] > 0)
        controls.update(
            first_daily_gt_1em8=first(np.arange(1, 366), norm(dg) > 1e-8),
            flip_days=",".join(str(x + 1) for x in np.flatnonzero(flip)),
            debit_F=m["debit"]["native"]["max_abs"],
            debit_C=m["debit"]["compact"]["max_abs"],
        )
        entries = list(ledger(m, read("debit")))
    else:
        verify(y == 1968 and len(k) == 48, "unidentified observation")
        events[:] = True
        entries = []
    for q in gaps:
        if q["name"] in ("mc", "roots", "us", "exit_humrel", "gpp", "actual.under"):
            events |= np.isin(k, [v for j, v in q.items() if j.startswith("first_") and v])
    events[:-1] |= events[1:] & (np.diff(k) == 1)
    events[1:] |= events[:-1] & (np.diff(k) == 1)
    return controls, gaps, entries, list(transition_rows(m, (f, c), r, s, np.flatnonzero(events)))


def audit(out, sources):
    rows = [analyze(p) for p in sources]
    out.mkdir()
    tables = {}
    for i, label in enumerate(("controls", "differences", "debit", "transitions")):
        lines = [x[0] for x in rows] if i == 0 else [r for x in rows for r in x[i]]
        if lines:
            tables[label] = dict(count=len(lines), sha=write_table(out / (label + ".tsv"), lines))
    return records.write(out / "index.json", records.encode(dict(tables=tables, teacher=False, release=False)))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("out", type=Path)
    args.add_argument("sources", type=Path, nargs="+")
    spec = args.parse_args()
    print(audit(spec.out.resolve(), [p.resolve() for p in spec.sources]))
