"""Training-site only. Disentangle observer, replay, same-inlet and trajectory effects.

No chained counterfactual. A transfer denotes one field (or a named group)
replaced for one independent evaluation. Interacting results are not additive.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import multisoil_control
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory
from ..renewal import departures, records
from . import evidence, summary, thermal

SAMPLE = "ebad7a2398cad54f9129c686cb6114194b8d1cd466567d0b6fd06c151385e949"
CELLS = "5618a91406026d0923aeb9dc81e8bdaee421218ae55590132846d2cb981b0c54"
EXECUTED = "0227e356e93d211429de2ecfa310e053f8886a1bd2c93d6287618ab5b56b7174"
JOB = "17804398"
LABEL = "thermal-02"
PILOT = "diag-02"
YEARS = {"leaf221": {1961: 364, 1962: 112}, "snow329": {1961: 140}}
VARIABLES = (
    "store",
    "limit",
    "moisture",
    "thermal",
    "soilcap",
    "soilflx",
    "ground_temperature",
    "qsurf",
    "rstruct",
    "surface",
    "humrel",
    "plant",
    "pack",
    "cgrnd_snow",
    "dgrnd_snow",
)
INVERSE = ("store_reverse", "limit_reverse", "skin_reverse")


def group(data, name):
    mark = name + "."
    return {k[len(mark) :]: v for k, v in data.items() if k.startswith(mark)}


def signed_peak(x):
    x = np.ravel(x)
    return x[np.argmax(abs(x))]


def add_transfer(row, name, delta):
    """Keep the soil evaporation limit separate from the acceptance limit."""
    key = "swap_" + name
    verify(key not in row, "duplicate transfer")
    row[key] = delta


def statistic(x, ref, clock):
    verify(
        x.shape == ref.shape and len(x) == len(clock) and np.isfinite(x).all() and np.isfinite(ref).all(), "field axes"
    )
    # Integer IDs and bool flags have no tolerance.
    if x.dtype.kind in "iub":
        verify(ref.dtype.kind == x.dtype.kind, "discrete field")
        d = np.abs(x.astype(np.int64) - ref.astype(np.int64))
        bad = d != 0
        scale = d
    else:
        bad = departures.failures(ref, x)
        d = abs(x - ref)
        scale = d / (1e-8 + 1e-10 * abs(ref))
    u = np.unravel_index(scale.argmax(), scale.shape)
    return dict(
        count=x.size,
        over=int(bad.sum()),
        changed=int((x != ref).sum()),
        peak=float(d.max()),
        ratio_max=float(scale[u]),
        k_ratio=int(clock[u[0]]),
        first_bad=int(clock[np.nonzero(bad)[0][0]]) if bad.any() else None,
    )


def slices(key, year, clock, old):
    site, pin = thermal.windows.SOURCES[key]
    base = old / "results/probes-01/train" / site
    other = old / "results/window-01" / key
    m = records.data(base / "run.json", pin)
    n = records.data(other / "run.json", thermal.NATIVE[key])
    verify(
        m["input"]["role"] == "train"
        and m["witness"]["unchanged"]
        and n["ctrl_exact"]
        and m["key"] == n["input"]["site"] == site
        and n["compact_trial"] == pin,
        "source pairing",
    )
    # Archived read, no call to either integrator.
    first = 17520 * (year - 1961)
    native = records.load(other, n, "native-" + str(year))
    side = records.load(base, m, "side")
    tape = records.load(base, m, "mother")
    with np.load(base / "prefix.npz", allow_pickle=False) as f:
        verify(sha((base / "prefix.npz").read_bytes()) == m["witness"]["prefix"]["pin"], "cache identity")
        air = {k.removeprefix("days.air."): f[k].reshape(-1)[clock - 1] for k in f.files if k.startswith("days.air.")}
    np.testing.assert_array_equal(native["clock"][clock - first - 1], clock)

    def take(seq, k, previous, remote=False):
        count = 17520 if remote else 35040
        i = clock - 1 - (first if remote else 0) - int(previous)
        verify(i.min() >= 0 and i.max() < count, "prior clock")
        return seq[k].reshape(count, -1)[i]

    source = {}
    own = {}
    for name, a, b in (
        ("fast.ground_temperature", "surface", "temp_sol"),
        ("fast.soil.soil.mc", "step_mc", "mc"),
        ("fast.soil.soil.roots", "step_roots", "roots"),
        ("fast.soil.soil.us", "us", "us"),
        ("fast.thermal.soilflx", "soilflx", "soilflx"),
        ("fast.thermal.soilcap", "soilcap", "soilcap"),
        ("fast.humrel", "exit_humrel", "exit_humrel"),
        ("fast.qsurf", "exit_qsurf", "exit_qsurf"),
        ("liquid", "liquid", "liquid"),
        ("pack.snowdz", "snowdz", "snowdz"),
    ):
        source[name] = take(native, a, True, True)
        own[name] = take(side if b in side else tape, b, True)
    outlet = {}
    for name in thermal.TARGET:
        outlet[name] = (take(native, name, False, True), take(side if name in side else tape, name, False))
    return source, own, outlet, air, take(side, "precip_snow", False)[:, 0]


def packet(base, key, ticket, sample):
    path = base / key
    m = records.data(path / "run.json", ticket)
    verify(
        (path / "receipt").read_text().strip() == ticket
        and m["code"] == thermal.EXEC
        and m["key"] == key
        and m["script"] == EXECUTED
        and m["native"] == thermal.NATIVE[key]
        and m["compact"] == thermal.windows.SOURCES[key][1]
        and m["job"] == (None if sample else JOB)
        and m["sample"] == sample
        and not (m["release"] or m["teacher"])
        and m["finished"]
        and m["runtime"]["runtime"]["x64"],
        "thermal identity",
    )
    verify(
        ("receipt " + key + " " + ticket) in (base / f"worker-{m['rank']}.log").read_text(encoding="utf8").splitlines(),
        "separate read",
    )
    return m


def compare_replays(a, p, m):
    full, live = group(a, "actual"), group(p, "live")
    repeats = {name: group(p, "replay." + name) for name in ("native", "compact", "ae_unused", *VARIABLES, *INVERSE)}
    same, own = repeats["native"], repeats["compact"]
    report = {}
    first = thermal.compare_native(full, same, report)
    again = multisoil_control.delta(live, {k: own[k] for k in live})
    verify(
        first == m["same"] and again == m["self"] and all(m[k] == v for k, v in report.items()), "different comparisons"
    )
    verify(
        all(not r["bits_different"] for r in m["repeat"].values())
        and records.tree_signature(own) == records.tree_signature(repeats["ae_unused"]),
        "one-step repeat or AE",
    )
    return full, live, repeats


def observe(old, folder, key, year, count, m, tables):
    site = thermal.windows.SOURCES[key][0]
    row = m[str(year)]
    a = records.load(folder, m, f"full-{year}")
    b = records.load(folder, m, f"paired-{year}")
    clock = a["clock"]
    np.testing.assert_array_equal(clock, b["clock"])
    np.testing.assert_array_equal(clock, thermal.times(key, year, count))
    x, y = group(a, "full"), group(b, "own")
    f, c, parts = compare_replays(a, b, row["same"])
    s, r = parts["native"], parts["compact"]
    note = dict(
        site=site,
        year=year,
        steps=len(clock),
        first=clock[0],
        last=clock[-1],
        full_blocks=len(row["full"]["block_changes"]),
        full_changed=row["full"]["prior"]["bits_different"],
        daily_changed=row["full"]["daily"]["bits_different"],
        compact_changed=row["compact"]["prior"]["bits_different"],
        december_changed=row["compact"].get("end", {}).get("bits_different"),
        native_repeat=row["same"]["repeat"]["native"]["bits_different"],
        own_repeat=row["same"]["repeat"]["compact"]["bits_different"],
        ae_dummy=row["same"]["unused"]["bits_different"],
        discrete_same=row["same"]["same"]["discrete"],
    )
    source, own, outlet, air, snow = slices(key, year, clock, old)
    np.testing.assert_array_equal(b["snow"], snow)
    for k in air:
        np.testing.assert_array_equal(b["air." + k], air[k])
    for name, fields, ref in (("full", x, source), ("compact", y, own)):
        same = {k: fields[k].reshape(len(clock), -1) for k in ref}
        check = multisoil_control.delta(ref, same)
        note[name + "_prior_changes"] = check["bits_different"]
        note[name + "_prior_peak"] = check["max_abs"]
        note[name + "_prior_name"] = check["worst"]
    for k, (nf, nc) in outlet.items():
        np.testing.assert_array_equal(f[k].reshape(nf.shape), nf)
        np.testing.assert_array_equal(c[k].reshape(nc.shape), nc)
    tables["controls"].append(note)
    for label, first, second in (
        ("continuous", f, c),
        ("same", f, s),
        ("self", c, r),
        ("inlet_only", s, r),
        ("prior", x, y),
    ):
        for k in sorted(first.keys() & second.keys()):
            summary_row = statistic(second[k], first[k], clock)
            tables["fields"].append(dict(site=site, year=year, kind=label, field=k, **summary_row))
    for name in departures.PROFILE:
        for i, j in zip(*np.where(departures.failures(f[name], c[name])), strict=True):
            u, v, base, changed = [obj[name][i, j] for obj in (f, c, s, r)]
            scale = 1e-8 + 1e-10 * abs(u)
            d = dict(
                site=site,
                field=name,
                **summary.clocks(clock[i]),
                level=j + 1,
                native=u,
                compact=v,
                gap=v - u,
                limit=scale,
                same_gap=base - u,
                self_gap=changed - v,
                inlet_gap=changed - base,
                delta_rebuild=(v - u) - (base - u) - (changed - base) + (changed - v),
            )
            for n in (*VARIABLES, *INVERSE):
                add_transfer(d, n, parts[n][name][i, j] - (changed if n in INVERSE else base))
            d["snow"] = snow[i]
            d["layer"] = bool(np.any(f["snowdz"][i] > 0) | np.any(c["snowdz"][i] > 0))
            tables["cells"].append(d)
    watch = (
        "limit",
        "store",
        "bare",
        "wet",
        "transpir",
        "ground",
        "surface",
        "soilflx",
        "soilcap",
        "netrad",
        "sensible",
        "latent_flux",
        "gsmean",
        "exit_qsurf",
        "exit_humrel",
        "gpp",
        "growth",
        "liquid",
        "mc",
        "shumdiag",
        "stempdiag",
    )
    for i, k in enumerate(clock):
        item = dict(
            site=site,
            **summary.clocks(k),
            rain=air["precip_rain"][i],
            snow=snow[i],
            layer=bool(np.any(f["snowdz"][i] > 0) | np.any(c["snowdz"][i] > 0)),
            under=int(f["under"][i]),
            replay_under=int(s["under"][i]),
            bin_change=int(np.sum(f["bin"][i] != s["bin"][i])),
            inlets_bin_change=int(np.sum(r["bin"][i] != s["bin"][i])),
            saturation_f=f["store"][i] - f["qsintmax"][i],
            saturation_s=s["store"][i] - s["qsintmax"][i],
            saturation_r=r["store"][i] - r["qsintmax"][i],
        )
        for name in (
            "fast.soil.limit",
            "fast.soil.store",
            "fast.ground_temperature",
            "fast.qsurf",
            "fast.thermal.soilflx",
            "fast.thermal.soilcap",
            "fast.thermal.ptn",
            "fast.soil.soil.mc",
            "plant.lai",
            "plant.veget",
        ):
            item["in_" + name] = signed_peak(y[name][i] - x[name][i])
        for name in watch:
            for tag, obj, ref in (("live", c, f), ("same", s, f), ("self", r, c), ("pre", r, s)):
                item[tag + "_" + name] = signed_peak(obj[name][i] - ref[name][i])
        tables["clocks"].append(item)
        for field in (
            "surface",
            "soilflx",
            "shumdiag",
            "stempdiag",
            "limit",
            "ground",
            "store",
            "bare",
            "wet",
            "latent_flux",
        ):
            diff = np.ravel(r[field][i] - s[field][i])
            level = int(abs(diff).argmax())
            # Transfers in the reverse direction start at the Compact inlet and switch to native.
            row = dict(
                site=site,
                k=k,
                field=field,
                level=level + 1,
                pre=diff[level],
                actual=np.ravel(c[field][i] - f[field][i])[level],
                same=np.ravel(s[field][i] - f[field][i])[level],
            )
            for name in (*VARIABLES, *INVERSE):
                initial = r if name in INVERSE else s
                add_transfer(row, name, np.ravel(parts[name][field][i] - initial[field][i])[level])
            tables["switch"].append(row)
    return note


def wet_masks(old, key="leaf221"):
    """Census both supervised years, separate from the same-inlet intervals."""
    site, pin = thermal.windows.SOURCES[key]
    home = old / "results/probes-01/train" / site
    other = old / "results/window-01" / key
    m = records.data(home / "run.json", pin)
    n = records.data(other / "run.json", thermal.NATIVE[key])
    native = [records.load(other, n, "native-" + str(y)) for y in (1961, 1962)]
    tape = records.load(home, m, "mother")
    side = records.load(home, m, "side")

    def read(k):
        return (side if k in side else tape)[k].reshape(35040, -1)

    def raw(k):
        return np.concatenate([v[k] for v in native]).reshape(35040, -1)

    keys = ("shumdiag", "liquid", "exit_humrel", "growth", "us", "gpp")
    x = {k: raw(k) for k in keys}
    y = {k: read(k) for k in keys}
    x["roots"] = raw("step_roots")
    y["roots"] = read("roots")
    verify(sha((home / "prefix.npz").read_bytes()) == m["witness"]["prefix"]["pin"], "training target")
    with np.load(home / "prefix.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(y["shumdiag"], z["sample.target.shumdiag"].reshape(35040, 11))
    mask = (x["shumdiag"] > 0) != (y["shumdiag"] > 0)
    i, j = np.where(mask)
    dz = np.asarray(m["input"]["dz_mm"])
    mat = m["input"]["materials"]
    rel = []
    for v in (x, y):
        liquid = v["liquid"][i]
        verify((v["shumdiag"][i] > 0).any(1).all(), "under-mcr ambiguous")
        projected = departures.wetness(liquid, dz, mat)
        np.testing.assert_array_equal(projected[np.arange(len(i)), j] > 0, v["shumdiag"][i, j] > 0)
        offset = departures.layers(liquid, dz) - departures.layers(np.full_like(liquid, mat["mcw_mineral"]), dz)
        rel.append(offset[np.arange(len(i)), j])
    verify(all(i < 35039), "next clock")
    for a, (step, level) in enumerate(zip(i, j, strict=True)):
        data = dict(
            site=site,
            **summary.clocks(step + 1),
            level=level + 1,
            native=x["shumdiag"][step, level],
            compact=y["shumdiag"][step, level],
            full_mm_above_wilt=rel[0][a],
            compact_mm_above_wilt=rel[1][a],
            native_root=x["roots"][step, level],
            compact_root=y["roots"][step, level],
            native_us=x["us"][step, level],
            compact_us=y["us"][step, level],
            compact_sink=read("rootsink")[step, level],
            compact_sink_next=read("rootsink")[step + 1, level],
            full_mask=x["shumdiag"][step, level] > 0,
            compact_mask=y["shumdiag"][step, level] > 0,
        )
        for k in ("growth", "exit_humrel", "gpp"):
            for d in (0, 1):
                data[k + ("_next" if d else "")] = y[k][step + d, 0] - x[k][step + d, 0]
        yield data


def check_cells(old, rows):
    raw = inventory.pinned(old / "departures-01/cells.tsv", CELLS)
    keys = ("site", "field", "k", "level")

    def typed(row):
        return tuple(str(row[k]) for k in keys)

    seen = {typed(r): r for r in csv.DictReader(raw.decode().splitlines(), delimiter="\t")}
    verify(len(seen) == len(rows) and set(seen) == {typed(r) for r in rows}, "original rejection set")
    for r in rows:
        prior = seen[typed(r)]
        for k in ("native", "compact", "gap", "limit"):
            verify(float(prior[k]) == r[k], "old number")
    print("reproduced", len(rows), "elements", len({(r["site"], r["k"]) for r in rows}), "clocks")


def tables():
    return {k: [] for k in ("controls", "clocks", "cells", "fields", "switch")}


def analyze(root, tag, pins):
    base = root / inventory.ROOT
    old, archive = base / evidence.OLD, base / evidence.NEW
    output = archive / tag
    verify(not output.exists() and re.fullmatch("thermal-read-[0-9]{2}", tag), "new report only")
    verify(sha(Path(thermal.__file__).read_bytes()) == EXECUTED and pins.keys() == YEARS.keys(), "replay versions")
    samples = archive / "results" / PILOT
    m = packet(samples, "leaf221", SAMPLE, True)
    pilot = observe(old, samples / "leaf221", "leaf221", 1961, 28, m, tables())
    items = tables()
    folder = archive / "results" / LABEL
    for key, years in YEARS.items():
        m = packet(folder, key, pins[key], False)
        for y, n in years.items():
            print(observe(old, folder / key, key, y, n, m, items))
    check_cells(old, items["cells"])
    items["wet-mask"] = list(wet_masks(old))
    output.mkdir()
    files = {k: summary.write_rows(output / (k + ".tsv"), v) for k, v in items.items()}
    result = dict(
        release=False,
        training=False,
        job=JOB,
        cells=CELLS,
        pilot=pilot,
        sample=SAMPLE,
        script=sha(Path(__file__).read_bytes()),
        executed=EXECUTED,
        pins=pins,
        files=files,
    )
    print("report", records.write(output / "report.json", records.encode(result)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tag")
    cli.add_argument("leaf221")
    cli.add_argument("snow329")
    args = cli.parse_args()
    analyze(args.root.resolve(strict=True), args.tag, dict(leaf221=args.leaf221, snow329=args.snow329))
