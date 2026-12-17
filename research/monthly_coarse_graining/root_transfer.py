"""Same-site contrasts across a pre-specified v6 checkpoint panel, no learned parameters."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

from .canopy_cost import capture, prepare
from .paired_cost import pin
from .rain_timing import inspect_archive, scenarios
from .water_interface import archive_manifest, archived_point, expanded, from_archive, photo


def matched(rows, excluded):
    """One pair per switching site, nearest in time then earlier shallow year."""
    groups = {}
    for r in rows:
        if r["site"] not in excluded:
            groups.setdefault(r["site"], {})[int(r["year"])] = int(r["single"]) == 2
    for site, states in sorted(groups.items()):
        choices = [(abs(a - b), a, b) for a in states for b in states if states[a] and not states[b]]
        if choices:
            _, a, b = min(choices)
            yield site, a, b


def monthly_cases(entry, roots, mean, rain, edges):
    """Switch at month entry. Use stored daily vegstress and humrel endpoints as proxies."""
    import numpy as np

    mass = 48 * mean - entry[1:]
    bad = (mass < -1e-8) | (mass > 47 + 1e-8)
    paths = scenarios(rain, entry, np.where(bad, 0.5, mean))
    for a in paths.values():
        a[bad] = mean[bad, None]
    count = (roots > 0).sum(1)
    daily = np.r_[False, ((count == 1) & (roots[:, 1] == 1))[:-1]]
    monthly = np.repeat(daily[edges[:-1]], np.diff(edges))
    return paths, daily, monthly, bad


def point(loaded, args, frames, template, calc):
    import numpy as np

    from .audit_v6 import EDGES, require

    water, roots, rain, depth = inspect_archive(args.root, loaded)
    env, _, variants, pair, gpp, info = from_archive(args.root, loaded, frames, include_phase=False)
    mean = variants["daily"][:, 0]
    paths, days, months, bad = monthly_cases(water, roots, mean, rain, EDGES)
    cases = {
        "daily": variants["daily"],
        "flat": paths["flat"],
        "block": paths["block"],
        "month_mean": variants["monthly"],
        "hold": np.repeat(water[EDGES[:-1]], np.diff(EDGES))[:, None],
    }
    pred = {}
    t = perf_counter()
    for name, values in cases.items():
        inputs = expanded(env, values)
        parts = []
        for start in range(0, 365, 16):
            ix = np.minimum(start + np.arange(16), 364)
            parts.append(np.asarray(calc(pair[ix], {k: v[ix] for k, v in inputs.items()}, template)))
        y = np.concatenate(parts)[:365]
        require(np.isfinite(y).all(), name)
        pred[name] = y
    info.update(
        seconds=perf_counter() - t,
        depth_mm=depth,
        invalid=int(bad.sum()),
        max_mass_violation=float(np.max(np.maximum(-48 * mean + water[1:], 48 * mean - water[1:] - 47).clip(0))),
    )
    pred["day_switch"] = np.where(days, pred["block"], pred["daily"])
    pred["switch"] = np.where(months, pred["block"], pred["daily"])
    pred["switch_flat"] = np.where(months, pred["block"], pred["flat"])
    rows = []
    for month, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True), 1):
        i = slice(lo, hi)
        row = dict(
            site=info["site"],
            year=info["year"],
            month=month,
            year_shallow=int(roots[-1, 1] == 1.0 and (roots[-1] > 0).sum() == 1),
            shallow=int(months[lo]),
            shallow_days=int(days[i].sum()),
            invalid=int(bad[i].sum()),
            invalid_gpp=float(gpp[i][bad[i]].sum()),
            rain_mm=21600 * rain[i].sum(),
            mean_water=mean[i].mean(),
            start_water=water[lo],
            start_layers=int((roots[lo - 1] > 0).sum()) if lo else None,
            lai=pair[lo, 0],
            actual=gpp[i].sum(),
        )
        for k, v in pred.items():
            row[k] = v[i].sum()
            row[k + "_abs"] = abs(v[i] - gpp[i]).sum()
        rows.append(row)
    return rows, info


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import SITES, digest, require, write_csv
    from .root_screen import YEARS

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "runtime")
    start = perf_counter()
    m = archive_manifest(args.root, args.archive)
    by_key = {
        (r["landpoint_id"], r["year"]): r
        for r in m["shards"]
        if r["temporal_split"] == r["spatial_split"] == "train" and r["year"] in YEARS
    }
    with args.panel.open(encoding="utf8") as f:
        panel = list(csv.DictReader(f))
    require(len(panel) == len(by_key) == 1605 and len({(r["site"], r["year"]) for r in panel}) == 1605, "fixed panel")
    for r in panel:
        require(by_key[r["site"], int(r["year"])]["checkpoint_sha256"] == r["sha256"], "panel provenance")
    pairs = list(matched(panel, SITES))
    require(len(pairs) == 69, "matched sample")
    frames, _, _, _, sha = capture(args.root)
    template = prepare(frames)
    calc = jax.jit(jax.vmap(photo, in_axes=(0, 0, None)))
    args.output.mkdir(parents=True, exist_ok=False)
    rows, sources = [], []
    with (args.output / "progress.jsonl").open("x", encoding="utf8") as log:
        for n, (site, a, b) in enumerate(pairs, 1):
            for year in (a, b):
                loaded = archived_point(args.root, args.archive, m, by_key[site, year])
                months, info = point(loaded, args, frames, template, calc)
                require(months[-1]["year_shallow"] == int(year == a), (site, year))
                rows.extend(months)
                sources.append(info)
                print(json.dumps(dict(months=months, source=info)), file=log, flush=True)
            if n == 1 or n % 10 == 0:
                print(n, site, round(perf_counter() - start, 2), flush=True)
    write_csv(args.output / "months.csv", rows)
    meta = dict(
        panel_sha256=digest(args.panel.read_bytes()),
        sources=sources,
        sha256=sha,
        cpu=args.cpu,
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        numpy=np.__version__,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - start,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(len(rows), meta["wall_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output", "panel"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
