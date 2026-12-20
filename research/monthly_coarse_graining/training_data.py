"""Bind fixed training-only benchmarks to portable, numeric input files."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import checked_fit, long_fit, long_panel, process_fit, scale2_cases, shared_data
from . import compact_package as package
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITES = scale2_cases.SITES + ("313.0-079.0", "109.0-107.0", "115.0-123.0", "025.0-109.0", "273.0-109.0", "249.0-111.0")
PLAN = Path(__file__).with_name("SCALE2_PROTOCOL.md")
SOURCES = tuple(dict.fromkeys(checked_fit.SOURCES + ("shared_data", "long_fit", "scale2_cases", "training_data")))
CONFIG = dict(seed=17, width=24, memory=48)
PURPOSE = scale2_cases.PURPOSE


def roster(years, batch):
    verify(years in (1, 6, 24, 48) and batch in (1, 2, 4, 8), "benchmark shape")
    verify(batch <= 2 or years <= 6, "long inputs limited to the original two cases")
    return SITES[:batch]


def pack(example):
    site, column, params, days, target, *diagnostics = example
    fields = dict(site=site, column=column, params=params, days=days, target=target)
    if diagnostics:
        fields["dawn"], fields["draw"] = diagnostics
    return package.flatten(fields)


def unpack(fields, years, *, legacy=False):
    from . import compact_driver, daily_boundary, daily_joint

    n = years * 365

    def take(key):
        return {k.removeprefix(key + "."): v for k, v in fields.items() if k.startswith(key + ".")}

    def record(cls, prefix, **nested):
        leaves = {k: v for k, v in take(prefix).items() if "." not in k}
        return cls(**nested, **leaves)

    static = package.rebuild({k: v for k, v in fields.items() if k.split(".")[0] in ("site", "column", "params")})
    column, params = static["column"], static["params"]
    days = record(compact_driver.Days, "days", air=record(compact_driver.Atmosphere, "days.air"))
    target = record(daily_joint.Target, "target", end=record(daily_boundary.Fields, "target.end"))
    expected = (static["site"], column, params, days, target)
    if "draw" in fields:
        expected += (record(process_fit.Dawn, "dawn"), fields["draw"])
    verify(int(column.clock) == long_panel.CLOCK and params.shape == (4,) and target.obs.shape == (n, 6), "case shape")
    np.testing.assert_array_equal(days.end_clock, long_panel.CLOCK + 48 * np.arange(1, n + 1))
    np.testing.assert_array_equal(days.new_year, np.arange(n) % 365 == 0)
    verify(set(pack(expected)) == set(fields), "unexpected benchmark fields")
    if legacy:
        verify(len(expected) == 7 and years == 6, "conditional control only on six years")
        return expected
    return expected[:5]


def prefix(example, days):
    import jax

    verify(0 < days <= len(example[3].end_clock), "prefix outside example")
    return (*example[:3], *jax.tree.map(lambda x: x[:days], example[3:5]))


def load(folder, years, batch, *, legacy=False):
    """Portable loader, with explicitly allowed types and no pickle or external file paths."""
    from . import rooted_boundary

    path = folder / "run.json"
    raw = path.read_bytes()
    info = json.loads(raw)
    years_on_disk = max(years, 6)
    sites = roster(years, batch)
    verify(
        info["purpose"] == PURPOSE
        and info["physics"] == long_panel.PHYSICS
        and info["years"] == years_on_disk
        and info["plan"] == sha(PLAN.read_bytes())
        and info["source"] == scripts(SOURCES)
        and info["sites"] == list(roster(years_on_disk, 8 if years_on_disk == 6 else 2))
        and set(info["cases"]) == set(info["sites"])
        and info["origin"] == dict(step=1460, weights=checked_fit.WEIGHT_SHA, report=checked_fit.PRE, network=CONFIG)
        and json.loads((folder / "complete.json").read_bytes()) == {"run": sha(raw)},
        "input binding",
    )
    verify(not legacy or years == 6, "legacy control years")
    p, norm = rooted_boundary.restore(folder / "weights.npz", checked_fit.WEIGHT_SHA, CONFIG)
    items = []
    for code in sites:
        row = info["cases"][code]
        verify(
            row["site"] == code and row["arm"] == "base" and row["group"] == "train" and row["exact"], "resource sample"
        )
        fields = package.read_npz(folder / (code + ".npz"), row["archive"])
        example = unpack(fields, years_on_disk, legacy=legacy)
        items.append(prefix(example, 365) if years == 1 else example)
    return (
        (p, norm),
        tuple(items),
        dict(run=sha(raw), source_git=info["git"], sites=list(sites), weights=checked_fit.WEIGHT_SHA),
    )


def create(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import rooted_boundary, shared_fit
    from .fit_horizon import write

    years = args.years
    sites = roster(years, 8 if years == 6 else 2)
    dest = args.output
    info = identity(args)
    verify(
        info["physics"] == long_panel.PHYSICS
        and Path(info["module"]).resolve().parent == Path("jax_orchidee").resolve(),
        "wrong checkout",
    )
    panel = args.data / "compact_20261219/panel"
    x = args.data / "shared_20261219"
    physical, labels = x / "long_panel", x / "long_labels"
    fit = x / "cohort/roots_pre"
    data = shared_data.Training(panel, ident, info["physics"], 6, None, case_cache=1)
    p, norm, origin = rooted_boundary.load_fit(fit)
    verify(
        origin == checked_fit.start(fit, data.roster, CONFIG) and sum(a.size for a in jax.tree.leaves(p)) == 34512,
        "weights",
    )
    info.update(
        purpose=PURPOSE,
        sites=list(sites),
        years=years,
        cases={},
        origin=origin,
        plan=sha(PLAN.read_bytes()),
        source=scripts(SOURCES),
        runtime=ident,
    )
    if years == 6:
        record = dict(
            physics=info["physics"],
            roster=data.roster,
            arms=list(shared_fit.fit.FIT_ARMS),
            days=2190,
            network=CONFIG,
            starting=origin,
        )
        info["controls"], draws = checked_fit.receipt(args.data / "v2_20261220", record)
    elif years == 24:
        admission = long_fit.admitted(physical, labels, data.roster)
        info["labels_manifest"] = admission["manifest"]
    else:
        inputs = args.data / "scaling_round2_dbca2c43/bench_inputs"
        info["labels_manifest"] = long_panel.file_sha(inputs / "manifest.json")
        verify(json.loads((inputs / "manifest.json").read_bytes())["status"] == "ok", "pending 48-year inputs")
    dest.mkdir(parents=True, exist_ok=False)
    meta = json.loads((fit / "run.json").read_bytes())["checkpoints"]["1460"]
    (dest / "weights.npz").write_bytes((fit / meta["file"]).read_bytes())
    verify(long_panel.file_sha(dest / "weights.npz") == checked_fit.WEIGHT_SHA, "weight transfer")
    for code in sites:
        row = data.rows[code]
        if years == 6:
            args6, z = process_fit.labels(data, code, "base")
            del z
            case = (*args6, draws[code + "/base"])
            source = row["arms"]["base"]
        elif years == 24:
            entry = admission["rows"][code]
            c = long_fit.case_input(physical, entry, ident, years * 365)
            case = long_fit.example(labels, entry, c, "base")
            source = entry["arms"]["base"]
            del c
        else:
            case = scale2_cases.load_benchmark(inputs, physical, code, ident)
            source = json.loads((inputs / "manifest.json").read_bytes())["sites"][code]["base"]
        fields = pack(case)
        path = dest / (code + ".npz")
        # The temporary numeric copies are already local. Prefer fast, exact reloads.
        with path.open("xb") as stream:
            np.savez(stream, **fields)
        digest = long_panel.file_sha(path)
        restored = unpack(package.read_npz(path, digest), years, legacy=years == 6)

        def check(a, b):
            verify(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), "input round trip")

        jax.tree.map(check, case, restored)
        info["cases"][code] = dict(
            site=code,
            group="train",
            arm="base",
            receipt=row["receipt"],
            base=source,
            archive=digest,
            bytes=path.stat().st_size,
            fields=len(fields),
            exact=True,
        )
        del fields, restored, case
        print(code, years, info["cases"][code]["bytes"], flush=True)
    verify(
        info["source"] == scripts(SOURCES) and info["plan"] == sha(PLAN.read_bytes()), "source changed during export"
    )
    info.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(dest / "run.json", info)
    write(dest / "complete.json", dict(run=long_panel.file_sha(dest / "run.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--years", type=int, choices=(6, 24, 48), required=True)
    cli.add_argument("--cpu", type=int, default=10)
    create(cli.parse_args())
