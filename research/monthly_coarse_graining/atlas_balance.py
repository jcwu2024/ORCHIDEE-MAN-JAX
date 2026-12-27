"""Read the first denied daily balance from the unmodified checked executable.

For D9 attribution only. Restore the last accepted year and replay the failed
year exactly as produced. Do not save, use or publish a continuation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import compact_model, compact_run
from . import compact_package as pkg
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_physical as physical
from . import teacher50_store as store
from .delivery_capture import sha, verify

# compact_model.advance, reduction over all 48 half-hour steps. Equality fails.
LIMITS = dict(soil=1e-8, canopy=1e-8, evaporation=1e-8, energy=1e-7)


def first(ledger):
    peaks = np.column_stack([getattr(ledger, k) for k in LIMITS])
    verify(np.isfinite(peaks).all() and (peaks >= 0).all(), "invalid daily residual")
    passes = (peaks < list(LIMITS.values())).all(axis=1)
    verify(not passes.all(), "no failed balance found")
    i = int(np.flatnonzero(~passes)[0])
    values = dict(zip(LIMITS, peaks[i].tolist(), strict=True))
    return i, values, [k for k, v in values.items() if v >= LIMITS[k]]


def locate(a, s, ident):
    import jax

    start = perf_counter(), process_time()
    path = a.root / data.OUT / "sites" / s
    folder = path / "physical-01"
    raw = (folder / "failure.json").read_bytes()
    r = json.loads(raw)
    verify(
        s in plan.TRAIN
        and r["site"] == s
        and r["plan"] == plan.PROTOCOL
        and r["njsc"] == plan.SITES[s]
        and r["runtime"] == ident
        and r["source"] == common.scripts(physical.SOURCES)
        and "water or energy imbalance" in r["reason"],
        "registered physical failure",
    )
    x, days, _, pin = inputs.load(path / "input-01", s, digest=r["inputs"])
    year = int(r["active"])
    key = "day1" if year == 1961 else str(year - 1)
    opening = pkg.rebuild(pkg.read_npz(folder / (key + ".npz"), r["files"][key]))["column"]
    lo, hi = max(1, 365 * (year - 1961)), 365 * (year - 1960)
    verify(1961 <= year <= 2010 and int(opening.clock) == lo * 48, "year boundary")
    args = jax.device_put((x["site"], opening, x["params"], jax.tree.map(lambda z: z[lo:hi], days)))
    physical.check_texture(args[0], r["njsc"])
    fn = physical.bind2(compact_model.integrate) if r["njsc"] == 2 else compact_model.integrate
    executable, _ = compact_run.compile_checked(fn, *args)
    error, (_, daily) = jax.block_until_ready(executable(*args))
    verify(error.get() == r["reason"], "original gate changed")
    i, values, failed = first(jax.device_get(daily.ledger))
    clock = int(daily.clock[i])
    verify(clock == (lo + i + 1) * 48, "refused clock")
    row = dict(
        site=s,
        soil=r["njsc"],
        year=year,
        doy=i + 1 + int(year == 1961),
        clock=clock,
        residual=values,
        failed=failed,
        limits=LIMITS,
        failure=sha(raw),
        inputs=pin,
        source=common.scripts((*physical.SOURCES, "atlas_balance")),
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        runtime=ident,
        **store.elapsed(start),
    )
    dest = a.root / data.OUT / "balance" / s
    dest.mkdir(parents=True, exist_ok=False)
    print(s, year, row["doy"], failed, values, store.seal(dest, row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "cache"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--site", nargs="+", required=True, choices=plan.TRAIN)
    args = parser.parse_args()
    data.active(args.root)
    _, identity = common.runtime(args)
    for station in args.site:
        locate(args, station, identity)
