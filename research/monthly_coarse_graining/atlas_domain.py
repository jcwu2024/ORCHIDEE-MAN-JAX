"""Localize the first rejected day without ever publishing or training on a failed trajectory."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import compact_carbon as carbon
from . import compact_model, compact_run
from . import compact_package as pkg
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_physical as physical
from . import teacher50_store as store
from .delivery_capture import verify


def observed(site, initial, params, days):
    import jax

    def step(state, day):
        new, result = compact_model.advance(site, state, params, day)
        return new, (result, state.plant.carbon, new.plant.carbon)

    return jax.lax.scan(step, initial, days)


def facts(stock):
    return dict(
        leaf=float(stock[0]),
        stock4=float(stock[3]),
        minimum=float(stock.min()),
        leaf_age_sum=float(stock[17:].sum()),
        valid=bool(carbon._valid_stock(stock)),
    )


def locate(a, station, ident):
    import jax

    start = perf_counter(), process_time()
    cls = plan.SITES[station]
    home = a.root / data.OUT / "sites" / station
    p = home / "physical-01"
    raw = (p / "failure.json").read_bytes()
    r = json.loads(raw)
    verify(
        r["site"] == station
        and r["plan"] == plan.PROTOCOL
        and r["njsc"] == cls
        and r["runtime"] == ident
        and r["source"] == common.scripts(physical.SOURCES)
        and "unsupported daily plant transition" in r["reason"],
        "wrong failure",
    )
    first, days, _, pin = inputs.load(home / "input-01", station, digest=r["inputs"])
    year = int(r["active"])
    key = "day1" if year == 1961 else str(year - 1)
    state = pkg.rebuild(pkg.read_npz(p / (key + ".npz"), r["files"][key]))["column"]
    lo = max(365 * (year - 1961), 1)
    verify(int(state.clock) == lo * 48, "window")
    args = jax.device_put(
        (first["site"], state, first["params"], jax.tree.map(lambda x: x[lo : 365 * (year - 1960)], days))
    )
    physical.check_texture(args[0], cls)

    def failed(fn):
        exe, _ = compact_run.compile_checked(physical.bind2(fn) if cls == 2 else fn, *args)
        err, (_, daily) = jax.block_until_ready(exe(*args))
        verify(err.get() == r["reason"], "rejection changed")
        return jax.device_get(daily)

    original = failed(compact_model.integrate)
    i = int(np.flatnonzero(~original.carbon.valid)[0])
    diag, before, after = failed(observed)
    for lhs, rhs in zip(jax.tree.leaves(original), jax.tree.leaves(diag), strict=True):
        np.testing.assert_array_equal(lhs[: i + 1], rhs[: i + 1])
    b, c = facts(before[i]), facts(after[i])
    gpp = float(original.obs[i, 0])
    reasons = [
        k
        for k, v in dict(
            negative_gpp=gpp < 0,
            entry_stock=not b["valid"],
            exit_stock=not c["valid"],
            leaf_floor=c["leaf"] <= carbon.FLOOR,
        ).items()
        if v
    ]
    report = dict(
        site=station,
        njsc=cls,
        protocol=plan.PROTOCOL,
        inputs=pin,
        failure=common.sha(raw),
        year=year,
        doy=i + 1 + int(year == 1961),
        clock=int(original.clock[i]),
        exact_prefix=i + 1,
        gpp=gpp,
        npp=float(original.obs[i, 1]),
        before=b,
        after=c,
        reasons=reasons or ["other plant gate"],
        sources=common.scripts((*physical.SOURCES, "atlas_domain")),
        runtime=ident,
        **store.elapsed(start),
    )
    dest = a.root / data.OUT / "domain" / station
    dest.mkdir(parents=True, exist_ok=False)
    token = store.seal(dest, report)
    print(station, year, report["doy"], gpp, report["reasons"], c["leaf"], token, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--site", nargs="+", required=True, choices=plan.SITES)
    a = p.parse_args()
    data.active(a.root)
    _, ident = common.runtime(a)
    for s in a.site:
        locate(a, s, ident)
