"""D9 application of the unchanged D5 paired audit and D7 nominal-only budget."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import joint_use as use
from . import multisoil_common as common
from . import multisoil_pairs as pairs
from . import teacher50_store as store
from .delivery_capture import verify

SOURCES = tuple(dict.fromkeys((*data.SOURCES, *use.SOURCES, "atlas_assess")))


def assess(a):
    start = perf_counter(), process_time()
    data.active(a.root)
    site = a.site
    plan.fit_only([site])
    path = a.root / data.OUT
    home = path / "sites" / site
    row, idx = data.index(a.root, site)
    proc, ident = common.runtime(a)
    verify(row["runtime"] == ident and row["eligible"] and row["provider"] == plan.NAME, "native pairing scope")
    dossiers = {stage: home / (stage + "-01") for stage in use.STAGES}
    dossiers["native"] = home / f"native-{a.native:02}"
    dossiers["pairs"] = home / f"pairs-{a.pair:02}"
    meta = {}
    pins = {"index": idx}
    for stage, p in dossiers.items():
        r, token = common.verified(p, site, stage)
        verify(r["runtime"] == ident, "runtime drift")
        meta[stage] = r
        pins[stage] = token
    pair = meta["pairs"]
    verify(
        pair["source"] == common.scripts(pairs.SOURCES)
        and pair["full"]
        and pair["through"] == 2010
        and pair["trace_and_regression"]
        and pair["compact_version"] == "host_checked",
        "paired audit",
    )
    for key, name in (("inputs", "input"), ("physical", "physical"), ("control", "control"), ("labels", "labels")):
        verify(row["pins"][key] == pins[name] == pair[key], "pair chain " + key)
    verify(pair["native"] == pins["native"] and row["pins"]["cache"] == pins["cache"], "index chain")
    _, _, daily, snap = pairs.physical.load(dossiers["physical"], site, pins["input"], pin=pins["physical"])
    native, compact = use.replay(dossiers, meta, daily, snap)
    ex = data.read(a.root, site, "index-01", idx, training=True)
    np.testing.assert_array_equal(ex.obs, compact[:, :6])
    b = use.budget(native, compact, pair)
    report = dict(
        site=site,
        njsc=row["njsc"],
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        source=common.scripts(SOURCES),
        runtime=ident,
        through=2010,
        pins=pins,
        strict=pair["passed"],
        budget=b,
        method_pass=b["biomass"]
        and b["processes"]
        and row["signed"]["passed"]
        and not any(pair["origin"][k]["beyond"] for k in ("step1", "day1")),
        rss_mib=proc.memory_info().rss / 2**20,
        **store.elapsed(start),
    )
    folder = path / "assess" / site
    folder.mkdir(parents=True, exist_ok=False)
    pin = store.seal(folder, report)
    print(site, pin, report["strict"], report["method_pass"], b["changes"], b["scaled"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("pair", "native"):
        p.add_argument("--" + key, type=int, choices=range(1, 5), default=1)
    p.add_argument("--site", required=True)
    p.add_argument("--cpu", type=int, required=True)
    assess(p.parse_args())
