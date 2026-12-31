"""Bounded, non-promotable D17 checks on authorized free compute nodes."""

import argparse
import os
import resource
import socket
import time
import traceback
from pathlib import Path

import jax

if not hasattr(jax, "enable_x64"):
    jax.enable_x64 = jax.experimental.enable_x64

from . import route, source
from .split import require

CASES = (("103.0-115.0", 1961), ("319.0-089.0", 1966), ("223.0-107.0", 1961), ("311.0-121.0", 2001))


def inputs(db):
    cases = []
    for site, first in CASES:
        start = time.perf_counter()
        try:
            ex, m = db.sample(site, first)
            m.update(
                size_bytes=sum(a.nbytes for a in jax.tree.leaves(ex)),
                read_s=time.perf_counter() - start,
                restart_shapes=[list(x.shape) for x in ex.initial[1:]],
            )
            cases.append(m)
            print(site, first, m["flags"], m["teacher_ledger_mm"], m["producer_water_peak"], m["swe_mm"], m["read_s"])
        except Exception as exc:
            traceback.print_exc()
            cases.append(dict(site=site, first=first, error=str(exc)))
    return dict(cases=cases, passed=sum("error" not in c for c in cases), count=len(cases))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("input", "cpu", "gpu"))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    require(a.out.parent.resolve() == route.OUT and a.out.name not in ("", ".", ".."), "output")
    a.out.mkdir(exist_ok=False)
    info = dict(
        release=source.RELEASE,
        code=os.environ["ORCHIDEE_BENCH_GIT"],
        pilot=True,
        mode=a.mode,
        host=socket.gethostname(),
        jax=jax.__version__,
        x64=bool(jax.config.jax_enable_x64),
    )
    require(info["x64"], "precision")
    start = time.perf_counter()
    db = source.Source("train")
    info["index_s"] = time.perf_counter() - start
    if a.mode == "input":
        info.update(inputs(db))
    else:
        raise RuntimeError("training is not authorized on this revision")
    info.update(wall_s=time.perf_counter() - start, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print("sealed", route.write(a.out / "small.json", route.encode(info)))
    require(info["count"] == info["passed"], "incomplete check")


if __name__ == "__main__":
    main()
