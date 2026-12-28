"""D10. Read and authenticate the entire fixed pool once, create a two-year view and moments."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_data as data
from . import atlas_fit, atlas_plan, large_check, multisoil_net, teacher50_data
from . import forge_pool as spec
from . import joint_common as jc
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write


def run(args):
    start = perf_counter(), process_time()
    root = args.root
    data.active(root)
    proc, ident = common.runtime(args)
    base = common.identity(args)
    verify(
        base["physics"] == spec.PHYSICS
        and ident["source_sha256"] == store.PACKAGE
        and Path(base["module"]).resolve().parents[1] == spec.HERE.parents[1],
        "wrong physical checkout",
    )
    f = root / spec.OUT
    dest, cache = f / "data", f / "prefix"
    verify(not (dest / "complete.json").exists(), "immutable dataset")
    dest.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    d9, _ = store.sealed(root / data.OUT / "fit/epoch-007-01", spec.FINAL)
    rows = d9["binding"]["sites"]
    verify({s: x["batch"] for s, x in rows.items()} == spec.pool(), "D9 ledger disagreement")
    atlas_fit.panel(root, rows, ident)
    order = sum(spec.groups("P")[1], [])
    atlas_plan.fit_only(order)
    names = sorted(set((*atlas_fit.SOURCES, "forge_pool", "forge_prepare")))
    row = dict(
        **base,
        runtime=ident,
        protocol=spec.PROTOCOL,
        history=spec.HISTORY,
        fit=spec.FINAL,
        source=spec.source(*names),
        started=jc.now(),
        rows={},
        stats_order=order,
    )
    write(dest / "inputs.json", row)
    print("pinned", len(order), ident["backend"], base["module"], flush=True)

    def samples():
        for i, s in enumerate(order, 1):
            t = perf_counter()
            x = spec.original(root, s, rows[s])
            loaded = perf_counter() - t
            short = large_check.prefix(x, 2)
            p = cache / (s + ".npz")
            if p.exists():
                pin = spec.digest(p)
            else:
                pin = spec.pack(p, short)
            y = spec.unpack(p, pin)
            for task in ("conditional", "joint"):
                verify(
                    jc.fingerprint(multisoil_net.item(short, task)) == jc.fingerprint(multisoil_net.item(y, task)),
                    "prefix roundtrip",
                )
            del y, short
            row["rows"][s] = dict(
                **rows[s],
                prefix=pin,
                bytes=p.stat().st_size,
                read_s=loaded,
                soil=atlas_plan.SITES[s],
            )
            yield x.sample
            del x
            row["rows"][s]["total_s"] = perf_counter() - t
            if i <= 3 or i % 8 == 0 or i == len(order):
                print(i, s, "total_s", round(perf_counter() - start[0], 2), "rss_MiB", proc.memory_info().rss >> 20)
                write(dest / "progress.json", dict(n=i, rows=row["rows"]))

    n = teacher50_data._moments(samples())
    row.update(
        norm=[[np.asarray(v).tolist() for v in scale] for scale in n],
        points=len(order) * 876000,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        finished=jc.now(),
        **store.elapsed(start),
    )
    verify(spec.source(*names) == row["source"], "source changed")
    data.active(root)
    sig = store.seal(dest, row)
    check = spec.catalog(root, sig)[0]
    verify(jc.fingerprint(n) == jc.fingerprint(spec.norm(check)), "normalizer roundtrip")
    print("sealed", sig, row["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cpu", type=int, default=14)
    p.add_argument("--cache", type=Path, required=True)
    run(p.parse_args())
