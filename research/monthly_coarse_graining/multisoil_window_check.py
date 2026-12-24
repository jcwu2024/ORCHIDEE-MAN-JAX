"""Verify N-to-local cache selection and both training sample formats without fitting any model."""

import argparse
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from . import multisoil_archive as tree
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_dossier as ds
from . import multisoil_stage_cache as view
from . import teacher50_store as store
from .delivery_capture import sha, verify


def probe(root, archive, work, site):
    common.scope(site)
    tag = ds.stages(site)["cache"]
    batch = f"batch-{11 + ds.SITES.index(site):03}"
    verify(archive.name == "hybrid-multisoil-631620da", "new D5 archive required")
    pack, test = (tree.read(root / "storage" / f"{batch}-{act}.json") for act in ("pack", "verify"))
    verify(pack["pin"] == test["pin"] and pack["stage_bytes"] == test["stage_bytes"], "published archive")
    live = root / "sites" / site / tag
    record, receipt = common.verified(live, site, "cache")
    verify(len(record["arms"]) == 5 and "base" in record["arms"], "pilot design")
    samples = []
    for window, arms in ((1995, ["base"]), (2010, list(record["arms"]))):
        path = work / f"{site}-{window}"
        t = perf_counter()
        digest, meta = view.stage(archive / batch, pack["pin"], site, receipt, arms, window, path, 60)
        elapsed = perf_counter() - t
        names = {p.name for p in path.rglob("*") if p.is_file()}
        verify(names == view.selection(arms, window) | {"view.json"}, "unexpected files")
        checks = {}
        for arm in arms:
            t = perf_counter()
            ex, raw = view.load(path, site, arm, window, digest)
            readtime = perf_counter() - t
            ref, weather = cache.load(live, site, arm, last=window, pin=receipt)
            store.equal(raw, weather)
            result = cache.compare_batch(ex, ref)
            n = len(ex.obs)
            verify(n == (window - 1960) * 365, "window")
            require = record["arms"][arm]["checks"][str(window)]
            verify(all(result[k] == require[k] for k in ("conditional", "joint")), "sample shape")
            np.testing.assert_array_equal(ex.obs, ref.obs, strict=True)
            checks[arm] = dict(**result, days=n, raw=sum(a.size for a in raw.values()), read_s=readtime)
            del ex, ref, raw, weather
        samples.append(dict(**meta, view=digest, stage_s=elapsed, checks=checks))
        print(site, window, meta["files"], meta["bytes"], elapsed, sum(x["read_s"] for x in checks.values()))
    return dict(
        batch=batch,
        source={Path(p).name: sha(Path(p).read_bytes()) for p in (__file__, view.__file__, cache.__file__)},
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        views=samples,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "work", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--site", choices=ds.SITES, required=True)
    p.add_argument("--cpu", type=int, required=True)
    a = p.parse_args()
    proc = psutil.Process()
    proc.cpu_affinity([a.cpu])
    verify(not tree.checked(a.out).exists(), "new receipt required")
    report = probe(a.root, a.archive, a.work, a.site)
    report.update(cpu=a.cpu, peak_MiB=proc.memory_info().peak_wset / 2**20)
    tree.write(a.out, report)
    print(a.out.name, sha(a.out.read_bytes()), report["peak_MiB"])


if __name__ == "__main__":
    main()
