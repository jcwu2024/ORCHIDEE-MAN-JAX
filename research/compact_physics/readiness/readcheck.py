"""Read the signed decisions through their public APIs. This does not run a model or register examples."""

import gc
from time import perf_counter, process_time

import numpy as np

from research.monthly_coarse_graining import large_check
from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, scope
from ..atlas import native
from . import registry, view, windows

CONTEXTS = {"D5": "", "D6": "expand_837c9fb5"}
FALLBACKS = ("221.0-087.0", "247.0-113.0", "273.0-101.0", "287.0-087.0", "239.0-115.0")


def refused(root, link, rows):
    """All out-of-view requests must fail before any station or label access."""
    rejected = 0
    for site, meta in rows.items():
        if meta["action"] == "compact_labels":
            continue
        for end in (1995, 2010):
            try:
                view.sample(root, link, site, last=end)
            except ValueError as e:
                verify(str(e) == "site has no qualified Compact labels", "unexpected refusal")
                rejected += 1
            else:
                raise ValueError("exposed " + site)
    return rejected


def read_one(args, site, meta):
    fingerprint = windows.codec()["fingerprint"]

    def signatures(x):
        return {kind: fingerprint(net.item(x, kind)) for kind in ("conditional", "joint")}

    def stamp():
        return perf_counter(), process_time()

    timings = {}
    start = stamp()
    early = view.sample(args.root, args.candidate, site, last=1995)
    timings["read_35"] = store.elapsed(start)
    np.testing.assert_array_equal(early.case.days.end_clock, 48 * np.arange(1, 12776))
    prefix = windows.prove_prefix(large_check.prefix(early, 2), args.cache)
    before = signatures(early)
    del early
    gc.collect()
    start = stamp()
    full = view.sample(args.root, args.candidate, site, last=2010)
    timings["read_50_and_verify"] = store.elapsed(start)
    np.testing.assert_array_equal(full.case.days.end_clock, 48 * np.arange(1, 18251))
    verify(
        prefix["fingerprints"] == signatures(large_check.prefix(full, 2))
        and before == signatures(large_check.prefix(full, 35)),
        "prefix changed",
    )
    after = signatures(full)
    verify(after["joint"] == meta["example_batch"], "changed joint input")
    verify(
        int(full.case.site.heat.njsc.item()) == int(meta["usda"])
        and int(full.case.column.clock) == 0
        and full.case.seed.shape == (21,)
        and not full.case.column.plant.carbon.any(),
        "cold case",
    )
    return dict(source=meta["diagnostic"], first_two=prefix, first_35=before, all_50=after, timings=timings)


def run(args, r):
    db, _ = registry.check_source(args, r)
    _, rows = view.routes(args.root, args.candidate)
    verify(CONTEXTS[args.case] == common.CAMPAIGN, "choose matching archive context")
    r.update(decision=args.candidate, codec=windows.PACK, interface=windows.FORGE, sites={})
    if args.case == "D5":
        r["refused"] = refused(args.root, args.candidate, rows)
        r["daily"] = {}
        for site in FALLBACKS:
            meta, daily = view.reference_days(args.root, args.candidate, site)
            verify(daily.shape == (18250, 10) and not meta["continuous_labels"], "wrong daily reference")
            r["daily"][site] = meta
    for site, meta in rows.items():
        if meta["action"] == "compact_labels" and (site in scope.D5) == (args.case == "D5"):
            room = native.budget()
            result = read_one(args, site, meta)
            r["sites"][site] = dict(room=room, **result)
            print(site, result["first_two"]["bytes"], result["all_50"]["joint"], flush=True)
            gc.collect()
    verify(r["sites"], "empty reader test")
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=CONTEXTS, candidate=True)
