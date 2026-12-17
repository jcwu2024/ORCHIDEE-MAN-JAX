"""Review root access and changes in nodal storage in an existing paired v6 sample."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .memory_swap import H, weights
from .paired_cost import pin
from .rain_timing import inspect_archive, only_second
from .water_interface import archive_manifest, archived_point


def zero_limit(stock, demand):
    """One-day NPP at zero GPP and its right limit, all other inputs fixed."""
    import numpy as np

    from .carbon_audit import FLOOR

    def net(debits):
        before = stock - debits
        return np.where(before < 0, FLOOR - before, 0.0).sum(1) - demand.sum(1)

    verify(stock.shape == demand.shape and stock.shape[1:] == (12,), "stock layout")
    verify((stock >= 0).all() and (demand >= 0).all(), "carbon sign")
    # Strictly positive GPP always has a nonzero cost budget. The limiting
    # tissue debit is the organ demand, approaching it from below.
    return net(demand.sum(1)[:, None] * np.eye(12)[7]), net(demand)


def panel_months(root, loaded):
    import numpy as np

    from .audit_v6 import EDGES
    from .carbon_audit import demand_parts

    site, row, c, z, d = loaded
    entry, roots, _, _ = inspect_archive(root, loaded)
    zero = d["GPP"] == 0
    both = (entry[:-1] == 0) & (entry[1:] == 0)
    stress_zero = d["humrel_daily"] == 0  # daily vegstress, not photosynthetic humrel
    verify(stress_zero.shape == zero.shape == both.shape, "daily layout")
    demand = demand_parts(z, c)
    at_zero, right = zero_limit(d["biomass"][:-1], demand)
    np.testing.assert_allclose(at_zero[zero], d["NPP"][zero], atol=1e-9, rtol=0)
    jump = np.where(zero, right - at_zero, 0)
    single = only_second(roots)
    (dz,) = [f for f in c["static_conditions"]["landpoint_static_leaves"] if f["name"] == "hydrol_dz_mm"]
    w = weights(z["landpoint_static"][dz["start"] : dz["stop"]])
    np.testing.assert_allclose(w.sum(), 2000.0, atol=1e-6, rtol=0)

    def state(key):
        (item,) = [f for f in c["state_leaves"] if f["key"] == H + "." + key]
        return z["state_trajectory"][:, item["start"] : item["stop"]].reshape(-1, *item["shape"])

    water = state("mc")[:, 0, :, 3] * w
    liquid = state("mcl")[:, 0, :, 3] * w
    uptake = state("us")[:, 0, 1, 3, :]
    verify(np.isfinite(water).all() and np.isfinite(liquid).all(), "archived soil")
    for m in range(1, 12):
        # No January entry masks: v6 stores a placeholder at day zero.
        lo, hi = EDGES[m : m + 2]
        wet = water[lo] - water[hi]
        access = roots[lo - 1] > 0
        supply = uptake[lo + 1 : hi + 1]
        np.testing.assert_array_equal(supply[:, ~access], 0.0)
        yield dict(
            site=site,
            year=row["year"],
            month=m + 1,
            days=hi - lo,
            zero_days=int(zero[lo:hi].sum()),
            both_fp=int((both & ~zero)[lo:hi].sum()),
            both_fn=int((~both & zero)[lo:hi].sum()),
            stress_fp=int((stress_zero & ~zero)[lo:hi].sum()),
            stress_fn=int((~stress_zero & zero)[lo:hi].sum()),
            npp=d["NPP"][lo:hi].sum(),
            right_change=jump[lo:hi].sum(),
            abs_change=abs(jump[lo:hi]).sum(),
            legacy_missed=int((single[lo - 1 : hi - 1] & (roots[lo - 1 : hi - 1, 1] != 1)).sum()),
            missed_entry=int(single[lo - 1] and roots[lo - 1, 1] != 1),
            gpp=d["GPP"][lo:hi].sum(),
            active=access.sum(),
            deep_active=access[9:].sum(),
            shallow=int(access.sum() == 1 and access[1]),
            storage=water[lo].sum(),
            deep_storage=water[lo, 9:].sum(),
            liquid=liquid[lo].sum(),
            deep_liquid=liquid[lo, 9:].sum(),
            depletion=wet.sum(),
            deep_depletion=wet[9:].sum(),
            upper_depletion=wet[:9].sum(),
            root_days=int((supply.sum(1) > 0).sum()),
            deep_days=int((supply[:, 9:].sum(1) > 0).sum()),
            any_upper=int((supply[:, :9] > 0).any()),
            any_deep=int((supply[:, 9:] > 0).any()),
        )


def run(args):
    proc = pin(args.cpu)
    import jax

    from .audit_v6 import write_csv

    start = time.perf_counter()
    manifest = archive_manifest(args.root, args.archive)
    rows = {
        (r["landpoint_id"], r["year"]): r
        for r in manifest["shards"]
        if r["spatial_split"] == r["temporal_split"] == "train"
    }
    records = []
    pairs = json.loads(args.pairs.read_bytes())["sources"]
    verify(len(pairs) == 138 and len({(x["site"], x["year"]) for x in pairs}) == 138, "fixed paired sample")
    for n, x in enumerate(pairs, 1):
        r = rows[x["site"], x["year"]]
        for k in ("shard_sha256", "typed_shard_sha256", "checkpoint_sha256"):
            verify(x[k] == r[k], k)
        loaded = archived_point(args.root, args.archive, manifest, r)
        records.extend(panel_months(args.root, loaded))
        if n % 40 == 0:
            print(n, round(time.perf_counter() - start, 2), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "months.csv", records)
    meta = dict(
        command=sys.argv,
        jax=jax.__version__,
        source=sha(Path(__file__).read_bytes()),
        pairs=sha(args.pairs.read_bytes()),
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(len(records), meta["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "pairs", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=4)
    run(p.parse_args())
