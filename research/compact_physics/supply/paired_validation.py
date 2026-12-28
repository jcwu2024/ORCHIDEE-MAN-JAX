"""Full-period comparisons and 1995/96 controls. No teacher registration or new full-JAX run."""

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import phase_long as base
from .. import phase_pair, phase_reader
from ..readiness import windows
from . import match, observe, portable, stream


def reference(case):
    """Use the actual comparator on all annual packets before asking for a long allocation."""
    verify(
        case.years == 50 and case.site in portable.protocol.EIGHT and case.ref is not None, "eight paired origins only"
    )
    daily = []
    previous, stock = "-", 0.0
    checkpoints = 0
    for i, y in enumerate(store.YEARS):
        folder = case.paths["native"] / str(y)
        pin = case.ref["years"][str(y)]
        row, values, jan, end = pairs.native_year(folder, y, case.weather, pin, previous, stock)
        for key, n, digest in (("day1", 48, row["first_sha"]), ("final", 17520, row["final"])):
            phase_pair.profiles(pairs.checkpoint(folder, key, digest, 17520 * i + n, n - 1, row["njsc"]))
            checkpoints += 1
        if not i:
            phase_pair.profiles(
                pairs.checkpoint(folder, "step1", row["cold"]["first_half_hour_sha"], 1, 0, row["njsc"])
            )
            checkpoints += 1
        pairs.january(jan)
        daily.append(values)
        previous, stock = pin, values[-1, 6]
    full = np.concatenate(daily)
    r = case.read("physical")
    old = pkg.read_npz(case.paths["physical"] / "daily.npz", r["files"]["daily"])
    prior = match.audit.ten(full, match.cold.ledger(old, case.weather["seed_gC"]))
    verify(checkpoints == 101 and prior == case.read("pairs")["daily"], "old daily comparison not reproduced")
    return dict(
        checkpoints=checkpoints,
        days=len(full),
        first=1,
        last=876000,
        annual_pins=case.ref["years"],
        legacy=prior,
        zero_gpp=int(np.count_nonzero(full[:, 0] == 0)),
        negative_gpp=int(np.count_nonzero(full[:, 0] < 0)),
        stocks={str(y): full[365 * (y - 1960) - 1, 2:4].tolist() for y in (1994, 1995, 1996, 2010)},
    )


def inspect(data, m, site):
    case = portable.Packet(data, m, site)
    days, met = case.met()
    verify(days.met.shape == (18250, 48, 13) and (met["first"], met["last"]) == (1, 876000), "full drivers")
    np.testing.assert_array_equal(days.end_clock, 48 * np.arange(1, 18251))
    verify(
        days.new_year[35 * 365] and not days.new_year[35 * 365 - 1] and days.end_clock[35 * 365] == 613248,
        "1995/96 clock",
    )
    return dict(
        site=site, pins=case.pins, source=case.identity, usda=case.weather["njsc"], met=met, reference=reference(case)
    )


def strict(r):
    """Retain the original outcome. An independently checked daily fallback supplies no subdaily supervision."""
    pair = r["pair"]
    cross = r["cross"]
    verify(
        r["diagnostic"]
        and r["arm"] == "base"
        and not r["training_ready"]
        and not r["production"]
        and not r["reader"]["registered"]
        and not r["reader"]["strict_release"]
        and not pair["release"]
        and pair["full"]
        and pair["through"] == 2010
        and pair["daily"]["days"] == 18250
        and len(pair["annual"]) == 50
        and len(pair["phase_states"]) == 101
        and len(pair["growth"]["increment_delta"]) == 50
        and r["first_clock"] == 1
        and r["last_clock"] == 876000
        and r["signed"]["passed"]
        and r["reader"]["values"] == 1235 * 18250
        and r["reader"]["days"] == 18250
        and not r["control"]["bits_different"]
        and not r["runs"]["supply"]["unchanged"]["bits_different"]
        and (cross["first_clock"], cross["join"], cross["last_clock"]) == (595681, 613200, 630720),
        "incomplete annual checks",
    )
    compact = pair["selected"] == "compact"
    verify(
        pair["selected"] in ("compact", "full_jax")
        and compact == (pair["passed"] and not pair["phase_beyond"])
        and compact == (not pair["events"]),
        "wrong route",
    )
    if not compact:
        return "daily_reference_only"
    if cross["control"]["bits_different"] or cross["inundation_error"]:
        return "restart_failed"
    return "research_pair_passed"


def review(home, r, data):
    """Re-read 50 annual handoffs, 10 mother blocks, side fluxes, and both frozen D10 prefix views."""
    verify(r["control"] == stream.compare(home, r["runs"], 50), "control drift")
    labels = r["runs"]["labels"]
    side = r["runs"]["supply"]
    code = portable.codec(data)
    prefix = r["reader"]["prefix"]
    ex = code["unpack"](home / "prefix.npz", prefix["pin"])
    verify(set(prefix["fingerprints"]) == {"joint", "conditional"}, "D10 batch modes")
    for name, fp in prefix["fingerprints"].items():
        verify(code["fingerprint"](net.item(ex, name)) == fp, "D10 reread")
    seen = 0
    for end in store.ENDS:
        block = base.read(home / "labels", labels, "labels-" + str(end))
        verify(len(block) == 54, "mother block")
        for j in range(5):
            y = end - 4 + j
            key = str(y)
            for mode in ("plain", "labels", "supply"):
                base.restore(base.read(home / mode, r["runs"][mode], key), (y - 1960) * 17520)
            z = base.read(home / "supply", side, "flux-" + key)
            check = observe.side(z, {k: block[k][j * 365 : (j + 1) * 365] for k in ("clock", "transpir")})
            verify(
                check == side["observed"][key]["readback"]
                and check["first"] == seen + 1
                and check["last"] == seen + 17520,
                "side re-entry",
            )
            seen += 17520
    verify(seen == 876000 and r["outcome"] == strict(r), "changed annual outcome")


def integrate(data, m, site, home, r):
    import resource

    from . import remote

    t = stream.timer()
    remote.research(data, m, site, home, r)
    r.update(phase="annual handoff", release=False)
    case = portable.Packet(data, m, site)
    days, _ = case.met()
    start = case.start
    root = home / "labels"
    row = r["runs"]["labels"]
    ex, raw = phase_reader._read_targets(home, r, start, days, start["params"], 2010)
    r["handoff"] = windows.anchors(root, row, start, days, ex)
    del ex, raw
    t1 = stream.timer()
    r["cross"] = windows.cross(root, row, start, days)
    r["cross_time"] = store.elapsed(t1)
    r["outcome"] = strict(r)
    r["phase"] = "re-entry"
    review(home, r, data)
    r["verified_total"] = store.elapsed(t)
    r["verified_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    r["phase"] = "checked"
