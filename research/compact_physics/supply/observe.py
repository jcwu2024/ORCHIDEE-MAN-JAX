"""Optional, single-process trace of the unchanged phase_scan and its actual tile solve.

One interpreter per station. The observer attaches data to the auxiliary scan result
at trace time only. No field is re-injected into the physical carry or the 54 labels.
"""

from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from .. import phase_scan, transition
from . import water

SIDE = ("rootsink", "transpot", "area")


def tap(interval):
    def read(site, plant, inundation, carry, air, *, observe):
        verify(observe, "side channel without half-hour observation")
        fast, _ = carry
        model, hy = phase_scan.model, transition.hy
        exchange, tile = model.exchange_step, hy.hydrol_soil_tile_explicit_step
        row = dict(us_in=fast.soil.soil.us, roots_in=fast.soil.soil.roots)

        def before(*args):
            out = exchange(*args)
            _, x, e = out
            verify("transpot" not in row, "repeated exchange")
            row.update(transpot=e.transpot, beta=x.vbeta3, beta_pot=x.vbeta3pot, vevapp=e.vevapp)
            return out

        def solve(**kw):
            verify("rootsink" not in row and kw["soil_tile_index"] == 4 and kw["ok_freeze_cwrr"], "unexpected tile")
            row.update(
                rootsink=kw["rootsink"][0],
                area=kw["mask_soiltile"][0],
                ground=kw["precisol_ns_tile"][0],
                ae=kw["ae_ns_tile"][0],
            )
            return tile(**kw)

        with patch.object(model, "exchange_step", before), patch.object(hy, "hydrol_soil_tile_explicit_step", solve):
            nxt, (forcing, ledger, ice, stats, detail) = interval(site, plant, inundation, carry, air, observe=True)
        verify("transpot" in row and "rootsink" in row, "observation missing")
        row.update(
            us_out=detail["us"],
            roots_out=detail["roots"],
            total=detail["mc"],
            store_out=nxt[0].soil.store,
            runoff=ledger.runoff,
            drainage=ledger.drainage,
        )
        return nxt, (forcing, ledger, ice, stats, dict(**detail, supply=row))

    return read


def captured(site, state, params, *tail):
    """Choose exactly the cold step or the ordinary scan. Both return the same label schema."""
    with patch.object(phase_scan, "interval", tap(phase_scan.interval)):
        if len(tail) == 2:
            seed, day = tail
            result = phase_scan.advance(site, state, params, day, seed=seed, observe=True, labels=True)
        else:
            (days,) = tail
            result = phase_scan.integrate(site, state, params, days, observe=True, labels=True)
    end, (daily, stats, boundary, detail, first) = result
    return end, (daily, stats, boundary, detail["supply"], first)


def flat(x):
    return x.reshape((-1, *x.shape[2:]))


def audit(extra, labels, site, column, rain):
    """Independent inlet alignment and storage ledgers. Units kg/m² over each 1800 s."""
    n = len(labels["clock"])
    np.testing.assert_array_equal(site.heat.veget_max, [[0.0, 1.0]])
    np.testing.assert_array_equal(labels["clock"], int(column.clock) + 48 * np.arange(1, n + 1))
    verify(int(column.clock) % 17520 == 0 and n == 365, "not an annual observation")
    verify(
        all(a.shape[:2] == (n, 48) and a.dtype == np.float64 and np.isfinite(a).all() for a in extra.values()),
        "invalid half-hour series",
    )
    x = {k: flat(v) for k, v in extra.items()}
    soil = column.fast.soil
    # The source resets roots on 1 January after the cold year, never the previous uptake factors.
    np.testing.assert_array_equal(x["roots_in"][0], site.initial_roots if int(column.clock) else soil.soil.roots)
    np.testing.assert_array_equal(x["us_in"][0], soil.soil.us)
    for k in ("us", "roots"):
        np.testing.assert_array_equal(x[k + "_in"][1:], x[k + "_out"][:-1])
        np.testing.assert_array_equal(x[k + "_out"][47::48], labels[k])
    np.testing.assert_array_equal(x["total"][47::48], labels["moisture"])
    np.testing.assert_array_equal(x["store_out"][47::48], labels["store"])
    a, wet, bare, h = (flat(labels[k]) for k in ("transpir", "wet", "bare", "humrel"))
    clock = np.arange(int(column.clock) + 1, int(labels["clock"][-1]) + 1)
    report = water.partition(
        a, x["rootsink"], x["us_in"], h, x["area"], roots=x["roots_in"], outgoing=x["us_out"], compact=True
    )
    report["energy_factors"] = water.factors(a, x["transpot"], x["beta"], x["beta_pot"], clock)
    dz = site.water.dz
    w = (dz + np.r_[dz[1:], 0.0]) / 2.0
    delta = np.diff(x["total"], axis=0, prepend=soil.soil.mc[None]) @ w
    report["errors"] = {
        "column": water.peak(delta - x["ground"] + x["ae"] + x["rootsink"].sum(1) + x["runoff"] + x["drainage"]),
        "canopy": water.peak(np.diff(x["store_out"], prepend=soil.store) - flat(rain) + wet + x["ground"]),
        "evaporation": water.peak(x["vevapp"] - wet - a - bare),
        "daily_uptake": water.peak((x["rootsink"].sum(1) * x["area"] - a).reshape(n, 48).sum(1)),
    }
    verify(max(report["errors"].values()) < 1e-8, "independent water closure")
    return report


def side(fields, labels):
    verify(set(fields) == set(SIDE) and len(labels["clock"]) == len(fields["transpot"]), "side table")
    a = labels["transpir"]
    area = fields["area"]
    verify(
        a.shape == area.shape == fields["transpot"].shape == (len(a), 48)
        and fields["rootsink"].shape == (*a.shape, 11)
        and all(np.isfinite(v).all() and v.dtype == np.float64 for v in fields.values()),
        "side shape",
    )
    np.testing.assert_array_equal(area, 1.0)
    verify(water.peak(fields["rootsink"].sum(-1) * area - a) < 1e-12, "readback loss")
    return dict(
        first=int(labels["clock"][0]) - 47,
        last=int(labels["clock"][-1]),
        bytes=sum(x.nbytes for x in fields.values()),
        transpot_mm=float(fields["transpot"].sum()),
    )
