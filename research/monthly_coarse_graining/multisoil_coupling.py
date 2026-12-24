"""Stratify existing daily carbon gaps by water supply proxies and GPP cessation.

Use the original continuous paired runs only. All grouping is descriptive;
none of the categories determines admission or training selection.
"""

import io
import json

import numpy as np

from . import bridge_cold_audit as audit
from . import bridge_cold_run as cold
from . import multisoil_common as common
from . import multisoil_dossier as ds
from . import multisoil_physical as physical
from .delivery_capture import verify


def partition(reference, compact, light_water, roots):
    n = len(reference)
    verify(n > 0 and compact.shape == reference.shape == (n, 6), "six daily outputs")
    verify(np.isfinite(compact).all() and np.isfinite(reference).all(), "nonfinite carbon")
    for x, low, high in ((light_water, 0, 48), (roots, 1, 11)):
        verify(x.shape == (n,) and x.dtype.kind in "iu" and low <= x.min() <= x.max() <= high, "supply counter")
    dry = light_water == 0
    native_zero, approx_zero = reference[:, 0] == 0, compact[:, 0] == 0
    masks = {
        "supply": dict(no_interval=dry, one_layer=(~dry) & (roots == 1), multiple_layers=(~dry) & (roots > 1)),
        "gpp": dict(
            both_nonzero=~native_zero & ~approx_zero,
            only_compact_zero=~native_zero & approx_zero,
            only_native_zero=native_zero & ~approx_zero,
            both_zero=native_zero & approx_zero,
        ),
    }
    for group in masks.values():
        verify((sum(group.values()) == 1).all(), "incomplete partition")
    delta = compact - reference
    names = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
    rows = []
    for by, series in {"all": {"all": np.ones(n, dtype=bool)}, **masks}.items():
        for category, keep in series.items():
            row = dict(
                partition=by,
                group=category,
                days=int(keep.sum()),
                one_root_days=int(np.count_nonzero(roots[keep] == 1)),
                zero_disagreements=int(np.count_nonzero(native_zero[keep] != approx_zero[keep])),
            )
            for j, name in enumerate(names):
                v = delta[keep, j]
                if name in ("AGB", "BGB"):
                    row[name + "_daily_mae"] = float(abs(v).mean()) if len(v) else ""
                else:
                    row[name + "_gap"] = float(v.sum())
                    row[name + "_absolute_sum"] = float(abs(v).sum())
            rows.append(row)
    return rows


def daily_rows(folder, site, runs, pins):
    names = ds.stages(site)
    match = runs["pairs"]
    ds.links(match, pins, "native", "physical", "inputs")
    _, _, daily, _ = physical.load(folder / names["physical"], site, pins["input"], pin=pins["physical"])
    native = []
    for y in ds.YEARS:
        path = folder / names["native"] / str(y)
        digest = runs["native"]["years"][str(y)]
        packet = audit.checked(path / "year.json", digest)
        annual = json.loads(packet)
        verify(annual["year"] == y and annual["site"] == site, "native year")
        array = audit.checked(path / "days.npy", annual["daily"])
        native.append(np.load(io.BytesIO(array), allow_pickle=False))
    reference = np.concatenate(native)
    compact = cold.ledger(daily, runs["input"]["seed_gC"])
    verify(audit.ten(reference, compact) == match["daily"], "paired control changed")
    rows = partition(reference[:, :6], compact[:, :6], daily["ledger.water_available"], daily["ledger.active_roots"])
    verify(rows[0]["zero_disagreements"] == match["daily"]["zero_mismatch"], "daily zero count")
    return [dict(site=site, usda=common.SITES[site], **r) for r in rows]
