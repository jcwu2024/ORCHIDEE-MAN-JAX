"""Read-only diagnostics for the first D16 prototype (00e62640).

These are pointwise necessary conditions given an exact entering state and
matched target fluxes. They must not be interpreted as a trained error bound.
"""

import io
import json
import sys
import zipfile

import numpy as np

from .windows import SAMPLE, Reader


def evidence(loader, station, first):
    blobs, _, header, _ = loader.records(station, first)

    def read(which):
        with np.load(io.BytesIO(blobs[which]), allow_pickle=False) as f:
            return dict(f)

    initial, y, weather = read("origin"), read("labels"), read("weather")
    dz = initial["site.water.dz"]
    dh = (dz + np.r_[dz[1:], 0.0]) / 2
    zz = initial["site.water.zz"]
    # Pinned to the two training fixtures and jax_orchidee/sechiba/hydrol.py.
    low, high, wilt, field = {2: (0.057, 0.41, 0.057, 0.071), 4: (0.067, 0.45, 0.1039, 0.2402)}[header["link"]["njsc"]]
    entry = initial if first == 1961 else read("restart")
    stock = entry["column.fast.soil.store"].item()
    if stock < 0:
        raise ValueError("negative entry invalidates the signed-store argument")
    old = np.r_[stock, y["store"][:-1]][:, None]
    # Check the sign convention independently from the given fluxes using
    # the closed form of the old + intercepted - wet upper-clipped sum.
    capacity = 0.1 * y["lai"][:, None] * y["veget"][:, None]
    rain = weather["precip_rain"]
    raw = old + np.cumsum(0.7 * y["veget"][:, None] * rain - y["wet"], axis=1)
    observed = raw - np.maximum(0, np.maximum.accumulate(raw - capacity, axis=1))
    residual = np.max(np.abs(observed[:, -1] - y["store"]))
    np.testing.assert_allclose(residual, 0, atol=1e-10, rtol=0)
    et = y["bare"] + y["transpir"]
    excluded = np.abs(y["transpir"]) - np.abs(et) * y["veget"][:, None] * y["humrel"]

    # Bounds on the first interval's possible volume. Even allow the entire
    # day's runoff and drainage to occur in that one interval. A negative
    # entering canopy cannot supply positive water by evaporating its debt.
    mc = y["moisture"][:-1]
    total = mc @ dh
    streams = np.stack([y[k][1:, 0] for k in ("wet", "bare", "transpir")], axis=1)
    upper = total + rain[1:, 0] + np.maximum(old[1:, 0], 0) + np.maximum(-streams, 0).sum(1)
    lower = total - np.maximum(streams, 0).sum(1) - y["ledger.runoff"][1:] - y["ledger.drainage"][1:]
    depth = dh.sum()
    speed = 1.0 / (1.0 + zz / 120.0)
    anomaly = (mc - total[:, None] / depth) * (1.0 - 0.12 * speed / 48)
    radius = (high - low) * speed / 48
    top = np.clip(upper[:, None] / depth + anomaly + radius, low, high)
    bottom = np.clip(lower[:, None] / depth + anomaly - radius, low, high)
    # Bound the maximum proportional redistribution even with opposing
    # extrema in a single cell and the column integral.
    deficit = high * depth - bottom @ dh
    available = top @ dh - low * depth
    valid = (lower > low * depth) & (upper < high * depth) & (deficit > 0) & (available > 0)
    fill = (upper - bottom @ dh) / np.where(deficit > 0, deficit, 1.0)
    remove = (lower - low * depth) / np.where(available > 0, available, 1.0)
    hi = top + (high - top) * np.clip(fill, 0, 1)[:, None]
    lo = low + (bottom - low) * np.clip(remove, 0, 1)[:, None]

    def humidity(nodes):
        return np.clip(((3 * nodes[:, 0] + nodes[:, 1]) / 4 - wilt) / (field - wilt), 0, 1)

    target = y["shumdiag"][1:, 0, 0]
    outside = valid & ((target > humidity(hi) + 1e-6) | (target < humidity(lo) - 1e-6))
    counts = dict(
        days=int(y["store"].size),
        intervals=et.size,
        initial_store=stock,
        negative_store=int(np.sum(y["store"] < -1e-8)),
        canopy_reconstruction_mm=float(residual),
        transpiration_outside=int(np.sum(excluded > 1e-7)),
        shallow_bound_checked=int(valid.sum()),
        shallow_outside=int(outside.sum()),
    )
    return counts


if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as archive:
        src = Reader(archive)
        print(json.dumps({site: evidence(src, site, first) for site, first in SAMPLE}, indent=2))
