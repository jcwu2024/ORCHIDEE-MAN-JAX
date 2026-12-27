"""Reproduce first-day SWdown hashes on both platforms for the registered D9 sample.

The same DIM2 solar-angle interpolation as atlas_weather.py and
src_driver/readdim2.f90 forcing_read_interpol 1526–1550, 1620–1639.
This audit never feeds coefficients back to the teacher or the network.
"""

import hashlib
import io

import numpy as np

from . import atlas_plan as plan
from . import atlas_remote as remote
from . import compact_package as pkg
from .delivery_capture import verify

RETURN = "8e2295215c8311240a1116c467205fe0aa778fa021f989b45eccb6c72b6d8039"
TOL = 1e-10  # Absolute W/m² for the isolated host math comparison only.


def coefficients(s):
    from jax_orchidee.driver import domain as dm

    verify(s in remote.SITES, "registered platform control only")
    r = plan.ROWS[s]
    where = dict(lon_key=((float(r["longitude"]),),), lat_key=((float(r["latitude"]),),), split=12, dt_force=21600.0)
    return (
        np.asarray([dm._paper_model_step_solarang_terms_cached(model_tstep=t, **where) for t in range(48)])
        .reshape(48, 2)
        .T.copy()
    )


def replay(x, pair):
    verify(x.shape == (4,) and pair.shape == (2, 48) and x.dtype == pair.dtype == np.float64, "first-day dimensions")
    a, b = pair
    tmp = np.divide(np.repeat(x, 12) * a, b, out=np.zeros_like(b), where=b > 0)
    sw = np.where(tmp > 2000.0, 2000.0, tmp)
    return sw, hashlib.sha256(sw.tobytes()).hexdigest()


def compare(home, s, weather, w, years):
    linux = home / "remote/solar-01.npz"
    raw_file = linux.read_bytes()
    verify(hashlib.sha256(raw_file).hexdigest() == RETURN, "platform control digest")
    with np.load(io.BytesIO(raw_file), allow_pickle=False) as a:
        verify(tuple(a.files) == remote.SITES, "sample order")
        other = a[s]
    local = coefficients(s)
    verify(other.shape == local.shape and np.isfinite(other).all(), "solar coefficients")
    size = float(np.abs(local - other).max())
    unmatched, diffs = [], {}
    worst = 0.0
    raw = None
    for i, native in enumerate(years):
        annual = w["years"][i]
        y = 1961 + i
        verify(annual["year"] == native["year"] == y, "ordered years")
        a, b = (v["first_forcing"] for v in (annual, native))
        verify(set(a) == set(b), "forcing keys")
        changed = sorted(k for k in a if a[k] != b[k])
        if changed:
            diffs[str(y)] = changed
        if i % 5 == 0:
            end = str(y + 4)
            raw = pkg.read_npz(weather / ("raw-" + end + ".npz"), w["blocks"][end]["raw"])["SWdown"]
        x = raw[(i % 5) * 365]
        sw, u = replay(x, local)
        sw2, v = replay(x, other)
        worst = max(worst, float(np.abs(sw2 - sw).max()))
        if a["swdown"] != u or b["swdown"] != v:
            unmatched.append(y)
    ok = all(keys == ["swdown"] for keys in diffs.values()) and not unmatched and worst <= TOL and size <= 1e-13
    return dict(
        first_mismatch=diffs,
        solar=dict(
            pin=RETURN,
            years=len(years),
            unmatched=unmatched,
            max_coefficient_diff=size,
            max_swdown_W_m2=worst,
            tolerance=TOL,
        ),
        compatibility=("matched" if not diffs else "verified SWdown roundoff") if ok else "first-day hash mismatch",
    )


def compatible(a):
    return a["compatibility"] in ("matched", "verified SWdown roundoff")
