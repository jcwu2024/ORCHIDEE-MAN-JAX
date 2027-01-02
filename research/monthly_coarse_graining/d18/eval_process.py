"""Pool daily moments across blocks without mistaking level differences for temporal agreement."""

import numpy as np

from ..d17 import route
from ..d17.split import require
from . import metrics as M
from .summarize import SOIL, unit

PROFILE = {**{key: [i] for i, key in enumerate(M.SCALAR)}, **SOIL}
VARIABLES = {**PROFILE, **{key: [i] for i, key in enumerate(M.COLUMNS) if i >= len(M.SCALAR)}}


def ratio(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 1e-16)[()]


def per_layer(data):
    """Return time-domain sums per station and layer. All station-years have 365 days."""
    require(data.ndim == 4 and data.shape[2:] == (len(M.COLUMNS), 8) and np.isfinite(data).all(), "moments")
    n, ref, m2r, se, ae, sse, m2p, cov = np.moveaxis(data, -1, 0)
    require(np.all(n == 1825) and np.all(m2r >= 0) and np.all(m2p >= 0), "daily count or dispersion")
    pred = ref + se / n
    count = n.sum(1)
    r = (n * ref).sum(1) / count
    p = (n * pred).sum(1) / count
    dr, dp = ref - r[:, None], pred - p[:, None]
    rs = (m2r + n * dr**2).sum(1)
    ps = (m2p + n * dp**2).sum(1)
    cross = (cov + n * dr * dp).sum(1)
    sse = sse.sum(1)
    se = se.sum(1)
    offset = se**2 / count
    np.testing.assert_allclose(rs + ps - 2 * cross + offset, sse, rtol=2e-9, atol=3e-7)
    return dict(n=count, ref=r, se=se, ae=ae.sum(1), sse=sse, offset=offset, ref_ss=rs, pred_ss=ps, cross=cross)


def across(layers, idx, by_site=False):
    """Keep the within-station denominator layer-specific, also when pooling the profile."""
    d = {key: x[:, idx] for key, x in layers.items()}
    axis = 1 if by_site else None
    n = d["n"].sum(axis)
    mean = (d["n"] * d["ref"]).sum(axis) / n
    spatial = (d["n"] * (d["ref"] - (mean[:, None] if by_site else mean)) ** 2).sum(axis)

    def total(key):
        return d[key].sum(axis)

    ss = total("ref_ss")
    sse = total("sse")
    delta = total("offset")
    pred = total("pred_ss")
    co = total("cross")
    numerator = np.maximum(0.0, sse - delta)
    result = dict(
        days_layers=n.astype(np.int64),
        teacher_mean=mean,
        model_mean=mean + total("se") / n,
        bias=total("se") / n,
        mae=total("ae") / n,
        rmse=np.sqrt(sse / n),
        R2=1 - ratio(sse, ss + spatial),
        within_skill=1 - ratio(sse, ss),
        temporal_reference_fraction=ratio(ss, ss + spatial),
        centered_R2=1 - ratio(numerator, ss),
        centered_r=ratio(co, np.where((ss > 1e-16) & (pred > 1e-16), np.sqrt(ss * pred), 0.0)),
        sd_ratio=np.sqrt(ratio(pred, ss)),
        offset_fraction=ratio(delta, sse),
        sse=sse,
        within_teacher_sst=ss,
    )
    if not by_site:
        site_ref = d["ref_ss"].sum(1)
        site_error = d["sse"].sum(1)
        result.update(
            variable_sites=int((site_ref > 1e-16).sum()),
            beats_local_mean=int(((site_error < site_ref) & (site_ref > 1e-16)).sum()),
            tracks_after_centering=int(((site_error - d["offset"].sum(1) < site_ref) & (site_ref > 1e-16)).sum()),
            median_site_mae=float(np.median(d["ae"].sum(1) / d["n"].sum(1))),
        )
    return result


def profile_rows(data, sites, identity, detail=False):
    layers = per_layer(data)
    panel, stations = [], []
    for key, ix in VARIABLES.items():
        cols = dict(**identity, variable=key, unit=unit(key, "d"))
        panel.append(dict(**cols, sites=len(sites), **across(layers, ix)))
        if detail and key in PROFILE:
            local = across(layers, ix, True)
            for i, site in enumerate(sites):
                stations.append(dict(**cols, site=site, **{k: v[i] for k, v in local.items()}))
    return panel, stations


def subset_rows(data, identity, late):
    """Fixed five-year intervals and the two post-hoc reference groups. No new forecast."""
    subsets = [(f"{y}-{y + 4}", "all", data[:, j : j + 1]) for j, y in enumerate(route.YEARS)]
    subsets.append(("1996-2010", "all", data[:, 7:]))
    if late.any() and not late.all():
        subsets.extend([("1961-2010", "low_stock_then_growth", data[late]), ("1961-2010", "other", data[~late])])
    for period, profile, x in subsets:
        layers = per_layer(x)
        for key, ix in PROFILE.items():
            yield dict(
                **identity,
                period=period,
                profile=profile,
                variable=key,
                unit=unit(key, "d"),
                sites=len(x),
                **across(layers, ix),
            )


def compare(group, rows):
    index = {(r["epoch"], r["site"], r["variable"]): r for r in rows if r["group"] == group}
    matched = sorted({k[1] for k in index if k[0] == 2} & {k[1] for k in index if k[0] == 3})
    for key in PROFILE:
        x, y = ([index[(e, s, key)] for s in matched] for e in (2, 3))
        d = np.array([b["mae"] - a["mae"] for a, b in zip(x, y, strict=True)])
        yield dict(
            group=group,
            variable=key,
            unit=unit(key, "d"),
            sites=len(matched),
            e2=np.mean([r["mae"] for r in x]),
            e3=np.mean([r["mae"] for r in y]),
            delta=d.mean(),
            median_change=np.median(d),
            better=int((d < 0).sum()),
            worse=int((d > 0).sum()),
            tied=int((d == 0).sum()),
        )
