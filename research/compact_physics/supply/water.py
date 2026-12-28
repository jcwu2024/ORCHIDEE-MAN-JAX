"""Numerical checks on recorded quantities. These functions never update a model state."""

import io

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

EPS = 1e-8


def peak(delta):
    return float(np.max(np.abs(delta)))


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def allocation(actual, us, h, area):
    """Source-order readback only. HYDROL tile 4, one participating PFT, kg m-2 per step."""
    n = len(actual)
    verify(actual.shape == h.shape == area.shape == (n,) and us.shape == (n, 11), "uptake shape")
    verify(all(x.dtype == np.float64 and np.isfinite(x).all() for x in (actual, us, h, area)), "uptake precision")
    verify(np.all((area >= 0) & (area <= 1)), "invalid area")
    use = (h > EPS) & (area > EPS)
    q = np.zeros_like(us)
    q[use] = actual[use, None] * (us[use] / h[use, None]) / area[use, None]
    return q


def partition(actual, sink, us, h, area, *, roots=None, outgoing=None, compact=False):
    """Check actual fluxes before studying deliberately incorrect proxies."""
    total = us.sum(1)
    verify(np.array_equal(area, np.ones_like(area)), "non-unit area outside this finite campaign")
    expected = allocation(actual, us, total if compact else h, area)
    verify(
        sink.shape == expected.shape and sink.dtype == expected.dtype and np.isfinite(sink).all(), "bad measured sink"
    )
    grid = sink.sum(1) * area
    residual = peak(grid - actual)
    layer = peak(sink - expected)
    verify(layer < 1e-12 and residual < 1e-12 and not sink[(total if compact else h) <= EPS].any(), "uptake ledger")
    r = dict(
        n=len(actual),
        nonzero=int(np.count_nonzero(actual)),
        disabled=int(np.sum(h <= EPS)),
        disabled_with_flow=int(np.count_nonzero(actual[h <= EPS])),
        gate_disagrees=int(np.sum((total > EPS) != (h > EPS))),
        max_supply_gap=peak(total - h),
        exact_count=int(np.sum(np.ascontiguousarray(sink).view("u8") == np.ascontiguousarray(expected).view("u8"))),
        values=int(sink.size),
        layer_residual=layer,
        grid_residual=residual,
        transpir_mm=float(actual.sum()),
        area_range=[float(area.min()), float(area.max())],
        layers_mm=(area[:, None] * sink).sum(0).tolist(),
    )
    for key, trial in (("root_proxy", roots), ("wrong_time", outgoing)):
        if trial is not None:
            guess = allocation(actual, trial, trial.sum(1), area)
            gap = np.max(abs(guess - sink), axis=1)
            r[key] = dict(
                above_1e_minus_8=int(np.sum(gap > 1e-8)),
                peak_mm=float(gap.max()),
                lost_nonzero=int(np.sum((actual != 0) & ~guess.any(1))),
            )
    return r


def factors(actual, potential, beta, beta_pot, clock):
    verify(actual.shape == potential.shape == beta.shape == beta_pot.shape == clock.shape, "evaporation shape")
    verify(
        all(a.dtype == np.float64 and np.isfinite(a).all() for a in (actual, potential, beta, beta_pot)),
        "non-finite evaporation",
    )
    err = peak(actual * beta_pot - potential * beta)
    verify(err < 1e-12, "different ENERBIL factors")
    special = (potential < 0) | ((actual == 0) & (potential != 0))
    return dict(
        max_product_error=err,
        negative=int(np.sum(potential < 0)),
        different=int(np.sum(potential != actual)),
        potential_mm=float(potential.sum()),
        actual_mm=float(actual.sum()),
        negative_examples=[
            dict(clock=int(clock[i]), mm=float(potential[i])) for i in np.flatnonzero(potential < 0)[:6]
        ],
        distinct_at_zero=int(np.sum((actual == 0) & (potential != 0))),
        examples=[
            dict(clock=int(clock[i]), transpir=float(actual[i]), transpot=float(potential[i]))
            for i in np.flatnonzero(special)[:6]
        ],
    )


def round_trip(fields):
    f = io.BytesIO()
    np.savez_compressed(f, **fields)
    size = f.tell()
    f.seek(0)
    with np.load(f, allow_pickle=False) as loaded:
        verify(
            len(loaded.files) == len(fields) and all(same(v, loaded[k]) for k, v in fields.items()),
            "changed diagnostic bytes",
        )
    return dict(raw=sum(v.nbytes for v in fields.values()), compressed=size, fields=list(fields))
