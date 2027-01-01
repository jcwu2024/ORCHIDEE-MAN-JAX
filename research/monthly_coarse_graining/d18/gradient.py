"""FP64 norm and clip probes. Never convert a non-finite gradient to a usable update."""

import numpy as np

from ..d17.split import require, sha


def describe(vector):
    """Scaled sum of squares plus explicit non-finite counts, including overflow of the norm itself."""
    a = np.asarray(vector, dtype=np.float64).ravel()
    require(a.size > 0, "empty vector")
    valid = np.isfinite(a)
    v = a[valid]
    top = float(abs(v).max()) if v.size else None
    row = dict(
        n=a.size,
        finite=int(valid.sum()),
        nan=int(np.isnan(a).sum()),
        posinf=int(np.isposinf(a).sum()),
        neginf=int(np.isneginf(a).sum()),
        largest_finite=top,
        sha256=sha(a.tobytes()),
        norm=None,
        log10_norm=None,
    )
    if valid.all():
        if top == 0:
            row["norm"] = 0.0
        else:
            scaled = float(np.sqrt(np.square(a / top).sum()))
            row["log10_norm"] = float(np.log10(top) + np.log10(scaled))
            if top <= np.finfo(float).max / scaled:
                row["norm"] = top * scaled
        row["max_index"] = int(abs(a).argmax())
    return row


def clip(vector):
    g = np.asarray(vector, dtype=np.float64)
    require(g.size and np.isfinite(g).all(), "invalid vector")
    maximum = float(abs(g).max())
    if not maximum:
        return g.copy()
    q = g / maximum
    f = np.sqrt(np.square(q).sum())
    return q / f if maximum > 1 / f else g.copy()


def compare(a, b):
    """Compare vectors after a common scaling. The cosine requires two nonzero directions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(a.shape == b.shape, "incompatible gradients")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"finite": False}
    mx = max(np.abs(a).max(), np.abs(b).max())
    if mx == 0:
        return dict(finite=True, cosine=None, relative_l2=0.0)
    x, y = a / mx, b / mx
    n, m = np.linalg.norm(x), np.linalg.norm(y)
    return dict(
        finite=True,
        cosine=float((x / n) @ (y / m)) if n and m else None,
        relative_l2=float(np.linalg.norm(x - y) / max(n, m)),
    )
