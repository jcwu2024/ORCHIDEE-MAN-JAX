"""NumPy-only reference for the three D19 changes to the objective. Not a training module."""

import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
SPEC = json.loads((P / "d19.json").read_text(encoding="utf-8"))
LOSS = SPEC["loss"]


def rho_z(z):
    z = np.asarray(z, dtype=np.float64)
    return z * z / (1.0 + np.hypot(1.0, z))


def exchange_slot(field, pred_post, teacher_post, swdown):
    """A single day. Both inputs are post-transition and have ALREADY been aligned."""
    if field not in ("supply", "qsurf"):
        raise ValueError("Only the two new slots")
    pred, truth, sw = (np.asarray(x, dtype=np.float64) for x in (pred_post, teacher_post, swdown))
    if not all(x.shape == (48,) and np.isfinite(x).all() for x in (pred, truth, sw)):
        raise ValueError("Need 48 finite half-hours")
    err = pred - truth
    scale = LOSS["base_scales"][field]
    scale_lit = LOSS["sigma_h_day" if field == "supply" else "sigma_q_day"]
    whole = rho_z(err / scale).mean()
    mask = sw[1:] > 0.0
    n = int(mask.sum())
    if n == 0:
        return whole
    light = rho_z(err[:-1][mask] / scale_lit).mean()
    alpha = LOSS["photo_fraction"]
    return (1 - alpha) * whole + alpha * light


def leaf_slot(first, pred_dawn, teacher_dawn):
    """Five annual terms. Compare annual means of entering LAI, one value per day."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (pred_dawn, teacher_dawn))
    if not all(a.shape == (5, 365) and np.isfinite(a).all() and (a >= 0).all() for a in (x, y)):
        raise ValueError("Need finite nonnegative daily LAI with shape [5,365]")
    sd = LOSS["sigma_log_lai_by_first_year"][str(first)]
    err = np.log1p(x.mean(axis=1)) - np.log1p(y.mean(axis=1))
    return rho_z(err / sd).mean()


def lr(step):
    if step not in range(1, 681):
        raise ValueError("One-based optimizer step")
    f = step / 17 if step <= 17 else 0.1 + 0.45 * (1 + np.cos(np.pi * (step - 17) / 663))
    return {k: f * v for k, v in SPEC["pilot"]["peak_lr"].items()}


def check():
    zero = np.zeros(48)
    sun = zero.copy()
    sun[1] = 10
    sun[47] = 1
    for field in ("supply", "qsurf"):
        scale = LOSS["base_scales"][field]
        single = scale * np.eye(48)
        full = (np.sqrt(2) - 1) / 48
        lit_scale = scale if field == "supply" else LOSS["sigma_q_day"]
        part = np.hypot(1, scale / lit_scale) - 1
        for i in (0, 1, 46, 47):
            # A lit receiving step 1 or 47 uses output 0 or 46.
            expected = 0.5 * full + (part / 4 if i in (0, 46) else 0)
            np.testing.assert_allclose(exchange_slot(field, single[i], zero, sun), expected)
            np.testing.assert_allclose(exchange_slot(field, single[i], zero, zero), full)
        np.testing.assert_equal(exchange_slot(field, zero, zero, sun), 0)
    a = np.zeros((5, 365))
    y = a.copy()
    y[1, :73] = 5
    for first in range(1961, 2011, 5):
        sd = LOSS["sigma_log_lai_by_first_year"][str(first)]
        expected = (np.hypot(1, np.log(2) / sd) - 1) / 5
        np.testing.assert_allclose(leaf_slot(first, y, a), expected)
        np.testing.assert_equal(leaf_slot(first, y, y), 0)
    rates = np.array([list(lr(i).values()) for i in range(1, 681)])
    np.testing.assert_allclose(rates.max(axis=0), [1e-5, 1e-4])
    np.testing.assert_allclose(rates[-1], [1e-6, 1e-5])
    assert (rates > 0).all() and (rates.argmax(axis=0) == 16).all()
    d = SPEC["network"]["correction_sizes"]
    assert sum((x + 1) * y for x, y in zip(d, d[1:])) == SPEC["network"]["n_new"]
    assert sum(LOSS["weights"]) == 1.0
    print("PASS: light/supply clocks, dark fallback, annual mean before log1p, 10 bins, 680 step rates, head size")


if __name__ == "__main__":
    check()
