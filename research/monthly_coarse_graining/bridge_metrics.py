"""Time-aligned errors for the rooted network's three outputs and downstream carbon path."""

import numpy as np

from .delivery_capture import verify

GATE = 1e-8
PROFILE = ("shumdiag", "stempdiag")


def average(x, selected):
    return float(x[selected].mean()) if selected.any() else None


def moments(row, name, err):
    row[name + "_bias"] = float(err.mean())
    row[name + "_mae"] = float(np.abs(err).mean())
    row[name + "_rmse"] = float(np.sqrt(np.square(err).mean()))


def strata(h, sw):
    """Supply regions are diagnostic bins. No changes are made to C3 thresholds."""
    lit = sw > GATE
    return {
        "dark": ~lit,
        "dry": lit & (h <= GATE),
        "low": lit & (h > GATE) & (h < 0.3),
        "middle": lit & (h >= 0.3) & (h < 0.95),
        "high": lit & (h >= 0.95),
    }


def error_fields(z, pred):
    """Only fields with the same physical clock and units on both sides."""
    ref, actual = z["obs"], pred["obs"]
    err = {k: pred[k] - z[k] for k in ("humrel", "growth", "roots", "qsurf", "gpp")}
    err["qsurf"] *= 1e3  # kg/kg to g/kg
    for i, k in enumerate(("GPP", "NPP", "AGB", "BGB", "Rm", "Rg")):
        err[k] = actual[:, i] - ref[:, i]
    err["Ra"] = err["Rm"] + err["Rg"]
    return err


def shape_metrics(key, pred, err, *, delta):
    """The average layer MAE here is an unweighted diagnostic, not root water supply."""
    r = dict(**key, kind="change" if delta else "level")
    for field, values in err.items():
        if field != "gpp":
            moments(r, field, values)
    layers = [dict(**key, kind=r["kind"], layer=i + 1) for i in range(11)]
    for k in PROFILE:
        values = pred[k + ("_delta" if delta else "")]
        verify(values.shape == (len(err["GPP"]), 11, 3) and np.all(values[:, :, 1:] >= 0), "layer error moments")
        by_layer = values.mean(0) / 48
        for target, x in [(r, by_layer.mean(0)), *zip(layers, by_layer, strict=True)]:
            target.update({k + "_bias": float(x[0]), k + "_mae": float(x[1]), k + "_rmse": float(np.sqrt(x[2]))})
    for i, target in enumerate(layers):
        moments(target, "roots", err["roots"][:, i])
        target["switch_rate"] = None if delta else float(pred["profile_switch"][:, i].mean() / 48)
    return r, layers


def path_metrics(z, pred, sw, err):
    """Supply is the C3 inlet. Comparisons are pointwise, including within the day."""
    truth, hybrid = z["humrel"], pred["humrel"]
    lit = sw > GATE
    both = lit & (truth > GATE) & (hybrid > GATE)
    positive_days = (z["obs"][:, 0] > 0) & (pred["obs"][:, 0] > 0)
    positive_steps = (z["gpp"] > 0) & (pred["gpp"] > 0)
    roots_differ = np.any((pred["roots"] > 0) != (z["roots"] > 0), axis=1)
    active_diff = z["active"] != pred["active"]
    mismatch = (truth > GATE) != (hybrid > GATE)
    absolute = np.abs(err["GPP"])
    interval = np.abs(err["gpp"])
    verify(lit.any() and np.allclose(err["gpp"].sum(1), err["GPP"], atol=1e-12, rtol=1e-12), "GPP time alignment")

    def share(x, selected):
        denom = float(x.sum())
        return float(x[selected].sum() / denom) if denom > 0 else None

    return dict(
        day_count=len(absolute),
        light_steps=int(lit.sum()),
        both_wet_steps=int(both.sum()),
        light_switch_count=int(mismatch[lit].sum()),
        light_switch_rate=float(mismatch[lit].mean()),
        active_error_rate=float(active_diff[lit].mean()),
        same_active_day_rate=float((~active_diff.any(1)).mean()),
        both_wet_h_mae=average(abs(err["humrel"]), both),
        both_wet_h_bias=average(err["humrel"], both),
        both_wet_share=share(interval, both),
        switch_share=share(interval, mismatch & lit),
        both_active_share=share(interval, z["active"] & pred["active"]),
        both_photo_steps=int(positive_steps.sum()),
        both_photo_step_share=share(interval, positive_steps),
        both_photo_days=int(positive_days.sum()),
        both_photo_day_share=share(absolute, positive_days),
        photo_GPP_bias=average(err["GPP"], positive_days),
        photo_Ra_bias=average(err["Ra"], positive_days),
        root_support_miss=float(roots_differ.mean()),
        root_support_GPP_share=share(absolute, roots_differ),
        root_support_missing=float(((z["roots"] > 0) & (pred["roots"] == 0)).sum(1).mean()),
        root_support_extra=float(((z["roots"] == 0) & (pred["roots"] > 0)).sum(1).mean()),
        root_tv=float(0.5 * np.abs(err["roots"]).sum(1).mean()),
        photo_days_correlation=corr(err["GPP"][positive_days], (err["humrel"] * lit).sum(1)[positive_days]),
        profile_switch_rate=float(pred["profile_switch"].mean() / 48),
        physical_gpp=float(z["obs"][:, 0].mean()),
        predicted_gpp=float(pred["obs"][:, 0].mean()),
    )


def corr(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def by_period(key, z, pred, sw, err):
    """Partition the signed and absolute half-hour error, before any temporal cancellation."""
    h = z["humrel"]
    n = len(sw)
    lit = sw > GATE
    both = lit & (h > GATE) & (pred["humrel"] > GATE)
    total = abs(err["gpp"]).sum()
    periods = strata(h, sw)
    # Split source-clock quarters without calling UTC noon local solar noon.
    bins = np.broadcast_to(np.arange(48) // 12, h.shape)
    clock = {f"lit_{i * 12 + 1:02d}_{i * 12 + 12:02d}": lit & (bins == i) for i in range(4)}
    joint = {
        "both_wet": both,
        "only_teacher": lit & (h > GATE) & ~both,
        "only_hybrid": lit & (pred["humrel"] > GATE) & ~both,
        "neither": lit & (h <= GATE) & (pred["humrel"] <= GATE),
    }
    all_rows = []
    for kind, groups in [("supply", periods), ("clock", clock), ("joint", joint)]:
        valid = np.ones_like(lit) if kind == "supply" else lit
        np.testing.assert_array_equal(sum(mask.astype(int) for mask in groups.values()), valid)
        for name, mask in groups.items():
            g = err["gpp"][mask]
            all_rows.append(
                dict(
                    **key,
                    kind=kind,
                    group=name,
                    steps=int(mask.sum()),
                    h_bias=average(err["humrel"], mask),
                    h_mae=average(abs(err["humrel"]), mask),
                    q_bias=average(err["qsurf"], mask),
                    q_mae=average(abs(err["qsurf"]), mask),
                    GPP_bias_per_day=float(g.sum() / n),
                    abs_steps_per_day=float(abs(g).sum() / n),
                    physical_gpp_per_day=float(z["gpp"][mask].sum() / n),
                    error_share=float(abs(g).sum() / total) if total > 0 else None,
                )
            )
    return all_rows


def response(key, z, pred, sw, base):
    """Difference within each model first. Changes may be small even if levels are inaccurate."""
    ref0, y0 = base
    light = sw > GATE
    report = dict(key)
    for name, a, b in [
        ("supply", (z["humrel"] - ref0["humrel"])[light], (pred["humrel"] - y0["humrel"])[light]),
        ("qsurf", 1000 * (z["qsurf"] - ref0["qsurf"])[light], 1000 * (pred["qsurf"] - y0["qsurf"])[light]),
        ("GPP", z["obs"][:, 0] - ref0["obs"][:, 0], pred["obs"][:, 0] - y0["obs"][:, 0]),
        ("Ra", (z["obs"][:, 4:] - ref0["obs"][:, 4:]).sum(1), (pred["obs"][:, 4:] - y0["obs"][:, 4:]).sum(1)),
        ("AGB", z["obs"][364::365, 2] - ref0["obs"][364::365, 2], pred["obs"][364::365, 2] - y0["obs"][364::365, 2]),
        ("BGB", z["obs"][364::365, 3] - ref0["obs"][364::365, 3], pred["obs"][364::365, 3] - y0["obs"][364::365, 3]),
    ]:
        for suffix, x in [("physical", a), ("predicted", b), ("error", b - a)]:
            report[name + "_" + suffix] = float(np.mean(x))
            report[name + "_" + suffix + "_abs"] = float(np.abs(x).mean())
    return report
