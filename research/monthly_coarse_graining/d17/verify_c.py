"""Offline C-scale reconstruction from signed training summaries. No model runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import loss_review, loss_stats, plan, route, split
from .split import require, sha

TARGETS = "3f3a696a990090d3f5eb40c38a7208360d654c36b49e0a93e53fff29b36dc8e8"
COMPARISON = "3b1619b466c6e6c84f6ddebc008d34fef05ce6320ae0f24e9612d6c5c16377fe"


def pooled_scale(origin, annual):
    """An independent sum over within-window annual increments, with no lead centering."""
    require(annual.shape == (len(origin), 5, 4) and origin.shape == (len(origin), 2), "annual schema")
    sums = np.cumsum(annual[:, :, 2:], axis=1)
    np.testing.assert_allclose(sums, annual[:, :, :2] - origin[:, None, :], rtol=0, atol=5e-13)
    # Pin the direct definition as binary64. Also cross-check each component in a separate reduction.
    direct = (annual[:, :, :2] - origin[:, None, :]).reshape(-1, 2)
    sd = direct.std(axis=0, ddof=0)
    np.testing.assert_allclose(sd, [x.std() for x in sums.T], rtol=2e-13, atol=1e-14)
    require(np.all(np.isfinite(sd) & (sd > 0)), "degenerate stock scale")
    return sd


def rebuild(home):
    root = home / loss_review.BASE / "evidence" / ("loss-targets-" + loss_review.JOB)
    require(loss_review.digest(root / "targets.json") == TARGETS, "r14 targets")
    require(loss_review.digest(root / "comparison.json") == COMPARISON, "r14 comparison")
    # The old audit verifies the 5,350 window receipts, order, 4,815 joins and the frozen r12 controls.
    stats, baseline, _ = loss_review.check(home, False)
    require((stats["distinct_stations"], stats["support"], stats["years"]) == (535, 5350, 26750), "membership")
    require(not stats["unsupported"] and baseline["requested"] == baseline["effective"] == 64, "incomplete")
    require([v["name"] for v in stats["items"] if v["fallback"]] == ["swe"], "fallback")
    roots, years, controls, receipts = [], [], [], {}
    for i in range(4):
        for stem in (f"part-{i}", f"forward-{i}"):
            receipts[stem] = loss_review.digest(root / (stem + ".json"))
        with np.load(root / f"part-{i}.npz", allow_pickle=False) as z:
            roots.append(z["origin"])
            years.append(z["annual"])
        controls.extend(loss_stats.read_result(root, f"forward-{i}")["rows"])
    annual = np.concatenate(years)
    sc = pooled_scale(np.concatenate(roots), annual)
    a, b = np.array([[v[k] for v in stats["items"]] for k in ("A", "B")])
    np.testing.assert_array_equal(a, loss_stats.FIXED)
    np.testing.assert_allclose(b[-4:], annual.reshape(-1, 4).std(0), rtol=2e-13, atol=1e-14)
    c = b.copy()
    c[21:23] = sc
    require(np.flatnonzero(c != b).tolist() == [21, 22], "only the two stock scales change")
    config = dict(
        schema="D17-C-v1",
        job=loss_review.JOB,
        code=loss_review.REV,
        teacher=route.BIND,
        targets=TARGETS,
        split=split.PIN,
        release=loss_review.RELEASE,
        receipts=stats["receipts"],
        order=sha(route.encode(plan.population())),
        training=[535, 5350, 26750],
        years=[1961, 2010],
        statistic="population SD, ddof=0",
        stock="B(w,t)-B(w,0), pool t=1..5",
        annual="B(w,t)-B(w,t-1)",
        fallback={"swe": 1.0},
        penalty="pseudo-huber-1",
        groups=list(loss_stats.NAMES),
        weights=[0.2] * 5,
        items=[
            [key, unit, axis, float(value)] for (key, unit, axis, _), value in zip(loss_stats.ITEMS, c, strict=True)
        ],
    )
    # Daily/half-hour residuals are unavailable. Reuse exact per-variable values for unchanged denominators.
    table = {}
    for name, scale in zip("ABC", (a, b, c), strict=True):
        ref = int(name != "A")
        values = np.array([row["values"][ref] for row in controls])
        for j, row in enumerate(controls):
            base = np.asarray(row["origin"])
            pred = loss_stats.years(base, row["stock"])
            truth = loss_stats.years(base, row["truth"])
            residual = (pred - truth) / scale[-4:]
            terms = (np.hypot(1, residual) - 1).mean(0)
            np.testing.assert_allclose(terms[-2:], values[j, -2:], atol=1e-12, rtol=1e-12)
            if name != "C":
                np.testing.assert_allclose(terms[:2], values[j, -4:-2], atol=1e-12, rtol=1e-12)
            values[j, -4:] = terms
        groups = np.column_stack([values[:, lo:hi].mean(1) for lo, hi in loss_stats.SLICES])
        if name != "C":
            np.testing.assert_allclose(groups, [r["groups"][ref] for r in controls], rtol=0, atol=1e-12)
            np.testing.assert_allclose(groups.mean(0), baseline[name]["groups"], rtol=0, atol=1e-12)
        mean = groups.mean(0)
        table[name] = dict(
            mean_loss=mean.tolist(), share_percent=(100 * mean / mean.sum()).tolist(), total=float(mean.mean())
        )
    return config, dict(
        groups=table,
        panel=[baseline["sites"], len(controls)],
        comparison=COMPARISON,
        signed_files=receipts,
        join_max=stats["max_join"],
        updates=0,
    )


def audit(home):
    from . import c_config

    config, result = rebuild(home)
    # Tolerate only summation roundoff across NumPy platforms. Runtime consumes the exact frozen values.
    expected = c_config.contract()
    for row, frozen in zip(config["items"], expected["items"], strict=True):
        np.testing.assert_allclose(row[3], frozen[3], atol=0, rtol=2e-13)
        row[3] = frozen[3]
    require(config == expected, "frozen scales or training provenance changed")
    c_config.verify_training(route.read(home / "routes", "train", loss_review.RELEASE), loss_review.RELEASE)
    return dict(**result, contract=expected, sha256=c_config.PIN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    print(json.dumps(audit(parser.parse_args().home), indent=2, allow_nan=False))
