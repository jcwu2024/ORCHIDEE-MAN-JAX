"""D19 frozen endpoint selection. E0 is always the unmodified, signed D18-02 endpoint."""

import numpy as np

from ..d17 import split
from ..d17.split import require
from . import spec

KEYS = ("stock", "end", "rolling5", "late15")
HOLD = spec.SPEC["selection"]


def inventory(x):
    """Year-end living biomass in Mg dry matter per hectare. Pre-establishment stock is zero."""
    x = np.asarray(x, dtype=float)
    require(x.shape == (50, 2) and np.isfinite(x).all(), "annual stock array")
    full = np.vstack((np.zeros((1, 2)), x))
    return (x, x[-1:], full[5:] - full[:-5], x[-1:] - x[34:35])


def paired(ref, test):
    """Never omit unsuccessful sites from eligibility. Comparisons of failed runs are descriptive only."""
    expected = set(split.groups()["validation"])
    require(
        set(ref["rows"]) == set(test["rows"]) == expected and ref["strict"] == len(expected) == 67,
        "wrong validation group",
    )
    ids = sorted(k for k, r in test["rows"].items() if r["passed"])
    strict = sorted(k for k in ids if test["rows"][k]["strict"])
    require(test["count"] == 67 and len(ids) == test["passed"] and len(strict) == test["strict"], "success count")
    out = dict(
        passed=len(ids),
        strict=len(strict),
        lost=sorted(expected - set(ids)),
        non_strict=sorted(set(ids) - set(strict)),
        eligible=len(strict) == 67,
        score=test["score"],
    )
    if not ids:
        return out

    def select(mask):
        return [s for s, use in zip(ids, mask, strict=True) if use]

    def category(a, b):
        return dict(before=select(a), now=select(b), new=select(b & ~a), resolved=select(a & ~b))

    def values(rows, key):
        return [np.stack(group) for group in zip(*(inventory(rows["rows"][s][key]) for s in ids), strict=True)]

    truth = values(test, "reference")
    for a, b in zip(truth, values(ref, "reference"), strict=True):
        np.testing.assert_array_equal(a, b)
    new = values(test, "predicted")
    old = values(ref, "predicted")
    summary = {}
    meanabs = []
    for metric, x, y, z in zip(KEYS, truth, new, old, strict=True):
        d = y - x
        a = np.abs(d).mean(1)
        b = np.abs(z - x).mean(1)
        meanabs.append(a)
        result = {"both_worse": select((a > b).all(1)), "both_improved": select((a < b).all(1))}
        for j, name in enumerate(("AGB", "BGB")):
            e = a[:, j]
            sse = float(np.square(d[:, :, j]).sum())
            sst = float(np.square(x[:, :, j] - x[:, :, j].mean()).sum())
            result[name] = dict(
                mae=float(e.mean()),
                baseline=float(b[:, j].mean()),
                delta=float((e - b[:, j]).mean()),
                bias=float(d[:, :, j].mean()),
                r2=1 - sse / sst if sst > 0 else None,
                p90=float(np.quantile(e, 0.9)),
                median=float(np.median(e)),
                worst=ids[int(e.argmax())],
                max=float(e.max()),
                improved=int((e < b[:, j]).sum()),
                worse=int((e > b[:, j]).sum()),
            )
        summary[metric] = result

    def severe(a):
        return (a[:, 0] >= 30) | (a[:, 1] >= 15)

    def stalled(a):
        return potential & (np.abs(a[:, 0, 0]) <= 1)

    potential = truth[-1][:, 0, 0] >= 10
    per = (
        (0.5 * meanabs[0] + 0.25 * meanabs[3]) / np.array([15.0, 7.5]) + 0.25 * meanabs[2] / np.array([10.0, 5.0])
    ).mean(1)
    np.testing.assert_allclose(per, [test["station_scores"][s] for s in ids], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(per.mean(), test["score"], rtol=1e-12, atol=1e-13)
    out.update(
        metrics=summary,
        potential=int(potential.sum()),
        severe=category(severe(np.abs(old[-1] - truth[-1])[:, 0]), severe(meanabs[-1])),
        stalled=category(stalled(old[-1]), stalled(new[-1])),
    )
    if out["eligible"]:
        dif = np.array([test["station_scores"][k] - ref["station_scores"][k] for k in ids])
        deletion = (dif.sum() - dif) / 66
        out.update(
            max_without_one=float(deletion.max()),
            omitted=ids[int(deletion.argmax())],
            all_without_one_lower=bool(np.all(deletion < 0)),
        )
        if ref.get("process"):
            require(test["process"].keys() == ref["process"].keys(), "inconsistent process monitoring")
            out["process"] = {}
            for k, r in ref["process"].items():
                v = test["process"][k]
                require(r["n"] == v["n"], "different process denominators")
                out["process"][k] = dict(
                    count=v["n"],
                    mae=v["mae"],
                    bias=v["bias"],
                    base_bias=r["bias"],
                    base_mae=r["mae"],
                    mae_delta=v["mae"] - r["mae"],
                )
    return out


def baseline(archive):
    r = paired(archive, archive)
    require(
        r["eligible"]
        and len(r["severe"]["now"]) == HOLD["baseline_severe"]
        and len(r["stalled"]["now"]) == HOLD["baseline_stalled"]
        and r["potential"] == 58,
        "baseline tails",
    )
    for k, v in HOLD["baseline"].items():
        np.testing.assert_allclose(archive["score"] if k == "score" else archive["metrics"][k], v, rtol=1e-13)
    return r


def choose(rounds):
    """Scores alone drive stopping. Review only that one winner after ranking."""
    require(1 <= len(rounds) <= 5 and rounds[0]["eligible"], "missing epoch zero")
    best = 0
    for epoch, r in enumerate(rounds[1:], 1):
        require(epoch - best <= 2, "continued after patience")
        if r["eligible"] and r["score"] < rounds[best]["score"]:
            best = epoch
    current = len(rounds) - 1
    stale = current - best
    stop = "patience" if stale >= 2 else "limit" if current == 4 else None
    result = dict(
        epoch=current,
        best=best,
        score=rounds[best]["score"],
        stale=stale,
        stop=stop,
        automatic_replacement=False,
        review="retain D18-02",
    )
    if best:
        winner = rounds[best]
        stats = winner["metrics"]
        growth = all(stats["late15"][key]["mae"] < stats["late15"][key]["baseline"] for key in ("AGB", "BGB"))
        stocks = all(stats["stock"][key]["mae"] <= stats["stock"][key]["baseline"] for key in ("AGB", "BGB"))
        robust = winner["all_without_one_lower"]
        ready = bool(growth and stocks and robust)
        result.update(
            growth_lower=growth,
            stocks_not_higher=stocks,
            robust=robust,
            validation_criteria=ready,
            new_tail=sorted(set(winner["severe"]["new"] + winner["stalled"]["new"])),
            process_mae_increased=sorted(k for k, v in winner.get("process", {}).items() if v["mae_delta"] > 0),
            review=(
                "process and tail review; separate training-station replay required"
                if ready
                else "retain both endpoints; no direct replacement"
            ),
        )
    return result
