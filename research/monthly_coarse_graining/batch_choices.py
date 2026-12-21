"""Contrast complete three-way decisions and signed 2010 biomass errors on common sites."""

from collections import defaultdict
from math import fsum, isclose, isfinite

from . import batch_compare as compare
from . import response_choices as choices
from .delivery_capture import verify


def model(row):
    return tuple(row[k] for k in ("family", "task", "seed", "mode", "backend"))


def key_fields(key):
    family, task, seed, mode, backend = key
    return dict(
        experiment="A2" if mode == "more" else "A5",
        family=family,
        task=task,
        seed=seed,
        mode=mode,
        backend=backend,
        evidence="prior" if mode == "extended" and seed == 17 else "new",
    )


def groups(development):
    a, b = "163.0-101.0", "321.0-075.0"
    other = sorted(set(development) - {a, b})
    verify(len(set(development)) == len(development) == 7 and len(other) == 5, "changed development sites")
    return {"163": [a], "321": [b], "other5": other, "all7": sorted(development)}


def index(rows, development):
    """Each admitted site either has exactly one row per target or none, with a recorded cause."""
    valid = {}
    for r in rows["status"]:
        key = model(r), r["site"]
        if r["site"] not in development:
            verify(r["status"].startswith("physical_"), "changed physical availability")
            continue
        verify(r["status"] in ("ok", "model_failed") and key not in valid, "unknown or repeated site")
        valid[key] = r["status"] == "ok"
    records = defaultdict(dict)
    for row in rows["choices"]:
        k, s, y = model(row), row["site"], row["target"]
        verify(valid[k, s] and y in choices.ARMS and (s, y) not in records[k], "duplicated or unscored choice")
        for method in ("own", "shared"):
            selected = row[method]
            verify(selected in (*choices.ARMS, "tie"), "unknown choice")
            for phase in ("fit", "future"):
                delta = row[method + "_" + phase + "_delta"]
                verify(delta is None if selected == "tie" else isfinite(delta), "missing physical consequence")
        records[k][s, y] = row
    for (key, site), ok in valid.items():
        verify(all(((site, y) in records[key]) == ok for y in choices.ARMS), "missing decision")
    return records, valid


def group_counts(before, after, sites, targets, method):
    """Missing forecasts cannot fix a bad decision. Ties have no physical follow-through."""
    planned = [(s, t) for s in sites for t in targets]
    shared = [k for k in planned if k in before and k in after]
    left, right = (sum(k in rows for k in planned) for rows in (before, after))
    result = dict(
        planned=len(planned),
        before_n=left,
        after_n=right,
        common=len(shared),
        lost=left - len(shared),
        gained=right - len(shared),
    )
    for side, rows in (("before", before), ("after", after)):
        selected = [rows[k] for k in shared if rows[k][method] != "tie"]
        result.update(
            {
                side + "_ties": len(shared) - len(selected),
                side + "_correct": sum(r[method] == r["target"] for r in selected),
                side + "_stay": sum(r[method] == "base" for r in selected),
                side + "_wrong_move": sum(r[method] not in ("base", r["target"]) for r in selected),
            }
        )
        for phase in ("fit", "future"):
            delta = [r[f"{method}_{phase}_delta"] for r in selected]
            result.update(
                {
                    side + "_" + phase + "_better": sum(v < -choices.TOL for v in delta),
                    side + "_" + phase + "_worse": sum(v > choices.TOL for v in delta),
                    side + "_" + phase + "_same": sum(abs(v) <= choices.TOL for v in delta),
                }
            )
    unique = [k for k in shared if "tie" not in (before[k][method], after[k][method])]
    result["unique_both"] = len(unique)
    result["corrected"] = sum(before[k][method] != k[1] and after[k][method] == k[1] for k in unique)
    result["regressed"] = sum(before[k][method] == k[1] and after[k][method] != k[1] for k in unique)
    for phase in ("fit", "future"):
        field = method + "_" + phase + "_delta"
        delta = [after[k][field] - before[k][field] for k in unique]
        result[phase + "_improved"] = sum(v < -choices.TOL for v in delta)
        result[phase + "_degraded"] = sum(v > choices.TOL for v in delta)
    return result


def decision_rows(rows, development):
    by_model, valid = index(rows, development)
    bands = groups(development)
    keys = compare.model_grid()
    verify(set(valid) == {(k, s) for k in keys for s in development}, "unpaired decision model")
    result = []
    for k in sorted(keys):
        if k[3] == "short":
            continue
        left = by_model[(*k[:3], "short", k[4])]
        for band, sites in bands.items():
            for truth, targets in (("base", ("base",)), ("changed", choices.ARMS[1:])):
                for method in ("own", "shared"):
                    result.append(
                        dict(
                            **key_fields(k),
                            band=band,
                            truth=truth,
                            method=method,
                            **group_counts(left, by_model[k], sites, targets, method),
                        )
                    )
    return result


def stock_rows(rows):
    """The absolute error of a seed is computed before averaging over seeds."""
    values = {}
    for r in rows["endpoints"]:
        if r["role"] == "main" and r["status"] == "ok":
            k = model(r), r["site"]
            verify(k not in values, "duplicate final stock")
            values[k] = r
    result = []
    for r in rows["sites"]:
        if r["metric"] not in ("AGB", "BGB"):
            continue
        seeds = (r["seed"],) if r["aggregation"] == "seed" else compare.SEEDS
        signed = {}
        for side, mode in (("before", "short"), ("after", r["candidate_mode"])):
            keys = [((r["family"], r["task"], s, mode, r["backend"]), r["site"]) for s in seeds]
            complete = all(k in values for k in keys)
            errors = [values[k][r["metric"] + "_error"] for k in keys if k in values]
            verify(
                (r[side] is not None and isclose(r[side], fsum(map(abs, errors)) / len(keys), abs_tol=1e-12))
                if complete
                else r[side] is None,
                "inconsistent absolute biomass error",
            )
            signed[side + "_bias"] = fsum(errors) / len(keys) if complete else None
        a, b = signed.values()
        result.append(dict(**r, **signed, bias_change=b - a if a is not None and b is not None else None))
    return result
