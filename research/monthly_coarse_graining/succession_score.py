"""D12 station-balanced endpoint scores. Positive gain denotes a reduction in absolute error."""

from itertools import pairwise
from math import fsum
from statistics import fmean, median

ARMS = ("m96", "intraday")
LONG = ("J", "F1", "F2", "F3")
STAGES = (*LONG, "S", "B")
CONTROL = "D9-007"
WATCH = "261.0-097.0"
ABSOLUTE = ("mae", "end_abs", "net5_mae", "late_net_abs")
SIGNED = ("bias", "end_bias", "net5_bias", "late_net_bias")
ERRORS = tuple(f"{key}_{stock}" for key in ABSOLUTE for stock in ("AGB", "BGB"))
FIELDS = ERRORS + tuple(f"{key}_{stock}" for key in SIGNED for stock in ("AGB", "BGB"))


def _errors(actual, estimated):
    # Loading the historical scorer imports the physical runtime. Defer until remote scoring.
    from . import forge_score

    return forge_score.errors(actual, estimated)


def _groups(names):
    """Each reference/mode gets its own denominator. Missing endpoints defer fixed sets."""
    pairs = []
    curves = []
    for arm in ARMS:
        curve = tuple(f"{arm}-{stage}" for stage in LONG)
        curves.extend(curve)
        pairs.extend(pairwise(curve))
        pairs.extend([(curve[1], curve[-1]), (arm + "-S", curve[1]), (arm + "-B", curve[1])])
        pairs.extend((CONTROL, name) for name in curve[1:])
        if set(curve) <= names:
            yield "curve-" + arm, curve
    for stage in STAGES:
        same = tuple(f"{arm}-{stage}" for arm in ARMS)
        pairs.append(same)
        if stage in LONG[1:] and {CONTROL, *same} <= names:
            yield "D11" if stage == "F1" else stage, (CONTROL, *same)
    for old, new in pairs:
        if {old, new} <= names:
            yield "pair", (old, new)
    if set(curves) <= names:
        yield "curve", tuple(curves)
        if CONTROL in names:
            yield "history", (CONTROL, *curves)
    yield "all", tuple(sorted(names))


def _change(sites, old, new, field):
    # Signed biases are reported separately. Improvement always means lower absolute error.
    gains = {s: old[s][field] - new[s][field] for s in sites}
    n = len(sites)
    total = fsum(gains.values()) if n else None
    mean = total / n if n else None
    # Sites are sorted by name, so equal maximum leave-one-out effects use the first site.
    dropped = {s: (gain - total) / (n - 1) for s, gain in gains.items()} if n > 1 else {}
    top = max(dropped, key=lambda s: abs(gains[s] - mean), default=None)
    watch = gains.get(WATCH)
    return dict(
        delta=-mean if n else None,
        median=-median(gains.values()) if n else None,
        improved=sum(v > 0 for v in gains.values()),
        tied=sum(v == 0 for v in gains.values()),
        worse=sum(v < 0 for v in gains.values()),
        top_site=top,
        top_gain=gains.get(top),
        total_gain=total,
        drop_top_delta=dropped.get(top),
        drop_min_delta=min(dropped.values(), default=None),
        drop_max_delta=max(dropped.values(), default=None),
        site261_gain=watch,
        share261=watch / total if watch is not None and total else None,
        drop261_delta=dropped.get(WATCH),
    )


def _summary(records):
    out = {}
    for field in FIELDS:
        x = [r[field] for r in records]
        out[field] = fmean(x) if x else None
        out["median_" + field] = median(x) if x else None
    return out


def _panel(panels, files, base, scope, names, values, success):
    sites = sorted(set.intersection(*(set(values[n]) for n in names)))
    pair = scope.startswith("pair")
    label = scope + "/" + "_to_".join(names) if pair or scope.startswith("own") else scope
    key = f"{label}/{base['reference']}/{base['mode']}"
    panels[key] = dict(**base, names=list(names), common=sites)
    meta = dict(**base, scope=scope, common=len(sites))
    if pair:
        meta.update(before=names[0], after=names[1])
    for name in names:
        record = dict(**meta, model=name, success=success[name], paired=len(values[name]))
        files["metrics"].append({**record, **_summary([values[name][s] for s in sites])})
    if pair:
        comparisons = [names]
    elif scope.removesuffix("-cross") in ("D11", "F2", "F3"):
        comparisons = [(names[0], names[1]), (names[0], names[2]), (names[1], names[2])]
    else:
        return
    for old, new in comparisons:
        for field in ERRORS:
            delta = _change(sites, values[old], values[new], field)
            files["changes"].append({**meta, "before": old, "after": new, "metric": field, **delta})


def tables(rows):
    """Score completed endpoints only. A failed forecast needs an explicit reason in both-mode data."""
    if not rows:
        raise ValueError("empty development roster")
    names = set(next(iter(rows.values()))["models"])
    if not names or any(set(r["models"]) != names for r in rows.values()):
        raise ValueError("incomplete development endpoints")
    panels = {}
    files = dict(metrics=[], changes=[], stations=[], failures=[])
    for mode in ("strict", "signed"):
        success = {}
        for name in sorted(names):
            success[name] = 0
            for site, row in rows.items():
                y = row["models"][name][mode]
                if "annual" in y:
                    success[name] += 1
                else:
                    files["failures"].append(
                        dict(site=site, mode=mode, model=name, reason=y["reason"], clock=y.get("first", ""))
                    )
        both = {s for s, r in rows.items() if "annual" in r["compact"] and "annual" in r["native"]}
        for ref in ("compact", "native"):
            base = dict(reference=ref, mode=mode, total=len(rows), refs=sum("annual" in r[ref] for r in rows.values()))
            values = {n: {} for n in sorted(names)}
            for s, r in sorted(rows.items()):
                for name, points in values.items():
                    y = r["models"][name][mode]
                    if "annual" in r[ref] and "annual" in y:
                        result = _errors(r[ref]["annual"], y["annual"])
                        points[s] = {k: result[k] for k in FIELDS}
                    files["stations"].append(
                        dict(
                            reference=ref,
                            mode=mode,
                            model=name,
                            site=s,
                            soil=r["soil"],
                            block=",".join(map(str, r["block"])),
                            both_refs=int(s in both),
                            success=int("annual" in y),
                            paired=int(s in points),
                            missing=r[ref].get("reason", ""),
                            rejection=y.get("reason", ""),
                            first_clock=y.get("first", ""),
                            negative_days=y.get("negative_days", ""),
                            **points.get(s, {}),
                        )
                    )
            cross = {name: {s: v for s, v in points.items() if s in both} for name, points in values.items()}
            for name in values:
                _panel(panels, files, base, "own", (name,), values, success)
                _panel(panels, files, {**base, "refs": len(both)}, "own-cross", (name,), cross, success)
            for scope, group in _groups(names):
                _panel(panels, files, base, scope, group, values, success)
                _panel(panels, files, {**base, "refs": len(both)}, scope + "-cross", group, cross, success)
    return panels, files
