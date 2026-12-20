"""Paired station statistics for the preregistered windows and training sizes."""

from collections import Counter, defaultdict

import numpy as np

from .compact_run import OBS
from .delivery_capture import verify

BACKENDS = ("strict", "signed")
MEASURES = ("A", "B", "D", "selection")
PRIMARY = ("first6", "middle18", "future24", "full")


def stats(values):
    if not values:
        return dict(n=0, mean=None, median=None, min=None, max=None, min_site=None, max_site=None)
    x = list(values.values())
    verify(np.isfinite(x).all(), "nonfinite comparison")
    return dict(
        n=len(x),
        mean=float(np.mean(x)),
        median=float(np.median(x)),
        min=min(x),
        max=max(x),
        min_site=min(values, key=values.get),
        max_site=max(values, key=values.get),
    )


def paired(before, after):
    """Explicit failure denominators and paired estimates on the intersection only."""
    common = [k for k in before if k in after]
    first = {k: float(before[k]) for k in common}
    second = {k: float(after[k]) for k in common}
    delta = {k: second[k] - first[k] for k in common}
    leave = {k: float(np.mean([v for s, v in delta.items() if s != k])) for k in common} if len(common) > 1 else {}
    a, b, d = map(stats, (first, second, delta))
    pct = 100 * d["mean"] / a["mean"] if a["mean"] else None
    return dict(
        available=[stats(before), stats(after)],
        lost=[k for k in before if k not in second],
        gained=[k for k in after if k not in first],
        n=len(common),
        before=a,
        after=b,
        delta=d,
        relative_pct=pct,
        improved=sum(x < 0 for x in delta.values()),
        worse=sum(x > 0 for x in delta.values()),
        tied=sum(x == 0 for x in delta.values()),
        leave_one_out=leave,
        unstable=any(np.sign(value) != np.sign(d["mean"]) for value in leave.values()),
        by_site={k: dict(before=first[k], after=second[k], delta=delta[k]) for k in common},
    )


def channels(before, after):
    return {
        name: paired({k: r[name] for k, r in before.items()}, {k: r[name] for k, r in after.items()}) for name in OBS
    }


def signals(a, b):
    """Use only teacher contrasts passing the original materiality threshold."""
    changes = []
    counts = Counter()
    for site, x in a.items():
        if site not in b:
            continue
        y = b[site]
        verify(x.keys() == y.keys(), "missing intervention")
        for arm in x:
            for name in OBS:
                left, right = x[arm][name], y[arm][name]
                verify(
                    all(left[k] == right[k] for k in ("physical", "threshold", "informative")),
                    "changed physical direction",
                )
                counts["possible"] += 1
                if not left["informative"]:
                    continue
                counts["eligible"] += 1
                counts["before"] += int(left["same_direction"])
                counts["after"] += int(right["same_direction"])
                if not left["same_direction"] or not right["same_direction"]:
                    changes.append(
                        dict(
                            site=site,
                            arm=arm,
                            variable=name,
                            physical=left["physical"],
                            before=left["predicted"],
                            after=right["predicted"],
                            kind="lost"
                            if left["same_direction"]
                            else "recovered"
                            if right["same_direction"]
                            else "both_wrong",
                        )
                    )
    return dict(**{k: counts[k] for k in ("possible", "eligible", "before", "after")}, errors=changes)


def development(left, right, backend):
    verify(left["roster"] == right["roster"] and list(left["sites"]) == list(right["sites"]), "validation cohort")
    rows = [
        {s: r[backend] for s, r in group["sites"].items() if r[backend]["status"] == "ok"} for group in (left, right)
    ]
    metrics = {
        k: paired(*[{s: r["B"] if k == "B" else r["score"][k] for s, r in g.items()} for g in rows]) for k in MEASURES
    }
    detail = {}
    for k, field in zip(("A", "B", "D"), ("trajectory", "trajectory", "response"), strict=True):

        def parts(score, k=k, field=field):
            data = score[field]
            if k == "B":
                return data["base"]
            return {v: float(np.mean([x[v] for x in data.values()])) for v in OBS}

        detail[k] = channels(*[{s: parts(r["score"]) for s, r in g.items()} for g in rows])
    directions = signals(*[{s: r["score"]["signals"] for s, r in g.items()} for g in rows])
    return dict(metrics=metrics, channels=detail, directions=directions)


def time_windows(left, right, backend, main, extra):
    verify(left["physical"] == right["physical"] and list(left["sites"]) == list(right["sites"]), "long references")
    for s in main + (extra,):
        x, y = left["sites"][s], right["sites"][s]
        verify(
            x["reference"] == y["reference"] and x["parameters"] == y["parameters"],
            "changed initial condition or label",
        )

    def take(group, selected):
        return {
            s: group["sites"][s]["backends"][backend]["periods"]
            for s in selected
            if group["sites"][s]["backends"][backend]["status"] == "ok"
        }

    tables = [take(g, main) for g in (left, right)]
    periods = {k: paired(*[{s: r[k]["T"] for s, r in group.items()} for group in tables]) for k in PRIMARY}
    components = channels(*[{s: r["future24"]["components"] for s, r in group.items()} for group in tables])
    annual = {
        str(i + 1963): paired(*[{s: r["annual"][i]["T"] for s, r in group.items()} for group in tables])
        for i in range(48)
    }
    end = {}
    for v in ("AGB", "BGB"):
        values = [{s: r["future24"]["stock_end_error"][v] for s, r in group.items()} for group in tables]
        end[v] = dict(signed=paired(*values), absolute=paired(*[{s: abs(x) for s, x in g.items()} for g in values]))
    additional = paired(*[{s: r["future24"]["T"] for s, r in take(group, (extra,)).items()} for group in (left, right)])
    return dict(periods=periods, channels=components, annual=annual, end=end, additional=additional)


def decision(development_metrics, future=None):
    metrics = development_metrics
    checks = dict(
        complete=metrics["D"]["n"] == 7,
        D_lower=metrics["D"]["n"] > 0 and metrics["D"]["delta"]["mean"] < 0,
        D_majority=metrics["D"]["improved"] >= 4,
    )
    for k in ("A", "B"):
        checks[k + "_protected"] = metrics[k]["n"] == 7 and metrics[k]["delta"]["mean"] <= 0
    unstable = metrics["D"]["unstable"]
    if future is not None:
        checks.update(
            T_complete=future["n"] == 8,
            T_lower=future["n"] > 0 and future["delta"]["mean"] < 0,
            T_majority=future["improved"] >= 5,
        )
        unstable = unstable or future["unstable"]
    return dict(checks=checks, eligible=all(checks.values()), unstable=unstable)


def compare(validation, long, first, second, main, extra, *, window):
    """Comparisons of density do not use future time scores as a selection criterion."""
    results = {}
    for backend in BACKENDS:
        dev = development(validation[first], validation[second], backend)
        has_long = first in long and second in long
        verify(not window or has_long, "missing registered long comparison")
        years = time_windows(long[first], long[second], backend, main, extra) if has_long else None
        decision_row = decision(dev["metrics"], years["periods"]["future24"] if window else None)
        results[backend] = dict(dev=dev, long=years, decision=decision_row)
    agreement = results["strict"]["decision"]["checks"] == results["signed"]["decision"]["checks"]
    return dict(reference=first, candidate=second, requires_time=window, backend_agreement=agreement, **results)


def costs(fit):
    """Measure the actual work including checked case loading and per-batch clipping."""
    epochs = defaultdict(list)
    kinds = defaultdict(list)
    for row in fit["history"]:
        epochs[row["epoch"]].extend(r["loss"] for r in row["examples"])
        kind = "+".join(map(str, sorted(r["years"] for r in row["examples"])))
        kinds[kind].append(row)
    by_batch = {}
    for kind, entries in kinds.items():
        norms = [row["norm"] for row in entries]
        by_batch[kind] = dict(
            n=len(norms),
            clipped=sum(x > 1 for x in norms),
            median_norm=float(np.median(norms)),
            max_norm=max(norms),
            mean_wall_s=float(np.mean([r["wall_s"] for r in entries])),
            cpu_s=sum(r["cpu_s"] for r in entries),
        )
    samples = [entry for row in fit["history"] for entry in row["examples"]]
    years = sum(entry["years"] for entry in samples)
    verify(years == fit["contract"]["total_years"], "wrong number of training years")
    return dict(
        cpu_s=fit["cpu_s"],
        wall_s=fit["wall_s"],
        peak_mib=fit["peak_mib"],
        steps=len(fit["history"]),
        examples=len(samples),
        years=years,
        by_batch=by_batch,
        parts_s={
            k: {part: sum(x[part][k] for x in samples) for part in ("loading", "execution", "transfer")}
            for k in ("cpu_s", "wall_s")
        },
        epoch_loss={str(k): float(np.mean(v)) for k, v in epochs.items()},
        max_live=None if fit["mode"] == "pre" else max(v["stats"][7] for v in samples),
    )
