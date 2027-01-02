"""Train/validation biomass from the same fixed forecasts. Each completed site has equal weight."""

import numpy as np

from ..d17 import audit_epoch, growth_screen, plan
from ..d17.split import require
from .metrics import STOCK

FIELDS = {
    "stock": ("mae", "bias"),
    "final": ("end_abs", "end_bias"),
    "rolling5": ("net5_mae", "net5_bias"),
    "late15": ("late_net_abs", "late_net_bias"),
}


def series(x):
    """[station, forecast/reference, year, AGB/BGB] to four paired time series."""
    require(x.shape[1:] == (2, 50, 2) and len(x) > 0 and np.isfinite(x).all(), "incomplete annual series")
    z = np.pad(x, ((0, 0), (0, 0), (1, 0), (0, 0)))
    return dict(stock=x, final=x[:, :, -1:], rolling5=z[:, :, 5:] - z[:, :, :-5], late15=x[:, :, -1:] - x[:, :, 34:35])


def sites_table(identity, sites, x, history=None):
    records = []
    for s, (p, r) in zip(sites, x, strict=True):
        metrics = audit_epoch.station({"predicted": p, "reference": r})
        score = plan.station_score(metrics)
        if history is not None:
            expected = history["rows"][s]
            np.testing.assert_allclose(
                [metrics[k] for k in metrics], [expected["metrics"][k] for k in metrics], rtol=0, atol=2e-6
            )
            np.testing.assert_allclose(score, history["station_scores"][s], rtol=0, atol=2e-6)
        ref = r[-1] - r[34]
        pred = p[-1] - p[34]
        eligible = ref[0] >= 10
        rec = dict(
            **identity,
            site=s,
            score=score,
            **metrics,
            severe=int(metrics["late_net_abs_AGB"] >= 30 or metrics["late_net_abs_BGB"] >= 15),
            eligible=int(eligible),
            stalled=int(growth_screen.low_growth(ref[0], pred[0])),
            late_group=int(r[34, 0] < 10 and eligible),
        )
        for j, k in enumerate(STOCK):
            for name, value in (("pred", p), ("ref", r)):
                rec[f"{name}_1995_{k}"] = value[34, j]
                rec[f"{name}_2010_{k}"] = value[-1, j]
                rec[f"{name}_late15_{k}"] = value[-1, j] - value[34, j]
            np.testing.assert_allclose(
                p[34, j] - r[34, j] + metrics["late_net_bias_" + k], metrics["end_bias_" + k], atol=1e-10, rtol=1e-12
            )
        records.append(rec)
    return records


def stats(x):
    p, r = x[:, 0], x[:, 1]
    err = p - r
    absolute = np.abs(err)
    mae = absolute.mean(1)
    sst = float(np.square(r - r.mean()).sum())
    sse = float(np.square(err).sum())
    return dict(
        sites=len(p),
        points=r.size,
        reference=r.mean(),
        prediction=p.mean(),
        bias=err.mean(),
        mae=mae.mean(),
        rmse=np.sqrt(sse / r.size),
        R2=1 - sse / sst if sst > 1e-16 else None,
        site_median=np.median(mae),
        site_p90=np.quantile(mae, 0.9),
        site_max=mae.max(),
        sse=sse,
        sst=sst,
        under=int((err < 0).sum()),
        over=int((err > 0).sum()),
    )


def summary(identity, sites, x, rows):
    totals = []
    by_year = []
    for metric, v in series(x).items():
        for j, k in enumerate(STOCK):
            raw = v[:, :, :, j]
            scores = stats(raw)
            maek, biask = (name + "_" + k for name in FIELDS[metric])
            np.testing.assert_allclose(
                [scores["mae"], scores["bias"]],
                [np.mean([r[key] for r in rows]) for key in (maek, biask)],
                atol=1e-10,
                rtol=1e-12,
            )
            maes = np.array([r[maek] for r in rows])
            totals.append(dict(**identity, metric=metric, pool=k, **scores, worst_site=sites[int(maes.argmax())]))
            if metric in ("stock", "rolling5"):
                for t in range(raw.shape[2]):
                    by_year.append(
                        dict(
                            **identity,
                            metric=metric,
                            pool=k,
                            year=2011 - raw.shape[2] + t,
                            **stats(raw[:, :, t : t + 1]),
                        )
                    )
    return totals, by_year


def counts(rows):
    return dict(
        sites=len(rows),
        score=np.mean([r["score"] for r in rows]),
        **{label: sum(r[label] for r in rows) for label in ("severe", "eligible", "stalled", "late_group")},
    )


def compare(group, panels):
    """Keep each station in the comparison even when estimated growth is near zero."""
    a, b = ({r["site"]: r for r in rows} for rows in panels)
    shared = sorted(a.keys() & b.keys())
    require(shared, "no paired trajectory")
    detail = []
    changes = []
    keys = [("score", "both", "score")] + [
        (metric, k, fields[0] + "_" + k) for metric, fields in FIELDS.items() for k in STOCK
    ]
    for s in shared:
        require(all(a[s][key] == b[s][key] for key in a[s] if key.startswith("ref_")), "teacher change")
        flags = {f"{name}_e{e}": p[s][name] for name in ("severe", "stalled") for p, e in ((a, 2), (b, 3))}
        detail.append(
            dict(
                group=group,
                site=s,
                late_group=a[s]["late_group"],
                **flags,
                **{key: b[s][key] - a[s][key] for _, _, key in keys},
            )
        )
    for metric, k, key in keys:
        d = np.asarray([row[key] for row in detail])
        leave = (d.sum() - d) / (len(d) - 1) if len(d) > 1 else np.array([np.nan])
        changes.append(
            dict(
                group=group,
                metric=metric,
                pool=k,
                common=len(d),
                e2=np.mean([a[s][key] for s in shared]),
                e3=np.mean([b[s][key] for s in shared]),
                delta=d.mean(),
                median_change=np.median(d),
                better=int((d < 0).sum()),
                worse=int((d > 0).sum()),
                tied=int((d == 0).sum()),
                min_leave_one=leave.min(),
                max_leave_one=leave.max(),
                most_improved=shared[int(d.argmin())],
                best_delta=d.min(),
                most_worsened=shared[int(d.argmax())],
                worst_delta=d.max(),
            )
        )
    return changes, detail


def profiles(panels):
    """Post-hoc standardization changes only the weights of the two reference-defined groups."""
    rows = []
    sensitivity = []
    lookup = {}
    for (group, e), panel in panels.items():
        for label, eligible in (("all", None), ("low_stock_then_growth", 1), ("other", 0)):
            sub = [r for r in panel if eligible is None or r["late_group"] == eligible]
            require(sub, "empty stratum")
            row = dict(group=group, epoch=e, profile=label, **counts(sub))
            for metric, (field, _) in FIELDS.items():
                for k in STOCK:
                    vals = [r[field + "_" + k] for r in sub]
                    row[metric + "_" + k] = np.mean(vals)
                    row["median_" + metric + "_" + k] = np.median(vals)
            rows.append(row)
            lookup[group, e, label] = row
    for e in (2, 3):
        tr = lookup["train", e, "all"]
        vl = lookup["validation", e, "all"]
        wt = tr["late_group"] / tr["sites"]
        for metric in FIELDS:
            for k in STOCK:
                name = metric + "_" + k
                adjusted = (
                    wt * lookup["validation", e, "low_stock_then_growth"][name]
                    + (1 - wt) * lookup["validation", e, "other"][name]
                )
                sensitivity.append(
                    dict(
                        epoch=e,
                        metric=metric,
                        pool=k,
                        train=tr[name],
                        validation=vl[name],
                        train_fraction=wt,
                        validation_fraction=vl["late_group"] / vl["sites"],
                        validation_at_train_share=adjusted,
                        observed_gap=vl[name] - tr[name],
                        composition_shift=vl[name] - adjusted,
                        remaining_gap=adjusted - tr[name],
                    )
                )
    return rows, sensitivity
