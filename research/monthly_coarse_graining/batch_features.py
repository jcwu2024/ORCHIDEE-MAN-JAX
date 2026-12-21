"""Reduce complete training episodes and keep per-arm audit denominators."""

from collections import Counter
from math import fsum, isclose, isfinite
from statistics import fmean

import numpy as np

from . import batch_parents as parents
from . import window_analysis as analysis
from . import window_assess, window_long
from .compact_run import OBS
from .delivery_capture import verify

CARBON = ("daily_flux", "monthly_flux", "annual_flux", "stocks", "endpoints")
AUXILIARY = (
    "root_supply_gate",
    "soil_gate",
    "supply",
    "growth",
    "humidity",
    "temperature",
    "profile",
    "positive_profile",
    "moisture",
    "roots",
)
TERMS = CARBON + AUXILIARY


def epoch_values(entries):
    """The 29-site tail is a singleton update. It contributes one example, not two."""
    samples = [x for item in entries for x in item["examples"]]
    parts = np.asarray([x["parts"] for x in samples], dtype=np.float64)
    loss = np.asarray([x["loss"] for x in samples], dtype=np.float64)
    verify(
        parts.shape == (len(samples), len(TERMS))
        and len(samples) > 0
        and np.isfinite(parts).all()
        and (parts >= 0).all()
        and np.isfinite(loss).all(),
        "incomplete training objective",
    )
    carbon = parts[:, :5].mean(axis=1)
    aux = parts[:, 5:].mean(axis=1)
    np.testing.assert_allclose(loss, carbon + aux, atol=1e-10, rtol=1e-12)
    norms = [r["norm"] for r in entries]
    verify(all(isfinite(n) and n >= 0 for n in norms), "invalid gradient norm")
    clipped = sum(n > 1 for n in norms)
    return dict(
        examples=len(samples),
        updates=len(entries),
        loss=fmean(loss),
        carbon=fmean(carbon),
        auxiliary=fmean(aux),
        clipped=clipped,
        clip_fraction=clipped / len(norms),
        mean_norm=fmean(norms),
        years=sum(v["years"] for v in samples),
        negative=sum(int(v["stats"][8]) for v in samples),
        max_live=max(v["stats"][7] for v in samples),
        batch_cpu_s=fsum(v["cpu_s"] for v in entries),
        batch_wall_s=fsum(v["wall_s"] for v in entries),
        **{k: float(v) for k, v in zip(TERMS, parts.mean(axis=0), strict=True)},
    )


def learning(meta, key):
    family, task, seed, mode = key
    count = parents.seed_fit.SITES[task]
    epochs = range(11, 16) if mode == "more" else range(1, 11)
    years = meta["contract"]["years"]
    verify(
        meta["contract"]["seed"] == seed
        and meta["mode"] == mode
        and meta["parameters"] == parents.seed_fit.COUNTS[family]
        and meta["epochs"] == epochs.stop - 1
        and tuple(meta["components"]) == TERMS
        and len(years) == count
        and meta["rate"] == 0.00025
        and meta["batch"] == 2
        and len(set(meta["arms"])) == 5,
        "joint training settings",
    )
    long = set(window_long.MAIN) if mode == "extended" else set()
    verify(
        long <= years.keys() and all(n == (24 if s in long else 6) for s, n in years.items()),
        "different long stations or duration",
    )
    course = parents.schedule(list(years), seed, epochs.stop - 1)
    start = meta.get("offset", 0)
    verify(
        start == ((5 * count + 1) // 2) * (epochs.start - 1)
        and meta["completed"] == len(course)
        and parents.digest(course) == meta["contract"]["schedule"],
        "registered order or starting step",
    )
    grouped = {e: [] for e in epochs}
    for step, (entry, (epoch, keys)) in enumerate(zip(meta["history"], course[start:], strict=True), start + 1):
        verify(
            entry["epoch"] == epoch
            and entry["step"] == step
            and [v["key"] for v in entry["examples"]] == [list(key) for key in keys]
            and all(v["years"] == years[v["key"][0]] for v in entry["examples"]),
            "ordered site-parameter exposure",
        )
        grouped[epoch].append(entry)
    result = []
    for epoch, entries in grouped.items():
        keys = [tuple(v["key"]) for item in entries for v in item["examples"]]
        verify(
            Counter(keys) == Counter((s, arm) for s in years for arm in meta["arms"])
            and len(entries) == (count * 5 + 1) // 2,
            "missing or duplicate samples",
        )
        result.append(dict(epoch=epoch, **epoch_values(entries)))
    bill = analysis.costs(meta)
    verify(
        bill["examples"] == len(epochs) * count * 5
        and all(isclose(r["loss"], bill["epoch_loss"][str(r["epoch"])], abs_tol=1e-12) for r in result),
        "different loss reconstruction",
    )
    return result, bill


def three(learning, end):
    subset = [r for r in learning if end - 2 <= r["epoch"] <= end]
    verify([r["epoch"] for r in subset] == list(range(end - 2, end + 1)), "three complete epochs required")
    return {k: fmean(r[k] for r in subset) for k in ("loss", "carbon", "auxiliary", "clip_fraction")}


def change(a, b):
    left, right = three(a, 10), three(b, 15)
    out = {}
    for k, y in right.items():
        x = left[k]
        out.update(
            {
                k + "_8_10": x,
                k + "_13_15": y,
                k + "_delta": y - x,
                k + "_relative_pct": 100 * (y - x) / x if x else None,
            }
        )
    return out


def attempt(domain, site, role, arm, item, fallback=None):
    status = item.get("status", fallback)
    ok = status == "ok"
    closure = item.get("closure", {})
    negative = item.get("negative", [])
    if ok:
        verify(
            0 <= closure["live_gC"] < 1e-8
            and 0 <= closure["npp_gC"] < 1e-8
            and item["last_clock"] == (140160 if domain == "development" else 876000),
            "clock or carbon audit",
        )
    else:
        verify(status == "failed" or status.startswith("physical_"), "unclassified forecast")
    return dict(
        domain=domain,
        site=site,
        role=role,
        arm=arm,
        status=status,
        reason=item.get("reason") or (fallback if not ok else None),
        live=closure.get("live_gC"),
        npp=closure.get("npp_gC"),
        last_clock=item.get("last_clock"),
        negative_days=len(negative) if ok else None,
        min_negative_gpp=min((x["gpp"] for x in negative), default=None),
        zero_days=item.get("zero_days"),
    )


def attempts(dev, long, backend):
    rows = []
    for site, value in dev["sites"].items():
        entry = value[backend]
        for arm in window_assess.ARMS:
            item = entry["arms"][arm] if "arms" in entry else entry
            rows.append(attempt("development", site, "validation", arm, item))
    for site, entry in long["sites"].items():
        item = entry.get("backends", {}).get(backend, {})
        row = attempt("long", site, entry["role"], "base", item, entry["status"])
        if site == window_long.OLD_FAILURE:
            row["reason"] = "physical weather 48y and warm soil 20y"
        rows.append(row)
    verify(len(rows) == 34, "per-backend denominator")
    return rows


def development(dev, backend):
    """Disaggregate complete sites. The development table keeps partial base values."""
    records = []
    for site, row in dev["sites"].items():
        entry = row[backend]
        score = entry.get("score")
        if entry["status"] != "ok":
            verify(score is None, "partial site received complete score")
            continue
        for metric, name in (("trajectory", "A"), ("response", "D")):
            for arm, scores in score[metric].items():
                for channel in OBS:
                    sign = score["signals"].get(arm, {}).get(channel, {}) if name == "D" else {}
                    records.append(
                        dict(
                            site=site,
                            metric=name,
                            arm=arm,
                            channel=channel,
                            value=scores[channel],
                            informative=sign.get("informative"),
                            same_direction=sign.get("same_direction"),
                            physical=sign.get("physical"),
                            predicted=sign.get("predicted"),
                        )
                    )
        verify(isclose(entry["B"], fmean(score["trajectory"]["base"].values()), abs_tol=1e-12), "base channel mismatch")
    return records


def temporal(long, backend):
    rows = []
    for site, entry in long["sites"].items():
        item = entry.get("backends", {}).get(backend, {})
        if item.get("status") != "ok":
            continue
        for period in window_long.WINDOWS:
            score = item["periods"][period]
            verify(
                (score["first_year"], score["last_year"]) == tuple(window_long.WINDOWS[period])
                and isclose(fmean(score["components"].values()), score["T"], abs_tol=1e-12),
                "long station window or reduction",
            )
            for c in OBS:
                rows.append(
                    dict(
                        site=site,
                        role=entry["role"],
                        period=period,
                        channel=c,
                        normalized=score["components"][c],
                        scale=score["scale"][c],
                        rmse=score["raw_rmse"][c],
                        daily_rmse=score["daily_rmse"][c],
                        physical=score["physical"][c],
                        predicted=score["predicted"][c],
                        error=score["error"][c],
                    )
                )
    return rows


def metrics(info, stock):
    out = {m: {s: row[m] for s, row in info["by_site"].items()} for m in ("A", "B", "D")}
    out["T"] = info["future"]
    for channel in ("AGB", "BGB"):
        out[channel] = {
            r["site"]: abs(r[channel + "_error"]) for r in stock if r["role"] == "main" and r["status"] == "ok"
        }
        verify(out[channel].keys() == out["T"].keys(), "missing final biomass")
    return out


def annual(long, backend):
    """Year-end stocks and annual flux totals on the same uninterrupted trajectories."""
    rows = []
    for site, entry in long["sites"].items():
        item = entry.get("backends", {}).get(backend, {})
        if item.get("status") != "ok":
            continue
        values = item["periods"]["annual"]
        verify(len(values) == 48, "incomplete annual trajectory")
        for year, score in enumerate(values, 1963):
            verify(score["first_year"] == score["last_year"] == year and score["days"] == 365, "annual clock")
            row = dict(site=site, role=entry["role"], year=year)
            for channel in OBS:
                row[channel + "_physical"] = score["physical"][channel]
                row[channel + "_predicted"] = score["predicted"][channel]
            rows.append(row)
    return rows
