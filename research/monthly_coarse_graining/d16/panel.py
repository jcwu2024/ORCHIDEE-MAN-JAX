"""Autonomous fixed-endpoint evaluation, separated from teacher eligibility and loss."""

import csv
import json
from time import perf_counter

import numpy as np

from .. import forge_pool
from ..delivery_capture import verify
from . import epoch, packets, unified, windows

DEV_SHA = "4650037f82daf0835b6acc4cd4958d18ad94e8173a0c886bb14391e8353d14db"


def extra_reference(path, sites):
    """Optional, independently signed full-JAX stocks for public development sites only."""
    if path is None:
        return {}
    verify(forge_pool.digest(path) == DEV_SHA, "different native panel")
    chosen = {s: [] for s in sites}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["site"] not in chosen:
                continue
            values = chosen[r["site"]]
            verify(r["role"] == "dev" and int(r["year"]) == 1961 + len(values), "development year")
            values.append([float(r[k]) if r[k] else None for k in ("AGB_dec", "BGB_dec", "AGB_JAX_dec", "BGB_JAX_dec")])
    out = {}
    for s, rows in chosen.items():
        if not rows:
            continue
        verify(len(rows) == 50, "partial development reference")
        x = np.array(rows, dtype=np.float64)
        verify(
            np.isfinite(x[:, :2]).all() and (np.isnan(x[:, 2:]).all() or np.isfinite(x[:, 2:]).all()), "native fields"
        )
        out[s] = x
    return out


def stocks(reference, estimate):
    """50 year ends, 46 overlapping five-year changes and 1995-end to 2010-end. Both start at zero."""
    x, y = np.asarray(reference), np.asarray(estimate)
    verify(len(x) == len(y) == 50 and np.isfinite(x).all() and np.isfinite(y).all(), "complete trajectories")
    out = {}
    for j, name in enumerate(("AGB", "BGB")):
        error = np.r_[0.0, y[:, j] - x[:, j]]
        five = error[5:] - error[:-5]
        late = error[50] - error[35]
        for k, v in dict(
            mae=np.abs(error[1:]).mean(),
            bias=error[1:].mean(),
            end_abs=abs(error[50]),
            end_bias=error[50],
            net5_mae=np.abs(five).mean(),
            net5_bias=five.mean(),
            late_net_abs=abs(late),
            late_net_bias=late,
        ).items():
            out[k + "_" + name] = float(v)
    return out


def case(db, site):
    """Validate boundary continuity out of band. Only return one column, at clock zero."""
    from .. import bridge_origin_data, compact_package, large_eval_core, teacher50_source

    record = db.index.get(site, {})
    seq = record.get("windows", [])
    if [w["first"] for w in seq] != list(windows.YEARS):
        raise windows.OutsideDomain("missing continuous 50-year source")
    parts, years, obs = [], [], []
    previous = None
    for w in seq:
        first = w["first"]
        packet = db.read(site, first, use="evaluate")
        if previous is None:
            origin = compact_package.rebuild(unified.unpack(packet.blobs["origin"]))
            verify(int(origin["column"].clock) == 0 and not np.any(origin["column"].plant.carbon), "initial carbon")
        else:
            packet.connect(previous)
        previous = packet.link()
        if any(w["flags"][k] for k in ("solid_input", "snow", "freeze", "cold")):
            raise windows.OutsideDomain(f"{first}: outside warm domain")
        packet.check_warm()
        weather = unified.unpack(packet.blobs["weather"])
        labels = packets.subset(packet.blobs["labels"], ("clock", "obs"))
        np.testing.assert_array_equal(labels["clock"], weather["istp"][:, -1])
        verify(labels["obs"].shape == (1825, 6) and np.isfinite(labels["obs"]).all(), "reference observations")
        obs.append(labels["obs"])
        years.extend(packet.meta["years"])
        parts.append(weather)
    days = teacher50_source.check_weather(teacher50_source.join(parts), years, origin)
    return bridge_origin_data.Case(**origin, days=days), large_eval_core.annual(np.vstack(obs))


def summarize(rows):
    summary = {}
    for mode in ("strict", "signed"):
        good = {s: r for s, r in sorted(rows.items()) if r[mode]}
        record = dict(success=len(good), visited=len(rows), failed=sorted(set(rows) - set(good)))
        for ref in ("compact", "native", "compact_paired_native", "compact_strict_water"):
            matched = {s: r["error"][ref] for s, r in good.items() if ref in r["error"]}
            fields = next(iter(matched.values()), {})
            record[ref] = dict(
                n=len(matched),
                sites=list(matched),
                mean={k: float(np.mean([v[k] for v in matched.values()])) for k in fields},
            )
        summary[mode] = record
    return summary


def evaluate(db, engine, state, release, home, extra=None):
    import jax
    from jax.experimental import checkify

    from . import evaluate as runner
    from . import model

    verify(
        release["remaining"] == 0
        and release["summary"]["updates"] > 0
        and db.kind == "production"
        and epoch.state_id(state) == release["final"],
        "not a frozen production endpoint",
    )
    source = release["binding"]["input"]
    sites = source["evaluate"]
    verify(sorted(s for s, role in db.usage.items() if role == "evaluate") == sites, "changed evaluation list")
    check = extra_reference(extra, sites)
    identity = dict(
        release=release["final"],
        input=source["index"],
        assignment=source["group_sha"],
        norm=source["norm_sha"],
        code=release["binding"]["code"],
        native=DEV_SHA if extra else None,
        sites=sites,
    )
    path = home / "development.json"
    rows = {}
    if path.exists():
        report = json.loads(path.read_bytes())
        rows = report["rows"]
        verify(identity == report["binding"] and sorted(rows) == sites[: len(rows)], "stale evaluation")
    run = jax.jit(checkify.checkify(model.integrate))
    for s in sites[len(rows) :]:
        t = perf_counter()
        try:
            data, reference = case(db, s)
        except windows.OutsideDomain as exc:
            result = dict(signed=False, strict=False, reason=str(exc), complete_years=0)
        else:
            if s in check:
                np.testing.assert_allclose(reference[:, :2], check[s][:, :2], rtol=0, atol=1e-8)
            result = runner.forecast(run, state[0], engine.norm, data)
            del data
        scores = {}
        if result["signed"]:
            scores["compact"] = stocks(reference, result["annual"])
            if db.public[s]["strict_water"] == "True":
                scores["compact_strict_water"] = scores["compact"]
            if s in check and np.isfinite(check[s][:, 2:]).all():
                scores["native"] = stocks(check[s][:, 2:], result["annual"])
                scores["compact_paired_native"] = scores["compact"]
        result.update(error=scores, seconds=perf_counter() - t, strict_reference_water=db.public[s]["strict_water"])
        rows[s] = result
        epoch.atomic(
            path,
            epoch.encode(
                dict(
                    binding=identity,
                    denominator=len(sites),
                    remaining=len(sites) - len(rows),
                    rows=rows,
                    summary=summarize(rows),
                )
            ),
        )
        print("development", s, result["complete_years"], result["strict"], result["signed"], result.get("reason", ""))
    report = json.loads(path.read_bytes())
    verify(
        report["remaining"] == 0
        and report["summary"] == summarize(rows)
        and epoch.state_id(state) == identity["release"],
        "evaluation readback",
    )
    return report
