"""Frozen fifty-year forecast, with process summaries collected outside the model.

Only weather and the model's own state reach the compiled function. All bias,
MAE and R² statistics are reduced on the host, never used as next-day inputs.
"""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from .. import daily_boundary, forge_bench, forge_steps
from ..d16 import panel
from ..d17 import engine, evaluate, network, readers, route, split
from ..d17 import model as common
from ..d17.split import require
from ..d18 import diagnostic
from . import data, model


def predict(p, norm, site, state, params, seed, days):
    def year(start, weather):
        common.check_start(site, start, params)
        encoded = network.atmosphere(p, norm, weather)

        def day(old, forcing):
            end, r, x = model.advance(p, norm, site, old, params, seed, forcing)
            incoming = daily_boundary.inlet(x.fields, old.boundary.humrel, old.boundary.qsurf)
            b = end.boundary
            values = dict(
                h=incoming.humrel,
                q=incoming.qsurf,
                lai=old.plant.lai,
                gpp=r.obs[0],
                npp=r.obs[1],
                root_k=x.fields.stempdiag.mean(0) @ site.geometry.root_weights,
                mc=b.mc,
                roots=b.roots,
                us=b.us,
                transpiration=x.flux[:, 2].sum(),
                runoff=x.routes[0],
            )
            return end, (r, values)

        end, (r, values) = jax.lax.scan(day, start, encoded)
        valid = (
            engine.finite((end, r, values))
            & (r.balance.max() < 1e-8)
            & jnp.all(r.clock == weather.end_clock)
            & jnp.all(values["lai"] >= 0.0)
        )
        return end, (
            r.obs[-1, 2:4],
            r.balance.max(0),
            valid,
            (r.obs[:, 0] < 0).sum(),
            (r.controls[:, -1] <= 0.01).sum(),
            values,
        )

    years = jax.tree.map(lambda x: x.reshape(5, 365, *x.shape[1:]), days)
    return jax.lax.scan(year, state, years)


def pair(db, station, year):
    if db.group == "validation":
        ex, meta, raw, stamp = db.load(station, year)
        lai = data.audit_clock(ex, raw)
        y = ex.target
    else:
        require(db.group == "train", "unassigned")
        ex, meta = db.sample(station, year)
        lai, y = ex.target.lai, ex.target.original
        stamp = db.stations[station].index[station]["windows"][route.YEARS.index(year)]["start"]
    initial = ex.initial.column
    start = None
    if year == 1961:
        require(int(initial.clock) == 0 and not np.any(initial.plant.carbon), "cold start")
        start = (ex.site, common.begin(ex.initial), ex.params, ex.seed)

    # Rebuild each site's *scoring* inlet including the first slot of the day.
    def inlet(first, post):
        return np.r_[first, post.ravel()[:-1]].reshape(1825, 48)

    truth = dict(
        h=inlet(initial.fast.humrel, y.supply),
        q=inlet(initial.fast.qsurf, y.qsurf),
        lai=lai,
        gpp=y.obs[:, 0],
        npp=y.obs[:, 1],
        root_k=y.soil_k.mean(1) @ ex.site.geometry.root_weights,
        mc=y.moisture,
        roots=y.roots,
        us=y.us,
        transpiration=y.flux[:, :, 2].sum(1),
        runoff=y.routes[:, 0],
    )
    return start, ex.days, truth, y.obs[364::365, 2:4], meta["receipt"], stamp


class Validation(diagnostic.Validation):
    group = "validation"
    use = "evaluate"
    readers = 2


def prepare(db, sites, first):
    t = perf_counter()
    records = {}
    for site, task in readers.pending(sites, lambda s: pair(db, s, first), db.readers):
        # Source errors stop: no selection on a partially read reference.
        records[site] = task()
    require(list(records) == list(sites), "prefetch order")
    return records, perf_counter() - t


def moments(x, y):
    d = x - y
    return np.array([d.size, d.sum(), np.abs(d).sum(), np.square(d).sum(), y.sum(), np.square(y).sum()])


def statistics(record, truth, light):
    """All 48 receiving half-hours, including a previous day's final post-step."""
    require(truth.keys() == record.keys(), "process fields")
    values = {}
    for key, ref in truth.items():
        est = record[key].reshape(ref.shape)
        if key in ("h", "q"):
            values[key + "_lit"] = moments(est[light], ref[light])
            values[key + "_dark"] = moments(est[~light], ref[~light])
            est, ref = est.mean(1), ref.mean(1)
        values[key] = moments(est, ref)
    return values


def aggregate(rows):
    success = [r["process"] for r in rows.values() if r["passed"]]
    if not success:
        return {}
    result = {}
    for key in success[0]:
        n, err, mae, sse, total, squares = np.sum([s[key] for s in success], axis=0)
        if n:
            sst = squares - total**2 / n
            result[key] = dict(
                n=int(n), bias=float(err / n), mae=float(mae / n), r2=float(1.0 - sse / sst) if sst > 0 else None
            )
    return result


class Forecast:
    def __init__(self, norm, width):
        self.norm = jax.device_put(norm)
        self.size = width
        self.exe = self.build = None

    def batch(self, db, weights, stations):
        require(0 < len(stations) <= self.size and db.group in ("train", "validation"), "forecast membership")
        reports = {
            s: dict(
                predicted=[],
                reference=[],
                negative_days=0,
                low_leaf_days=0,
                peak=0.0,
                complete_years=0,
                receipts=[],
                process={},
            )
            for s in stations
        }
        failed = {}
        timings = []
        t0 = perf_counter()
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(prepare, db, stations, 1961)
            for first in route.YEARS:
                t = perf_counter()
                records, read = job.result()
                wait = perf_counter() - t
                if first == 1961:
                    lanes = list(stations) + [stations[-1]] * (self.size - len(stations))
                    site, state, params, seed = jax.device_put(forge_steps.stack(*(records[s][0] for s in lanes)))
                    stamps = {s: records[s][-1] for s in stations}
                else:
                    require(all(x[0] is None for x in records.values()), "teacher reinjection")
                    if db.group == "validation":
                        require(all(records[s][-1] == stamps[s] for s in stations), "origin drift")
                if first < 2006:
                    job = pool.submit(prepare, db, stations, first + 5)
                t = perf_counter()
                days = forge_steps.stack(*(records[s][1] for s in lanes))
                args = jax.block_until_ready((weights, self.norm, site, state, params, seed, jax.device_put(days)))
                transfer = perf_counter() - t
                if self.exe is None:
                    fn = jax.jit(jax.vmap(checkify.checkify(predict), in_axes=(None, None, 0, 0, 0, 0, 0)))
                    self.exe, self.build = forge_bench.build(fn, args)
                    print("compiled fixed D19", self.size, self.build, flush=True)
                t = perf_counter()
                error, (state, summary) = jax.block_until_ready(self.exe(*args))
                compute = perf_counter() - t
                t = perf_counter()
                err, (stocks, ledger, ok, neg, low, fields), clocks = jax.device_get((error, summary, state.clock))
                readback = perf_counter() - t
                t = perf_counter()
                for i, s in enumerate(stations):
                    r = reports[s]
                    r["receipts"].append(records[s][4])
                    if s in failed:
                        continue
                    reason = jax.tree.map(lambda x: x[i], err).get()
                    if reason or not ok[i].all() or int(clocks[i]) != (first + 5 - 1961) * 17520:
                        failed[s] = dict(reason=reason or "closure, finite or clock", category="forecast", first=first)
                        continue
                    values = {k: v[i] for k, v in fields.items()}
                    stat = statistics(values, records[s][2], days.air.swdown[i] > 0)
                    for k, a in stat.items():
                        r["process"][k] = (np.asarray(r["process"].get(k, 0)) + a).tolist()
                    r["predicted"].extend(stocks[i].tolist())
                    r["reference"].extend(records[s][3].tolist())
                    r["negative_days"] += int(neg[i].sum())
                    r["low_leaf_days"] += int(low[i].sum())
                    r["peak"] = max(r["peak"], float(ledger[i].max()))
                    r["complete_years"] += 5
                timings.append(
                    dict(
                        first=first,
                        read_s=read,
                        wait_s=wait,
                        transfer_s=transfer,
                        compute_s=compute,
                        readback_s=readback,
                        score_s=perf_counter() - t,
                    )
                )
                del fields, records, summary, args, days
        for s, r in reports.items():
            r["passed"] = s not in failed
            r["strict"] = r["passed"] and r["negative_days"] == 0
            if r["passed"]:
                require(r["complete_years"] == 50 and len(r["receipts"]) == 10, "incomplete forecast")
                r["metrics"] = panel.stocks(r["reference"], r["predicted"])
            else:
                r["failure"] = failed[s]
        return reports, dict(seconds=perf_counter() - t0, blocks=timings)


def assess(db, forecast, p, case=None):
    require((case is not None) == (db.group == "train"), "forecast role")
    result = evaluate.assess(db, forecast, p, training_case=case)
    result["process"] = aggregate(result["rows"])
    return result


def verify_zero(results, archive):
    require(
        results["strict"] == archive["strict"] == 67
        and results["rows"].keys() == archive["rows"].keys() == set(split.groups()["validation"]),
        "E0 denominator",
    )
    gap = 0.0
    for s, old in archive["rows"].items():
        current = results["rows"][s]
        require(old["negative_days"] == current["negative_days"], "zero negative days")
        np.testing.assert_array_equal(current["reference"], old["reference"])
        gap = max(gap, float(np.max(np.abs(np.asarray(current["predicted"]) - old["predicted"]))))
    require(gap <= 1e-6 and abs(results["score"] - archive["score"]) < 1e-8, "frozen E0 trajectory gap")
    return gap
