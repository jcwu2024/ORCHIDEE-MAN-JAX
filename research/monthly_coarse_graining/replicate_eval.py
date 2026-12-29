"""D13 station scoring runs on the compute node. A local report reads only these tables."""

from statistics import median
from time import perf_counter, process_time, time_ns

import numpy as np

from . import canopy_data as data
from . import canopy_eval as old
from . import canopy_inputs as inputs
from . import canopy_train as compare
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import replicate_plan as plan
from . import replicate_train as train
from . import succession_score as scoring
from . import teacher50_store as store
from .delivery_capture import verify
from .training_timing import memory


def conditions(a, s, ref, seen):
    """Read existing half-hour driver accumulations, never a predictor of the held-out response."""
    if "weather" in ref:
        return dict(site=s, unavailable=True)
    air = inputs.development(a.home, a.index, s, ref, seen).days.air
    daily = np.asarray(air.precip_rain).reshape((50, 365, 48)).sum(axis=2)
    temp = np.asarray(air.temp_air).reshape((50, 365, 48)).mean(axis=2) - 273.15
    verify(np.isfinite(temp).all() and np.isfinite(daily).all() and daily.min() >= 0, "weather")
    row = dict(site=s, unavailable=False)
    for tag, sl in (("full", slice(None)), ("early", slice(0, 35)), ("late", slice(35, None))):
        row[tag + "_temp_C"] = float(temp[sl].mean())
        row[tag + "_rain_mm_y"] = float(daily[sl].sum(axis=1).mean())
        row[tag + "_days_lt1_mm"] = float((daily[sl] < 1.0).sum(axis=1).mean())
    for label in ("compact", "native"):
        if "annual" in ref[label]:
            y = np.asarray(ref[label]["annual"])
            for i, key in enumerate(("AGB", "BGB")):
                row[label + "_1995_" + key] = float(y[34, i])
                row[label + "_2010_" + key] = float(y[-1, i])
                row[label + "_change_" + key] = float(y[-1, i] - y[34, i])
    return row


def forecast(a, proc, device, catalog, info):
    from . import forge_forecast, forge_score, large_eval_core

    start = perf_counter(), process_time()
    check = a.task == "check"
    key = a.experiment
    if check:
        verify(key == "F3" and a.init == pool.INIT, "preflight endpoint")
        p, _, pin = train.f3(a.arm)
        prev = plan.D12 / (a.arm + "-F3") / "eval"
        ref = data.sealed(prev / "release", plan.history()["inputs"][a.arm + "-F3"])
        verify(ref["binding"]["endpoint"] == pin, "F3 forecast")
        sites = (data.FIRST_DEV,)
    else:
        p, _, pin = train.terminal(a, info, key)
        sites = data.plan.DEV
    rows, baseline = forge_score.references(a.root)
    verify(
        baseline == plan.history()["inputs"]["D9-007"]
        and len(rows) == 68
        and set(rows) == set(data.plan.DEV)
        and sum("annual" in r["native"] for r in rows.values()) == 18
        and sum("annual" in r["compact"] for r in rows.values()) == 63,
        "reference scope",
    )
    name = plan.name(a.init, a.arm, key)
    b = dict(
        arm=a.arm,
        init=a.init,
        stage=key,
        endpoint=pin,
        plan=plan.PLAN,
        shards=plan.prior.d11.SHARDS,
        dataset=info["dataset"],
        source=info["source"],
        git=info["git"],
        split=data.plan.SPLIT_SHA,
    )
    folder = a.output / name / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "release").exists():
        existing, token = store.sealed(folder / "release")
        verify(a.resume and existing["binding"] == b and set(existing["sites"]) == set(sites), "stale forecast")
        for f, digest in existing["tables"].items():
            data.checked(folder / "release" / (f + ".tsv"), digest)
        print("skip evaluation", token, flush=True)
        return
    runner = (large_eval_core.Runner if a.arm == "m96" else forge_forecast.Runner)(p, pool.norm(catalog))
    tokens, seen, controls = {}, set(), {}
    counts = dict.fromkeys(old.MODES, 0)
    speed = {mode: [] for mode in counts}
    climate = []
    for i, s in enumerate(sites, 1):
        tokens[s], pred = old.one(a, folder / s, s, rows[s], runner, b, seen)
        rows[s]["models"] = {name: pred}
        if check:
            expect = old.read_site(prev / s, ref["sites"][s], ref["binding"], s, rows[s])
        if check or name == "s43-m96-F4":
            climate.append(conditions(a, s, rows[s], seen))
        for mode, item in pred.items():
            if "annual" in item:
                counts[mode] += 1
                speed[mode].append(item["wall"])
            if check:
                controls[mode] = compare.compare(item["annual"], expect[mode]["annual"])
                compare.compare(item["negative_days"], expect[mode]["negative_days"], exact=True)
        print("forecast", name, i, s, counts, round(perf_counter() - start[0], 2), flush=True)
    _, files = scoring.tables({s: rows[s] for s in sites})
    verify(len(files["stations"]) == len(sites) * 4, "lost site")
    if climate:
        files["conditions"] = climate
    temp = folder / f"pending-release-{time_ns()}"
    temp.mkdir()
    tables = {k: forge_score.tsv(temp / (k + ".tsv"), v) for k, v in files.items() if v}
    runtime.finish(info)
    result = dict(
        runtime=info,
        binding=b,
        sites=tokens,
        success=counts,
        tables=tables,
        median_s={k: median(v) if v else None for k, v in speed.items()},
        old=baseline,
        checks=controls,
        memory=memory(proc, device),
        **store.elapsed(start),
    )
    token = store.seal(temp, result)
    verify(data.sealed(temp, token)["tables"] == tables, "score readback")
    for k, digest in tables.items():
        data.checked(temp / (k + ".tsv"), digest)
    temp.rename(folder / "release")
    print("evaluated", name, token, counts, controls, flush=True)
