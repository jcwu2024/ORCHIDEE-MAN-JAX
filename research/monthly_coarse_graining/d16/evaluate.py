"""Free 50-year forecasts from fixed D16 weights, no supervised state in the scan."""

import json
from time import perf_counter

import jax
import numpy as np
from jax.experimental import checkify

from .. import large_eval_core
from ..delivery_capture import verify
from . import epoch, fit, model

SHARDS = "d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a"


def forecast(run, weights, norm, case):
    verify(large_eval_core._admit(case) == 18250, "development forcing")
    origin = model.begin(case.column)
    verify(int(origin.clock) == 0, "cold clock")
    state = jax.device_put(origin)
    site, params, seed = jax.device_put((case.site, case.params, case.seed))
    y = []
    peak = np.zeros(4)
    negative = []
    gates = 0
    for year in range(50):
        block = slice(year * 365, (year + 1) * 365)
        days = jax.tree.map(lambda x: x[block], case.days)
        err, (state, record) = run(weights, norm, site, state, params, seed, jax.device_put(days))
        msg = err.get()
        rec = jax.device_get(record)
        np.testing.assert_array_equal(rec.clock, days.end_clock)
        if msg is None and (not fit.finite((jax.device_get(state), rec)) or rec.balance.max() >= 1e-8):
            msg = "nonfinite or closure"
        if msg:
            return dict(
                strict=False,
                signed=False,
                reason=msg,
                year=1961 + year,
                complete_years=year,
                first_negative=negative[0] if negative else None,
            )
        peak = np.maximum(peak, rec.balance.max(0))
        negative.extend(rec.clock[rec.obs[:, 0] < 0].tolist())
        gates += int((rec.controls[:, -1] <= 0.01).sum())
        y.append(rec.obs)
    verify(int(state.clock) == 876000 and len(y) == 50, "incomplete forecast")
    annual = large_eval_core.annual(np.vstack(y))
    return dict(
        strict=not negative,
        signed=True,
        annual=annual.tolist(),
        negative_days=len(negative),
        first_negative=negative[0] if negative else None,
        low_leaf_days=gates,
        complete_years=50,
        closure=peak.tolist(),
        end_clock=int(state.clock),
    )


def summarize(rows):
    from .. import atlas_score

    result = {}
    for mode in ("strict", "signed"):
        accepted = {s: v for s, v in rows.items() if v[mode]}
        record = dict(total=len(rows), success=len(accepted), failed=[s for s, v in rows.items() if not v[mode]])
        for source in ("compact", "native"):
            matched = {s: v["error"][source] for s, v in accepted.items() if source in v["error"]}
            record[source] = dict(n=len(matched), sites=sorted(matched), mean=atlas_score.mean(list(matched.values())))
        result[mode] = record
    return result


def evaluate(base, home, engine, weights, release, *, pilot):
    from .. import canopy_data, canopy_inputs, forge_score

    verify(
        pilot
        and release["binding"]["mode"] == "smoke"
        and release["remaining"] == 0
        and release["summary"]["updates"] > 0,
        "no evaluation of partial or independent probe",
    )
    t = perf_counter()
    data = base / "data"
    index = canopy_inputs.catalogue(data, SHARDS)
    refs, pin = forge_score.references(base / "evidence")
    verify(
        set(refs) == set(canopy_data.plan.DEV)
        and len(refs) == 68
        and sum("annual" in v["compact"] for v in refs.values()) == 63
        and sum("annual" in v["native"] for v in refs.values()) == 18,
        "development panel",
    )
    sites = [canopy_data.FIRST_DEV]
    identity = dict(
        weights=epoch.state_id(weights),
        release=release["final"],
        shards=SHARDS,
        reference=pin,
        sites=sites,
        pilot=pilot,
        code=release["binding"]["code"],
    )
    path = home / "evaluation.json"
    rows = {}
    if path.exists():
        prior = json.loads(path.read_bytes())
        verify(
            identity == prior["binding"] and set(prior["rows"]) == set(sites[: len(prior["rows"])]), "stale forecast"
        )
        rows = prior["rows"]
    run = jax.jit(checkify.checkify(model.integrate))
    seen = set()
    for s in sites[len(rows) :]:
        ref = refs[s]
        start = perf_counter()
        if "weather" in ref:
            verify(s == canopy_data.MISSING, "unknown unavailable weather")
            row = dict(strict=False, signed=False, reason="no weather", complete_years=0)
        else:
            case = canopy_inputs.development(data, index, s, ref, seen)
            row = forecast(run, weights, engine.norm, case)
            del case
            row.update(parameters=ref["params"], input=ref["inputs"])
        row["error"] = {
            source: forge_score.errors(ref[source]["annual"], row["annual"])
            for source in ("compact", "native")
            if row["signed"] and "annual" in ref[source]
        }
        row["seconds"] = perf_counter() - start
        rows[s] = row
        print(
            "dev",
            s,
            row["complete_years"],
            row["strict"],
            row["signed"],
            row.get("reason", ""),
            round(row["seconds"], 2),
        )
        report = dict(
            binding=identity,
            rows=rows,
            summary=summarize(rows),
            remaining=len(sites) - len(rows),
            seconds=sum(v["seconds"] for v in rows.values()),
        )
        epoch.atomic(path, epoch.encode(report))
    report = json.loads(path.read_bytes())
    verify(
        report["remaining"] == 0
        and report["summary"] == summarize(rows)
        and identity["weights"] == epoch.state_id(weights),
        "evaluation readback",
    )
    print("panel", len(rows), "wall_s", perf_counter() - t)
    return report
