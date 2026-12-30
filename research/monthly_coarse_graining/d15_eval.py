"""Frozen D15 weights, autonomous 1961–2010. Use the D11 runner and both original gates."""

from time import perf_counter, time_ns

from . import canopy_data as data
from . import canopy_eval, succession_score
from . import d15_plan as plan
from . import d15_train as train
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import succession_plan as prior
from . import teacher50_store as store
from .delivery_capture import verify
from .joint_common import fingerprint


def evaluate(a, catalog, info):
    from . import forge_forecast, forge_score, sapling_bench

    start = perf_counter()
    key = a.key
    verify(key[0] != "P", "conditional model cannot be selected")
    p, moments, pin = train.load(a, key)
    binding = dict(
        endpoint=pin, key=key, identity=a.identity, pilot=a.pilot, weights=fingerprint(p), moments=fingerprint(moments)
    )
    rows, baseline = forge_score.references(a.root)
    verify(
        baseline == prior.history()["history"]
        and set(rows) == set(data.plan.DEV)
        and len(rows) == 68
        and sum("annual" in r["native"] for r in rows.values()) == 18
        and sum("annual" in r["compact"] for r in rows.values()) == 63,
        "development scope",
    )
    folder = a.root_run / key / "eval"
    sites = (data.FIRST_DEV,) if a.pilot else data.plan.DEV
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "release").is_dir():
        doc, token = store.sealed(folder / "release")
        verify(doc["binding"] == binding and set(doc["sites"]) == set(sites), "stale evaluation")
        for name, h in doc["tables"].items():
            data.checked(folder / "release" / (name + ".tsv"), h)
        return token
    runner = forge_forecast.Runner(p, pool.norm(catalog))
    seen, tokens, counts = set(), {}, dict.fromkeys(canopy_eval.MODES, 0)
    for i, site in enumerate(sites, 1):
        tok, pred = canopy_eval.one(a, folder / site, site, rows[site], runner, binding, seen)
        tokens[site] = tok
        rows[site]["models"] = {key: pred}
        for mode in counts:
            counts[mode] += int("annual" in pred[mode])
        print("forecast", key, i, site, counts, round(perf_counter() - start, 2), flush=True)
    _, tables = succession_score.tables({s: rows[s] for s in sites})
    verify(len(tables["stations"]) == 4 * len(sites), "incomplete development set")
    score = None if a.pilot else plan.selection(tables["stations"])
    if a.pilot:
        verify(counts["signed"] == 1, "preflight did not produce a valid trajectory")
    else:
        verify(score["strict"] == counts["strict"], "strict denominator")
    temp = folder / f"pending-release-{time_ns()}"
    temp.mkdir()
    hashes = {k: forge_score.tsv(temp / (k + ".tsv"), v) for k, v in tables.items() if v}
    runtime.finish(info)
    doc = dict(
        binding=binding,
        runtime=info,
        tables=hashes,
        sites=tokens,
        success=counts,
        selection=score,
        wall_s=perf_counter() - start,
        baseline=baseline,
        memory=sapling_bench.record_mem(),
    )
    pin = store.seal(temp, doc)
    verify(data.sealed(temp, pin)["tables"] == hashes, "score readback")
    for k, h in hashes.items():
        data.checked(temp / (k + ".tsv"), h)
    temp.rename(folder / "release")
    print("evaluated", key, pin, score, counts, flush=True)
    return pin
