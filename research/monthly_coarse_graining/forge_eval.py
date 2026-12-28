"""Freeze an entire epoch, then roll out the independent development forcing without targets."""

import json
from time import perf_counter, process_time, time_ns

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import forge_checkpoint as ck
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify

MODES = ("strict", "signed")
SOURCES = (
    "forge_eval",
    "forge_checkpoint",
    "forge_forecast",
    "large_eval_core",
    "large_eval",
    "large_eval_report",
    "atlas_eval",
    "atlas_publish",
    "atlas_data",
    "training_timing",
)


def home(root, arm, stage):
    verify(arm in spec.ARMS and stage in ("P", "J"), "development endpoints")
    return root / spec.OUT / "eval" / (arm + "-" + stage)


def one(root, site, d, inputs, runner, identity, binding):
    from . import atlas_eval, joint_common, joint_fit, large_eval, large_eval_core, large_eval_report

    verify(site in plan.DEV, "not a development site")
    if (d / "complete.json").exists():
        r, token = store.sealed(d)
        verify(r["binding"] == binding and r["site"] == site, "unexpected earlier forecast")
        return token, r["status"]
    start = perf_counter(), process_time()
    temp = d.parent / f"working-{site}-{time_ns()}"
    temp.mkdir()
    joint_fit.capacity(root, 2 * 2**30)
    r = dict(site=site, soil=plan.SITES[site], binding=binding, modes={}, status={})
    src = root / data.OUT / "sites" / site / "input-01"
    if not (src / "complete.json").is_file():
        failure = src / "failure.json"
        reason = json.loads(failure.read_bytes())
        verify(reason["stage"] == "input" and reason["site"] == site and reason["plan"] == plan.PROTOCOL, "input")
        r.update(no_weather=spec.digest(failure), reason=reason["reason"], status=dict.fromkeys(MODES, "no weather"))
    else:
        case, token = atlas_eval.case(root, site, identity, inputs)
        r.update(inputs=token, parameters=np.asarray(case.params).tolist())
        for mode in MODES:
            signed = mode == "signed"
            call, obs, fields = runner.forecast(case, signed=signed)
            verify(call.get("parameters") == r["parameters"] and call.get("initial_clock") == 0, "forecast origin")
            r["status"][mode] = call["status"]
            out = r["modes"][mode] = dict(call=call)
            if large_eval.admissible(call, obs, fields, signed, joint_common.DAYS):
                large_eval_report.observations(obs, call)
                out["digest"] = store.saved(temp / (mode + ".npz"), dict(obs=obs, annual=large_eval_core.annual(obs)))
            del fields, obs
    r.update(**store.elapsed(start))
    token = store.seal(temp, r)
    temp.rename(d)
    return token, r["status"]


def run(a):
    start = perf_counter(), process_time()
    data.active(a.root)
    proc, device, catalog, info = runtime.start(a, *SOURCES)
    from jax_orchidee.runners.run_identity import runtime_identity

    from . import forge_forecast, large_eval_core, multisoil_input
    from .training_timing import memory

    identity = runtime_identity()
    verify(info["dataset"] == a.dataset and identity == catalog["runtime"], "different teacher or realization")
    verify(len(plan.DEV) == 68 and not set(catalog["rows"]) & set(plan.DEV), "station partition")
    p, release = ck.endpoint(a.root, a.arm, a.stage, a.dataset)
    norm = spec.norm(catalog)
    runner = (large_eval_core.Runner if a.arm == "m96" else forge_forecast.Runner)(p, norm)
    binding = dict(
        arm=a.arm,
        stage=a.stage,
        protocol=spec.PROTOCOL,
        dataset=a.dataset,
        endpoint=release,
        source=info["source"],
        split=plan.SPLIT_SHA,
    )
    inputs, _ = multisoil_input.checked_files(a.root)
    base = home(a.root, a.arm, a.stage)
    base.mkdir(parents=True, exist_ok=True)
    verify(not (base / "complete.json").exists(), "sealed development")
    links, counts = {}, dict.fromkeys(MODES, 0)
    for i, s in enumerate(plan.DEV, 1):
        links[s], status = one(a.root, s, base / s, inputs, runner, identity, binding)
        for mode in MODES:
            counts[mode] += int(status[mode] == "ok")
        print(a.arm, a.stage, i, s, status, counts, round(perf_counter() - start[0], 2), flush=True)
    runtime.finish(info)
    r = dict(
        runtime=info, binding=binding, sites=links, success=counts, memory=memory(proc, device), **store.elapsed(start)
    )
    print("sealed", store.seal(base, r), counts, flush=True)


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--stage", choices=("P", "J"), required=True)
    parser.add_argument("--arm", choices=spec.ARMS, required=True)
    parser.add_argument("--dataset", required=True)
    run(parser.parse_args())
