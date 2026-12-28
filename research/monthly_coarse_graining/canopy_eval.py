"""D11. Evaluate only fixed endpoints; keep both sign gates and both reference denominators."""

from time import perf_counter, process_time, time_ns

import numpy as np

from . import canopy_data as data
from . import canopy_inputs as inputs
from . import canopy_train as train
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify
from .training_timing import memory

MODES = ("strict", "signed")
CASES = (data.FIRST_DEV, "261.0-097.0")


def read_site(folder, token, binding, s, ref):
    from . import compact_package, large_eval_core, large_eval_report

    r = data.sealed(folder, token)
    verify(r["site"] == s and r["binding"] == binding and r["soil"] == ref["soil"], "forecast identity")
    if "weather" in ref:
        verify(s == data.MISSING and r["weather"] == ref["weather"] and not r["modes"], "missing forcing")
        return {k: dict(reason="no weather") for k in MODES}
    verify(r["inputs"] == ref["inputs"] and r["parameters"] == ref["params"], "different forecast origin")
    pred = {}
    for mode in MODES:
        m = r["modes"][mode]
        call = m["call"]
        valid = large_eval_report.validate_call(call, "full", mode, r["parameters"])
        verify(valid == ("digest" in m), "invalid release")
        v = pred[mode] = dict(wall=call["call"]["wall_s"])
        if not valid:
            v.update(reason=call["reason"], first=call["first_failure_clock"])
            continue
        z = compact_package.read_npz(folder / (mode + ".npz"), m["digest"])
        large_eval_report.observations(z["obs"], call)
        np.testing.assert_array_equal(z["annual"], large_eval_core.annual(z["obs"]))
        v.update(annual=z["annual"].tolist(), negative_days=call["negative_days"], closure=call["closure"])
    if all("annual" in pred[k] for k in MODES):
        verify(pred["signed"]["negative_days"] == 0, "strict admission")
        np.testing.assert_allclose(pred["strict"]["annual"], pred["signed"]["annual"], rtol=0, atol=1e-8)
    return pred


def one(a, folder, s, ref, runner, binding, seen):
    from . import joint_common, large_eval, large_eval_core, large_eval_report

    verify(s in data.plan.DEV, "dev only")
    start = perf_counter(), process_time()
    if (folder / "complete.json").exists():
        _, token = store.sealed(folder)
    else:
        work = folder.parent / f"pending-{s}-{time_ns()}"
        work.mkdir()
        r = dict(binding=binding, site=s, soil=data.plan.SITES[s], modes={})
        if "weather" in ref:
            verify(s == data.MISSING and ref["weather"] == a.index["unavailable"], "weather record mismatch")
            r.update(weather=ref["weather"])
        else:
            case = inputs.development(a.home, a.index, s, ref, seen)
            r.update(inputs=ref["inputs"], parameters=np.asarray(case.params).tolist())
            for mode in MODES:
                signed = mode == "signed"
                call, obs, fields = runner.forecast(case, signed=signed)
                verify(call["parameters"] == ref["params"] and call["initial_clock"] == 0, "forecast start")
                item = r["modes"][mode] = dict(call=call)
                if large_eval.admissible(call, obs, fields, signed, joint_common.DAYS):
                    large_eval_report.observations(obs, call)
                    item["digest"] = store.saved(
                        work / (mode + ".npz"), dict(obs=obs, annual=large_eval_core.annual(obs))
                    )
                del fields, obs
        token = store.seal(work, dict(r, **store.elapsed(start)))
        work.rename(folder)
    return token, read_site(folder, token, binding, s, ref)


def forecast(a, proc, device, catalog, info):
    from . import forge_forecast, forge_score, large_eval_core

    start = perf_counter(), process_time()
    check = a.mode == "replay"
    verify(check or a.mode == "evaluate", "evaluation mode")
    stage = "J" if check else "F"
    if check:
        p, _, pin = train.start_weights(a.root, a.arm)
    else:
        p, pin = train.read_endpoint(a, info)
    rows, old = forge_score.references(a.root)
    sites = (data.FIRST_DEV,) if check else data.plan.DEV
    runner = (large_eval_core.Runner if a.arm == "m96" else forge_forecast.Runner)(p, pool.norm(catalog))
    folder = a.output / a.arm / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    binding = dict(
        arm=a.arm,
        stage=stage,
        endpoint=pin,
        plan=train.PLAN,
        shards=a.shards,
        dataset=info["dataset"],
        source=info["source"],
        git=info["git"],
        split=data.plan.SPLIT_SHA,
    )
    if (folder / "complete.json").exists():
        r, token = store.sealed(folder)
        verify(r["binding"] == binding and set(r["sites"]) == set(sites), "evaluation replacement")
        print("evaluation.already", token, flush=True)
        return
    tokens, seen, checks = {}, set(), {}
    counts = dict.fromkeys(MODES, 0)
    for i, s in enumerate(sites, 1):
        tokens[s], pred = one(a, folder / s, s, rows[s], runner, binding, seen)
        for mode in MODES:
            counts[mode] += int("annual" in pred[mode])
        if check:
            controls = data.sealed(a.root / pool.OUT / "scores", data.manifest()["pins"]["scores"])
            name = a.arm + "-J"
            path = a.root / pool.OUT / "eval" / name
            ref = data.sealed(path, controls["inputs"][name])
            verify(ref["binding"]["endpoint"] == pin, "development J parent")
            expected = read_site(path / s, ref["sites"][s], ref["binding"], s, rows[s])
            for mode in MODES:
                checks[mode] = train.compare(pred[mode]["annual"], expected[mode]["annual"])
                train.compare(pred[mode]["negative_days"], expected[mode]["negative_days"], exact=True)
            print("J control.max_abs", a.arm, checks, flush=True)
        print("forecast", a.arm, stage, i, s, counts, round(perf_counter() - start[0], 2), flush=True)
    runtime.finish(info)
    r = dict(
        runtime=info,
        binding=binding,
        sites=tokens,
        success=counts,
        old=old,
        checks=checks,
        memory=memory(proc, device),
        **store.elapsed(start),
    )
    print("forecast.sealed", a.arm, store.seal(folder, r), counts, flush=True)


def tables(rows, arms):
    from . import atlas_score, forge_score

    models = [arm + "-F" for arm in arms]
    historic = ["m96-J", "intraday-J", *models, forge_score.HISTORIC]
    groups = {arm: [arm + "-J", arm + "-F"] for arm in arms}
    if len(arms) == 2:
        groups["F"] = models
    groups["history"] = historic
    stats, stations, changes, failures, cases = [], [], [], [], []
    panels = {}
    for s, r in rows.items():
        for name in historic:
            for mode in MODES:
                y = r["models"][name][mode]
                if "annual" not in y:
                    failures.append(dict(site=s, mode=mode, model=name, reason=y["reason"], clock=y.get("first", "")))
    for ref in atlas_score.REFERENCES:
        for mode in MODES:
            for scope, names in groups.items():
                group, values = forge_score.panel(rows, names, ref, mode)
                panels[f"{scope}/{ref}/{mode}"] = group
                key = dict(
                    scope=scope,
                    reference=ref,
                    mode=mode,
                    total=len(rows),
                    refs=group["reference"],
                    common=len(group["common"]),
                )
                for name, m in group["models"].items():
                    stats.append(dict(**key, model=name, success=m["success"], paired=m["paired"], **m["joint"]))
                if scope != "history":
                    old, new = names
                    result = atlas_score.contrast(*[{s: values[name][s] for s in group["common"]} for name in names])
                    group["contrasts"][old + "_to_" + new] = result
                    for metric, item in result.items():
                        changes.append(dict(**key, before=old, after=new, metric=metric, **item))
                    continue
                for s, r in rows.items():
                    for name in names:
                        y = r["models"][name][mode]
                        v = dict(
                            reference=ref,
                            mode=mode,
                            model=name,
                            site=s,
                            soil=r["soil"],
                            block=",".join(map(str, r["block"])),
                            common=int(s in group["common"]),
                            missing=r[ref].get("reason", ""),
                            rejection=y.get("reason", ""),
                            first_clock=y.get("first", ""),
                            negative_days=y.get("negative_days", ""),
                            **values[name].get(s, {}),
                        )
                        stations.append(v)
                        if s in CASES:
                            cases.append(v)
    return panels, dict(metrics=stats, changes=changes, failures=failures, stations=stations, cases=cases)


def score(a, info):
    from . import forge_score

    t = perf_counter(), process_time()
    rows, baseline = forge_score.references(a.root)
    verify(
        len(rows) == 68
        and sum("annual" in r["compact"] for r in rows.values()) == 63
        and sum("annual" in r["native"] for r in rows.values()) == 18,
        "D9 reference counts",
    )
    controls = data.sealed(a.root / pool.OUT / "scores", data.manifest()["pins"]["scores"])
    arms, endpoints = [], {}
    for arm in pool.ARMS:
        name = arm + "-J"
        endpoints[name] = forge_score.read_model(a.root, rows, name, info["dataset"])
        verify(endpoints[name] == controls["inputs"][name], "J scores")
        folder = a.output / arm / "eval"
        if not (folder / "complete.json").exists():
            continue
        ev, link = store.sealed(folder)
        fit, pin = store.sealed(a.output / arm / "fit")
        b = ev["binding"]
        verify(
            b["stage"] == "F"
            and b["arm"] == arm
            and b["endpoint"] == pin
            and b["plan"] == train.PLAN
            and not fit["pilot"]
            and b["dataset"] == info["dataset"]
            and b["shards"] == a.shards
            and b["git"] == info["git"]
            and b["source"] == info["source"]
            and ev["old"] == baseline
            and set(ev["sites"]) == set(rows),
            "full F development panel",
        )
        arms.append(arm)
        name = arm + "-F"
        endpoints[name] = link
        for s, token in ev["sites"].items():
            rows[s]["models"][name] = read_site(folder / s, token, b, s, rows[s])
    verify(arms, "no completed arm")
    groups, files = tables(rows, arms)
    d = a.output / ("scores-" + "-".join(arms))
    if (d / "complete.json").is_file():
        existing, _ = store.sealed(d)
        verify(existing["endpoints"] == endpoints and existing["summary"] == groups, "scores drift")
        return
    tmp = a.output / f"scoring-{time_ns()}"
    tmp.mkdir()
    pins = {k: forge_score.tsv(tmp / (k + ".tsv"), v) for k, v in files.items()}
    runtime.finish(info)
    token = store.seal(
        tmp,
        dict(
            arms=arms,
            runtime=info,
            summary=groups,
            history=baseline,
            endpoints=endpoints,
            tables=pins,
            **store.elapsed(t),
        ),
    )
    tmp.rename(d)
    print("scored", token, arms, flush=True)
    for k, g in groups.items():
        print(k, len(g["common"]), g["reference"], g["total"], flush=True)
