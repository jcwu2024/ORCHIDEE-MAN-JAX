"""D12 frozen 50-year development replay. Reuse D11's public simulator and gates."""

import json
from statistics import median
from time import perf_counter, process_time, time_ns

from . import canopy_data as data
from . import canopy_eval as old_eval
from . import canopy_train as prior
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import succession_plan as plan
from . import succession_score as scoring
from . import succession_train as train
from . import teacher50_store as store
from .delivery_capture import verify
from .training_timing import memory


def old_forecast(arm):
    folder = plan.OLD / arm / "eval"
    row = plan.history()["run"]["arms"][arm]
    r = data.sealed(folder, row["eval"])
    verify(
        r["binding"]["endpoint"] == row["fit"]
        and r["binding"]["stage"] == "F"
        and r["binding"]["arm"] == arm
        and r["success"] == row["counts"]
        and set(r["sites"]) == set(data.plan.DEV),
        "wrong F1 development run",
    )
    return folder, r


def binding(info, arm, key, pin):
    return dict(
        arm=arm,
        stage=key,
        endpoint=pin,
        plan=plan.PLAN,
        shards=plan.d11.SHARDS,
        dataset=info["dataset"],
        source=info["source"],
        git=info["git"],
        split=data.plan.SPLIT_SHA,
    )


def forecast(a, proc, device, catalog, info):
    from . import forge_forecast, forge_score, large_eval_core

    start = perf_counter(), process_time()
    check = a.task == "check"
    key = "F1" if check else a.experiment
    if check:
        base, row, pin = plan.parent_files(a.arm, "F1")
        p, _ = train.ck.restore(base, row)
        prev, old = old_forecast(a.arm)
        sites = (data.FIRST_DEV,)
    else:
        p, _, pin = train.terminal(a, info, key)
        sites = data.plan.DEV
    rows, baseline = forge_score.references(a.root)
    verify(baseline == plan.history()["history"], "reference epoch")
    b = binding(info, a.arm, key, pin)
    folder = a.output / (a.arm + "-" + key) / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "release").exists():
        existing, token = store.sealed(folder / "release")
        verify(existing["binding"] == b and set(existing["sites"]) == set(sites), "stale forecast")
        print("skip evaluation", token, flush=True)
        return
    runner = (large_eval_core.Runner if a.arm == "m96" else forge_forecast.Runner)(p, pool.norm(catalog))
    tokens, seen, controls = {}, set(), {}
    counts = dict.fromkeys(old_eval.MODES, 0)
    speed = {mode: [] for mode in counts}
    for i, s in enumerate(sites, 1):
        tokens[s], pred = old_eval.one(a, folder / s, s, rows[s], runner, b, seen)
        if check:
            expect = old_eval.read_site(prev / s, old["sites"][s], old["binding"], s, rows[s])
            sample = {s: dict(rows[s], models={**rows[s]["models"], a.arm + "-F1": pred})}
            panels, files = scoring.tables(sample)
            verify(files["metrics"] and panels["own/" + a.arm + "-F1/compact/strict"]["common"] == [s], "score entry")
        for mode, item in pred.items():
            if "annual" in item:
                counts[mode] += 1
                speed[mode].append(item["wall"])
            if check:
                controls[mode] = prior.compare(item["annual"], expect[mode]["annual"])
                prior.compare(item["negative_days"], expect[mode]["negative_days"], exact=True)
        print("forecast", a.arm, key, i, s, counts, round(perf_counter() - start[0], 2), flush=True)
    runtime.finish(info)
    result = dict(
        runtime=info,
        binding=b,
        sites=tokens,
        success=counts,
        median_s={k: median(v) if v else None for k, v in speed.items()},
        old=baseline,
        checks=controls,
        memory=memory(proc, device),
        **store.elapsed(start),
    )
    print("evaluated", a.arm, key, train.seal(folder / "release", result), counts, controls, flush=True)


def own_forecast(a, info, arm, key, rows):
    a.arm = arm
    fit = train.home(a, key)
    result, pin = store.sealed(fit / "release")
    parent = plan.PARENT[key]
    if key == "F3":
        prev, old_pin = store.sealed(train.home(a, "F2") / "release")
        count = prev["adam"]
    else:
        _, terminal, old_pin = plan.parent_files(arm, parent)
        count = terminal["step"] if key == "F2" else 0
    cfg = result["config"]
    signature = train.signature(a, info, key, old_pin, count)
    verify({k: v for k, v in cfg.items() if k not in ("start_weights", "start_adam")} == signature, "scoring source")
    records, link, step = train.cursor(fit, cfg, a.index, a.reader.lookup)
    verify(
        len(records) == 91
        and step == result["adam"]
        and link == result["last"]
        and train.fit.summarize(records) == result["summary"]
        and not result["pilot"],
        "not a full training endpoint",
    )
    folder = fit.parent / "eval"
    r, token = store.sealed(folder / "release")
    verify(
        r["binding"] == binding(info, arm, key, pin)
        and set(r["sites"]) == set(rows)
        and r["old"] == plan.history()["history"],
        "wrong development links",
    )
    return folder, r, token, result, pin, records


def append_training(files, name, config, summary, records, wall, adam):
    files["training"].append(
        dict(
            model=name,
            seed=config["seed"],
            years=config["schedule"][0],
            initial=config.get("initial", 0),
            adam=adam,
            loss=summary["mean_loss"],
            seen=summary["seen"],
            stations=summary["full_update"],
            opportunities=summary["opportunities"],
            updates=summary["step"],
            rejected=",".join(map(str, summary["failed_batches"])),
            station_days=summary["station_days"],
            cpu_batches_s=summary["cpu_all_batches_s"],
            wall_batches_s=summary["wall_all_batches_s"],
            read_s=summary["read_s"],
            peak_mib=summary["peak_mib"],
            last_session_s=wall,
        )
    )
    for row in records:
        (ev,) = row["records"]
        for i, s in enumerate(row["sites"]):
            files["coverage"].append(
                dict(
                    model=name,
                    batch=row["batch"],
                    site=s,
                    updated=row["updates"],
                    step=row["step"],
                    days=ev["end"] if ev["updated"] else 0,
                    loss=ev["loss"][i] if ev["updated"] else None,
                    rejection=ev.get("failure", ""),
                    wall_batch_s=row["wall_s"],
                )
            )


def score(a, info):
    from . import forge_score

    t = perf_counter(), process_time()
    rows, baseline = forge_score.references(a.root)
    verify(
        len(rows) == 68
        and set(rows) == set(data.plan.DEV)
        and baseline == plan.history()["history"]
        and sum("annual" in r["native"] for r in rows.values()) == 18
        and sum("annual" in r["compact"] for r in rows.values()) == 63,
        "reference denominators",
    )
    inputs = {scoring.CONTROL: baseline}
    endpoints = {}
    files = {"training": [], "coverage": []}
    for arm in pool.ARMS:
        j = arm + "-J"
        inputs[j] = forge_score.read_model(a.root, rows, j, info["dataset"])
        verify(inputs[j] == plan.history()["score_inputs"][j], "J control")
        for key in ("F1", *plan.EPOCH):
            name = arm + "-" + key
            if key == "F1":
                folder, ev = old_forecast(arm)
                token = plan.history()["score_inputs"][arm + "-F"]
                base, last, fit_pin = plan.parent_files(arm, key)
                result = data.sealed(base, fit_pin)
                records, link = train.ck.chain(base, result["config"])
                verify(
                    len(records) == 91 and result["last"] == link and train.fit.summarize(records) == result["summary"],
                    "F1 training ledger",
                )
                count = last["step"]
            else:
                if not (a.output / name / "eval/release/complete.json").is_file():
                    continue
                folder, ev, token, result, fit_pin, records = own_forecast(a, info, arm, key, rows)
                count = result["adam"]
            append_training(files, name, result["config"], result["summary"], records, result["wall_s"], count)
            inputs[name] = token
            endpoints[name] = fit_pin
            ok = dict.fromkeys(old_eval.MODES, 0)
            for s, v in ev["sites"].items():
                pred = old_eval.read_site(folder / s, v, ev["binding"], s, rows[s])
                rows[s]["models"][name] = pred
                for mode, y in pred.items():
                    ok[mode] += int("annual" in y)
            verify(ok == ev["success"], "different gate counts")
    panels, stats = scoring.tables(rows)
    files.update(stats)
    verify(len(files["stations"]) == 68 * 4 * len(inputs), "lost development site")
    runtime.finish(info)
    dest = a.output / ("scores-" + str(a.job))
    tmp = a.output / ("scoring-" + str(time_ns()))
    tmp.mkdir()
    digest = {k: forge_score.tsv(tmp / (k + ".tsv"), v) for k, v in files.items()}
    r = dict(
        runtime=info,
        plan=plan.PLAN,
        inputs=inputs,
        endpoints=endpoints,
        panels=panels,
        tables=digest,
        **store.elapsed(t),
    )
    pin = store.seal(tmp, r)
    verify(not dest.exists() and not dest.is_symlink(), "score collision")
    tmp.rename(dest)
    verify(data.sealed(dest, pin)["tables"] == digest, "score receipt")
    for k, h in digest.items():
        data.checked(dest / (k + ".tsv"), h)
    print("scored", pin, sorted(inputs), len(panels), flush=True)
    for x in files["changes"]:
        if (
            x["scope"] == "D11"
            and x["mode"] == "strict"
            and x["reference"] == "compact"
            and x["metric"] == "late_net_abs_AGB"
            and x["before"] == scoring.CONTROL
            and x["after"] == "intraday-F1"
        ):
            print("D11 control", json.dumps(x), flush=True)
