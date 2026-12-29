"""D14 G2/G3. The only scientific change from the paired F2/F3 runs is the growth term."""

import json
from dataclasses import replace
from statistics import median
from time import perf_counter, process_time, time_ns

import numpy as np

from . import canopy_data as data
from . import canopy_eval as evaluation
from . import forge_checkpoint as ck
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import sapling_plan as plan
from . import succession_plan as ancestors
from . import succession_score as scoring
from . import succession_train as receipt
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .joint_common import fingerprint

CONTRACT = "18e976c0db3fc4e8b7ad1b0f84055b20f97923c4c7782c0a3e6dda562116995e"
PARENTS = {
    (17, "m96"): "0eae4ba5da4deae6ccd5d895e9d958f656bbf905894f4eceda6080177608b756",
    (17, "intraday"): "a55c0bf0f2b3a9b876a0cb82030a6ec1a0c70353c2c6761671fd7a99f3780a4d",
    (71, "m96"): "4efa2829bfe60ebc94e05c6e0b8a9afc1c08eae1cd5b97495741e8f66676c7e3",
    (71, "intraday"): "4aeb20bb5239cdb75ef7c44ef25aa9ea9c88c875429f2d0a6528862626ebd36b",
}
PAIRS = tuple((s, arm) for s in (43, 17, 71) for arm in pool.ARMS)


def name(seed, arm, number):
    verify((seed, arm) in PAIRS and number in (2, 3), "paired treatment")
    return f"s{seed}-{arm}-G{number}"


def origin(seed, arm):
    """Use completed training runs only. Keep the nonzero and occasionally short Adam count."""
    from . import forge_steps

    if seed == 43:
        base, row, pin = ancestors.parent_files(arm, "F1")
        p, opt = ck.restore(base, row)
    else:
        pin = PARENTS[seed, arm]
        base = plan.d13.OUT / "seeds-01" / plan.d13.name(seed, arm, "F1") / "fit"
        rec = data.sealed(base / "release", pin)
        cfg = rec["config"]
        verify(
            not rec["pilot"]
            and cfg["arm"] == arm
            and cfg["init"] == seed
            and cfg["git"] == plan.TRAINING_SOURCE
            and cfg["experiment"] == "F1"
            and cfg["parent"] == plan.PINS[arm, seed]
            and cfg["dataset"] == ancestors.history()["dataset"]
            and cfg["shards"] == ancestors.d11.SHARDS
            and cfg["split"] == data.plan.SPLIT_SHA
            and cfg["order"] == pool.groups("F")[1]
            and rec["summary"]["seen"] == 363,
            "F1 parent",
        )
        raw = receipt.batch_path(base, 91).read_bytes()
        row = json.loads(raw)
        verify(
            sha(raw) == rec["last"] and row["config"] == sha(data.encoded(cfg)) and row["step"] == rec["adam"],
            "F1 checkpoint binding",
        )
        p = plan.initialize(arm, seed)
        p, opt = receipt.restore(base, row, (p, forge_steps.optimizer("F").init(p)))
        verify(rec["weights"] == fingerprint(p) and rec["moments"] == fingerprint(opt), "F1 array binding")
    verify(ck.adam_count(opt) == (90 if (seed, arm) in ((43, "m96"), (17, "intraday")) else 91), "true F1 optimizer")
    return p, opt, pin


def schedule(number, check, seed):
    s = plan.d13.schedule("F" + str(number))
    if check:
        # Real first group and exact three-site tail in separate bounded processes.
        s["order"] = [s["order"][-1 if seed == 43 else 0]]
    return s


def config(a, info, number, parent, p, opt):
    return dict(
        init=a.init,
        arm=a.arm,
        experiment="G" + str(number),
        parent=parent,
        pilot=a.check,
        **schedule(number, a.check, a.init),
        plan=CONTRACT,
        physics=pool.PHYSICS,
        dataset=info["dataset"],
        shards=ancestors.d11.SHARDS,
        split=data.plan.SPLIT_SHA,
        source=info["source"],
        git=info["git"],
        run=a.output.name,
        initial=ck.adam_count(opt),
        start_weights=fingerprint(p),
        start_moments=fingerprint(opt),
        platform={k: info[k] for k in ("jax", "jaxlib", "optax", "numpy", "version", "x64", "backend")},
    )


def parent_state(a, info, number):
    p, opt, pin = origin(a.init, a.arm) if number == 2 else endpoint(a, info, 2)
    return p, opt, config(a, info, number, pin, p, opt)


def endpoint(a, info, number):
    base = a.output / name(a.init, a.arm, number) / "fit"
    r, pin = store.sealed(base / "release")
    p, opt, cfg = parent_state(a, info, number)
    verify(r["config"] == cfg and r["pilot"] == a.check, "fit signature")
    rows, link, step = receipt.cursor(base, cfg, a.index, a.reader.lookup)
    verify(
        len(rows) == len(cfg["order"])
        and link == r["last"]
        and step == r["adam"] == cfg["initial"] + r["updates"]
        and r["coverage"] == sum(cfg["order"], []),
        "incomplete fit",
    )
    p, opt = receipt.restore(base, rows[-1], (p, opt))
    verify(fingerprint(p) == r["weights"] and fingerprint(opt) == r["moments"], "optimizer or weight drift")
    return p, opt, pin


def train(a, info, catalog):
    import jax

    from . import sapling_bench as bench
    from . import sapling_cycle as cycle

    start = perf_counter(), process_time()
    number = a.number
    key = name(a.init, a.arm, number)
    base = a.output / key / "fit"
    base.mkdir(exist_ok=True, parents=True)
    if (base / "release").exists():
        verify(a.resume, "existing fit")
        print("sealed", endpoint(a, info, number)[2], flush=True)
        return
    p, opt, cfg = parent_state(a, info, number)
    if a.check:
        info["parents"] = {
            f"s{s}-{arm}": dict(pin=h, weights=fingerprint(w), moments=fingerprint(m), count=ck.adam_count(m))
            for s, arm in PAIRS
            if (s == 43) == (a.init == 43)
            for w, m, h in [origin(s, arm)]
        }
    rows, link, step = receipt.cursor(base, cfg, a.index, a.reader.lookup)
    if rows:
        verify(a.resume, "existing batches")
        p, opt = receipt.restore(base, rows[-1], (p, opt))
    norm = jax.device_put(pool.norm(catalog))
    timings = {}
    timer = bench.Timers(timings)
    sig = sha(data.encoded(cfg))
    spec = replace(plan.stage("F", 1), epoch=number, shuffle=cfg["seed"])
    for i in range(len(rows) + 1, len(cfg["order"]) + 1):
        sites = cfg["order"][i - 1]
        tick = perf_counter()
        examples, pins = a.reader.read(sites)
        read_s = perf_counter() - tick
        print("read", key, i, sites, round(read_s, 2), flush=True)
        proof = [] if a.check else None
        q, m, _, batch = cycle.advance(
            spec,
            50,
            examples,
            p,
            opt,
            norm,
            timer,
            parallel=False,
            n=1,
            hidden=96,
            growth=True,
            prefetch=True,
            proof=proof,
        )
        del examples
        (event,) = batch["intervals"]
        updated = bool(event["updated"][0])
        segments = batch["segments"]
        ev = dict(begin=1, end=18250, segments=50, updated=updated, attempted=True, clock=segments[-1]["clock"])
        if updated:
            verify(
                len(segments) == 50
                and len(batch["anchors"]) == 10
                and all(
                    x["weight"] == float((u + 1) % 5 == 0) and x["clock"] == (u + 1) * 365 * 48
                    for u, x in enumerate(segments)
                ),
                "growth calendar",
            )
            annual = np.asarray([x["loss"][0] for x in segments])
            ev.update(
                loss=annual.mean(0).tolist(), grad_norm=event["grad_norm"][0][0], step_norm=event["step_norm"][0][0]
            )
            verify(
                np.isfinite(annual).all() and annual.shape == (50, len(sites)) and ev["clock"] == 876000, "batch values"
            )
            if a.check:
                verify(
                    [x["year"] for x in proof] == [5, 50]
                    and proof[-1]["parameter_effect"]["norm"] > 0
                    and all(x["added_gradient"]["norm"] > 0 and x["unchanged_state"] for x in proof),
                    "inactive loss",
                )
        else:
            ev["failure"] = next((s["reasons"][0] for s in segments if s["reasons"][0]), "nonfinite Adam step")
            verify(fingerprint((p, opt)) == fingerprint((q, m)), "rejected step changed state")
        row = dict(
            job=a.job,
            sites=sites,
            inputs=pins,
            batch=i,
            config=sig,
            previous=link,
            initial=step,
            step=ck.adam_count(m),
            updates=int(updated),
            read_s=read_s,
            records=[ev],
            detail=batch,
            proof=proof,
            wall_s=perf_counter() - tick,
        )
        step = receipt.audit(row, cfg, i, step, link, a.index, a.reader.lookup)
        link = receipt.save(base, row, q, m)
        rows.append(row)
        p, opt = q, m
        print("committed", key, i, step, link, "elapsed", round(perf_counter() - start[0], 1), flush=True)
        verify(not (i == 3 and step == cfg["initial"]), "first three batches rejected")
    verify(len(rows) == len(cfg["order"]) and step > cfg["initial"], "no endpoint")
    trained = [s for row in rows if row["updates"] for s in row["sites"]]
    runtime.finish(info)
    r = dict(
        config=cfg,
        runtime=info,
        pilot=a.check,
        last=link,
        adam=step,
        updates=step - cfg["initial"],
        coverage=sum([v["sites"] for v in rows], []),
        trained=trained,
        timings=timings,
        failures={str(v["batch"]): v["records"][0]["failure"] for v in rows if not v["updates"]},
        weights=fingerprint(p),
        moments=fingerprint(opt),
        **store.elapsed(start),
    )
    saved = receipt.seal(base / "release", r)
    verify(saved == endpoint(a, info, number)[2], "fit readback")
    print("sealed", key, saved, len(trained), flush=True)


def evaluate(a, info, catalog):
    import jax
    import psutil

    from . import forge_forecast, forge_score, large_eval_core
    from .training_timing import memory

    t = perf_counter(), process_time()
    key = name(a.init, a.arm, a.number)
    p, opt, pin = endpoint(a, info, a.number)
    body = dict(
        endpoint=pin,
        weights=fingerprint(p),
        moments=fingerprint(opt),
        plan=CONTRACT,
        pilot=a.check,
        arm=a.arm,
        init=a.init,
        stage=key,
        source=info["source"],
        dataset=info["dataset"],
        split=data.plan.SPLIT_SHA,
        git=info["git"],
        shards=ancestors.d11.SHARDS,
    )
    rows, control = forge_score.references(a.root)
    verify(
        control == ancestors.history()["history"]
        and len(rows) == 68
        and set(rows) == set(data.plan.DEV)
        and sum("annual" in row["native"] for row in rows.values()) == 18
        and sum("annual" in row["compact"] for row in rows.values()) == 63,
        "reference denominator",
    )
    sites = (data.FIRST_DEV,) if a.check else data.plan.DEV
    folder = a.output / key / "eval"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "release").exists():
        report, token = store.sealed(folder / "release")
        verify(a.resume and report["binding"] == body and set(report["sites"]) == set(sites), "unexpected evaluation")
        for k, h in report["tables"].items():
            data.checked(folder / "release" / (k + ".tsv"), h)
        print("sealed eval", key, token, flush=True)
        return
    runner = (large_eval_core.Runner if a.arm == "m96" else forge_forecast.Runner)(p, pool.norm(catalog))
    seen = set()
    tokens = {}
    counts = dict.fromkeys(evaluation.MODES, 0)
    speed = {k: [] for k in counts}
    for i, s in enumerate(sites, 1):
        tokens[s], pred = evaluation.one(a, folder / s, s, rows[s], runner, body, seen)
        rows[s]["models"] = {key: pred}
        for mode, item in pred.items():
            if "annual" in item:
                counts[mode] += 1
                speed[mode].append(item["wall"])
        print("forecast", key, i, s, counts, round(perf_counter() - t[0], 1), flush=True)
    _, tables = scoring.tables({s: rows[s] for s in sites})
    verify(len(tables["stations"]) == len(sites) * 4, "station loss")
    temp = folder / f"pending-release-{time_ns()}"
    temp.mkdir()
    pins = {k: forge_score.tsv(temp / (k + ".tsv"), vs) for k, vs in tables.items() if vs}
    runtime.finish(info)
    result = dict(
        binding=body,
        runtime=info,
        success=counts,
        sites=tokens,
        tables=pins,
        old=control,
        median_s={k: median(v) if v else None for k, v in speed.items()},
        memory=memory(psutil.Process(), jax.devices()[0]),
        **store.elapsed(t),
    )
    saved = store.seal(temp, result)
    verify(data.sealed(temp, saved)["tables"] == pins, "score readback")
    for k, pin in pins.items():
        data.checked(temp / (k + ".tsv"), pin)
    temp.rename(folder / "release")
    print("evaluated", key, saved, counts, flush=True)
