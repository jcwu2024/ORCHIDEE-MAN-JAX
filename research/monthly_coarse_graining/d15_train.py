"""A D15 epoch. Resume only at a verified batch boundary, without restarting a tree mid-life."""

from dataclasses import asdict, replace
from statistics import fmean
from time import perf_counter, time_ns

import numpy as np

from . import canopy_data as data
from . import d15_plan as plan
from . import forge_checkpoint as ck
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import replicate_inputs as extra
from . import succession_plan as prior
from . import succession_train as ledger
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .joint_common import fingerprint


def rate(spec):
    return plan.Cosine() if spec.phase == "A" else spec.rate


def template(spec):
    from .sapling_step import optimizer

    p = plan.old.initialize(plan.ARM, plan.INIT)
    return p, optimizer(rate(spec)).init(p)


def validate(row, cfg, i, step, previous, index, lookup):
    """Validate the prefix of accepted intervals. Later intervals cannot use a failed carry."""
    sites = cfg["order"][i - 1]
    spec = cfg["schedule"]
    d = row["detail"]
    verify(
        row["batch"] == i
        and row["sites"] == sites
        and row["initial"] == step
        and row["inputs"] == {s: index["shards"][lookup[s]]["sha256"] for s in sites}
        and row["previous"] == previous
        and row["config"] == sha(data.encoded(cfg)),
        "batch link",
    )
    phase = spec["phase"]
    if phase == "P":
        verify(set(row["conditional"]) == set(sites) and cfg["supplement"] == plan.old.d13.EXTRA, "P channels")
    n = spec["years"] // spec["step_years"]
    length = spec["step_years"] * 365 // spec["detach_days"]
    verify(
        d["phase"] == phase
        and d["epoch"] == spec["epoch"]
        and d["years"] == spec["years"]
        and d["rate"] == (str(plan.Cosine()) if phase == "A" else spec["rate"])
        and len(d["intervals"]) == n == d["opportunities"]
        and d["stations"] == len(sites)
        and d["begin_count"] == [step],
        "wrong schedule",
    )
    done = row["updates"]
    verify(
        0 <= done <= n
        and d["step_count"] == [done]
        and d["end_count"] == [step + done]
        and row["step"] == step + done
        and len(d["segments"]) == min(done + 1, n) * length,
        "update coverage",
    )
    for j, event in enumerate(d["intervals"], 1):
        verify(event["year"] == j * spec["step_years"] and event["updated"] == [j <= done], "invalid carry")
        if j <= done:
            verify(
                event["learning_rate"] == (plan.learning_rate(step + j - 1) if phase == "A" else spec["rate"]),
                "learning rate clock",
            )
            verify(
                event["count"] == [step + j]
                and event["segments"] == length
                and np.isfinite([event["grad_norm"][0][0], event["step_norm"][0][0]]).all(),
                "Adam",
            )
    used = []
    for j, part in enumerate(d["segments"]):
        verify(
            part["weight"] == 0
            and part["offset"] == j * spec["detach_days"]
            and part["cold"] == (j == 0)
            and part["index"] == j + 1,
            "clock or loss",
        )
        if j >= done * length:
            continue
        x = np.asarray(part["loss"][0])
        verify(x.shape == (len(sites),) and np.isfinite(x).all() and part["alive"] == [True], "invalid loss")
        if phase != "P":
            z = np.asarray(part["balance"][0])
            verify(
                part["clock"] == (j + 1) * 17520 and z.shape == (len(sites),) and np.max(abs(z)) < 1e-8,
                "autonomous clock or carbon",
            )
        used.extend(x.tolist())
    if done < n:
        verify(
            any(v["reasons"][0] for v in d["segments"]) or d["intervals"][done]["numerical_reject"] == [True],
            "missing refusal reason",
        )
    verify(row["loss"] == (fmean(used) if used else None), "loss readback")
    return step + done


def cursor(root, cfg, a):
    rows, previous, step = [], None, cfg["initial"]
    for i in range(1, len(cfg["order"]) + 1):
        path = ledger.batch_path(root, i)
        if not path.is_file():
            break
        row = plan.jread(path)
        step = validate(row, cfg, i, step, previous, a.index, a.reader.lookup)
        ledger.state_path(root, row)
        rows.append(row)
        previous = pool.digest(path)
    verify(len(list(root.glob("batch-*.json"))) == len(rows), "checkpoint gap")
    verify(len(rows) < 3 or any(r["updates"] for r in rows[:3]), "first three batches rejected")
    return rows, previous, step


def load(a, key):
    """Use the signed last batch of this campaign, never a historical endpoint."""
    base = a.root_run / key / "fit"
    rec, pin = store.sealed(base / "release")
    cfg = rec["config"]
    spec, order = plan.schedule(key, a.pilot)
    verify(
        cfg["identity"] == a.identity
        and cfg["key"] == key
        and cfg["schedule"] == asdict(spec)
        and cfg["order"] == order
        and cfg["run"] == a.root_run.name
        and cfg["pilot"] == a.pilot,
        "foreign fit",
    )
    parent = plan.prev(key, a.pilot)
    if parent:
        prev, tok = store.sealed(a.root_run / parent / "fit/release")
        verify(cfg["parent"] == tok and cfg["weights"] == prev["weights"], "changed parent")
        if parent[0] == key[0]:
            verify(cfg["moments"] == prev["moments"] and cfg["initial"] == prev["adam"], "optimizer reset")
        else:
            verify(cfg["initial"] == 0, "stage reset")
    else:
        verify(cfg["parent"] is None and cfg["initial"] == 0 and cfg["weights"] == a.identity["random"], "P origin")
    rows, last, step = cursor(base, cfg, a)
    verify(
        len(rows) == len(order)
        and last == rec["last"]
        and rec["adam"] == step
        and rec["updates"] == step - cfg["initial"]
        and rec["summary"] == summary(rows, spec),
        "fit receipt",
    )
    p, m = ledger.restore(base, rows[-1], template(spec))
    if spec.phase == "A":
        verify(int(m[1][1].count) == step, "terminal learning rate counter")
    verify(fingerprint(p) == rec["weights"] and fingerprint(m) == rec["moments"], "restored tensors")
    return p, m, pin


def summary(rows, spec):
    n = spec.years // spec.step_years
    updates = {s: row["updates"] for row in rows for s in row["sites"]}
    weights = [(len(r["sites"]) * r["updates"], r["loss"]) for r in rows if r["updates"]]
    total = sum(w for w, _ in weights)
    return dict(
        seen=len(updates),
        trained=sum(x > 0 for x in updates.values()),
        complete=sum(x == n for x in updates.values()),
        coverage=updates,
        opportunities=n * len(rows),
        rejected=sum(n - r["updates"] for r in rows),
        station_years=total * spec.step_years,
        loss=sum(w * y for w, y in weights) / total if total else None,
        batches=len(rows),
        read_s=sum(x["read_s"] for x in rows),
        wall_s=sum(x["wall_s"] for x in rows),
        peak_mib=max(x["detail"]["memory"]["peak_mib"] for x in rows),
    )


def compare_first(a, base, row):
    """D15 check uses exactly this fresh first batch. No pilot parameters enter training."""
    trial = a.root_run.parent / a.trial / "P1" / "fit"
    doc = data.sealed(trial / "release", a.ready["stages"]["P1"])
    verify(doc["last"] == pool.digest(ledger.batch_path(trial, 1)), "pilot chain")
    ref = plan.jread(ledger.batch_path(trial, 1))
    verify(
        all(row[k] == ref[k] for k in ("initial", "step", "sites", "inputs", "conditional", "updates")),
        "first P batch mismatch",
    )
    with (
        np.load(ledger.state_path(base, row), allow_pickle=False) as new,
        np.load(ledger.state_path(trial, ref), allow_pickle=False) as old,
    ):
        verify(new.files == old.files, "old state template")
        for k in new.files:
            np.testing.assert_allclose(new[k], old[k], atol=1e-8, rtol=0)
    print("first P production update verified", flush=True)


def train(a, catalog, info):
    import jax

    from . import sapling_bench, sapling_cycle, sapling_step

    key = a.key
    base = a.root_run / key / "fit"
    base.mkdir(parents=True, exist_ok=True)
    spec, order = plan.schedule(key, a.pilot)
    parent = plan.prev(key, a.pilot)
    if parent:
        p, m, pin = load(a, parent)
        if parent[0] != key[0]:
            m = sapling_step.optimizer(rate(spec)).init(p)
    else:
        p, m = template(spec)
        pin = None
        verify(fingerprint(p) == a.identity["random"], "fresh initialization")
    if not parent or parent[0] != key[0]:
        verify(all(not np.asarray(x).any() for x in jax.tree.leaves(m)), "nonzero fresh optimizer")
    cfg = dict(
        key=key,
        identity=a.identity,
        pilot=a.pilot,
        run=a.root_run.name,
        schedule=asdict(spec),
        order=order,
        parent=pin,
        initial=ck.adam_count(m),
        weights=fingerprint(p),
        moments=fingerprint(m),
        supplement=plan.old.d13.EXTRA if spec.phase == "P" else None,
    )
    rows, link, count = cursor(base, cfg, a)
    if rows:
        p, m = ledger.restore(base, rows[-1], (p, m))
        if not a.pilot and key == "P1":
            compare_first(a, base, rows[0])
    verify(count == ck.adam_count(m), "restore offset")
    if spec.phase == "A":
        verify(int(m[1][1].count) == count, "restored schedule")
    if a.action == "pause":
        verify(a.pilot and key == "A1" and not rows, "only the disposable pilot can pause")
    if a.pilot and key == "A1" and a.action == "fit":
        verify(len(rows) == 1 and count == 2 and order[1] == plan.STAGES["A1"].order()[-1], "pilot resume cursor")
    if (base / "release").is_dir():
        return load(a, key)[2]
    info.update(restored=len(rows), initial_adam=count)
    plan.publish(base / f"start-{time_ns()}.json", dict(runtime=info, config=cfg))
    norm = jax.device_put(pool.norm(catalog))
    timings = {}
    timer = sapling_bench.Timers(timings)
    sig = sha(data.encoded(cfg))
    for i in range(len(rows) + 1, len(order) + 1):
        sites = order[i - 1]
        t = perf_counter()
        if spec.phase == "P":
            examples, pins = a.reader.prescribed(sites)
            conditional = {s: fingerprint(row) for s, row in zip(sites, examples, strict=True)}
            controls = {s: a.reader.validated[s] for s in sites if s in a.reader.validated}
        else:
            examples, pins = a.reader.read(sites)
            conditional, controls = {}, {}
        read_s = perf_counter() - t
        q, opt, _, detail = sapling_cycle.advance(
            replace(spec, rate=rate(spec)),
            spec.years,
            examples,
            p,
            m,
            norm,
            timer,
            parallel=False,
            n=1,
            hidden=96,
            growth=False,
            prefetch=True,
        )
        del examples
        if spec.phase == "A":
            detail["rate"] = str(detail["rate"])
            verify(int(opt[1][1].count) == ck.adam_count(opt), "schedule and Adam diverged")
        done = detail["step_count"][0]
        for offset, event in enumerate(detail["intervals"][:done]):
            event["learning_rate"] = plan.learning_rate(count + offset) if spec.phase == "A" else spec.rate
        used = done * spec.step_years * 365 // spec.detach_days
        loss = fmean(x for r in detail["segments"][:used] for x in r["loss"][0]) if used else None
        if not done:
            verify(fingerprint((p, m)) == fingerprint((q, opt)), "rejected batch mutated")
        row = dict(
            job=a.job,
            sites=sites,
            inputs=pins,
            conditional=conditional,
            controls=controls,
            batch=i,
            config=sig,
            previous=link,
            initial=count,
            updates=done,
            step=ck.adam_count(opt),
            loss=loss,
            detail=detail,
            read_s=read_s,
            wall_s=perf_counter() - t,
            utc=runtime.utc(),
        )
        count = validate(row, cfg, i, count, link, a.index, a.reader.lookup)
        link = ledger.save(base, row, q, opt)
        if key == "P1" and i == 1 and not a.pilot:
            compare_first(a, base, row)
        rows.append(row)
        p, m = q, opt
        print(
            "saved",
            key,
            i,
            "step",
            count,
            "updates",
            done,
            "loss",
            loss,
            "seconds",
            round(row["wall_s"], 2),
            flush=True,
        )
        verify(i != 3 or count > cfg["initial"], "first three batches rejected")
        if a.action == "pause":
            return link
    result = summary(rows, spec)
    verify(count > cfg["initial"] and result["seen"] == sum(map(len, order)), "empty or missing coverage")
    if not a.pilot:
        verify(set(result["coverage"]) == set(pool.pool()), "station scope")
        if spec.phase == "P":
            verify({s for r in rows for s in r["controls"]} == set(a.reader.extra["controls"]), "P checks")
    else:
        verify(
            result["complete"] == result["seen"]
            and all(
                u["grad_norm"][0][0] > 0 and u["step_norm"][0][0] > 0
                for row in rows
                for u in row["detail"]["intervals"]
            ),
            "preflight did not exercise real updates",
        )
    runtime.finish(info)
    doc = dict(
        config=cfg,
        runtime=info,
        summary=result,
        last=link,
        adam=count,
        updates=count - cfg["initial"],
        weights=fingerprint(p),
        moments=fingerprint(m),
        timings=timings,
    )
    sealed = ledger.seal(base / "release", doc)
    verify(load(a, key)[2] == sealed, "failed to restore endpoint")
    print("fit", key, sealed, result["trained"], count, result["loss"], flush=True)
    return sealed


def reader(index, catalog, phase):
    if phase == "P":
        return extra.Reader(prior.HOME, index, catalog, plan.old.d13.TP / extra.SUPPLEMENT, plan.old.d13.EXTRA)
    return prior.Reader(prior.HOME, index, catalog)
