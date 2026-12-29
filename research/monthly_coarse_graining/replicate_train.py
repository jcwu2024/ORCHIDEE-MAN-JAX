"""D13. Keep D10 P and D12 joint updates, with one append-only checkpoint per station batch."""

import json
from time import perf_counter, process_time, time_ns

import numpy as np

from . import canopy_data as data
from . import canopy_train as d11
from . import forge_checkpoint as ck
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import forge_train as fit
from . import replicate_plan as plan
from . import succession_train as d12
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write
from .training_timing import memory


def home(a, key):
    return a.output / plan.name(a.init, a.arm, key) / "fit"


def audit(row, cfg, i, count, link, index, lookup):
    if cfg["stage"] != "P":
        return d12.audit(row, cfg, i, count, link, index, lookup)
    sites = cfg["order"][i - 1]
    expected = {s: index["shards"][lookup[s]]["sha256"] for s in sites}
    verify(
        row["config"] == sha(data.encoded(cfg))
        and row["previous"] == link
        and row["inputs"] == expected
        and row["supplement"] == cfg["supplement"] == plan.EXTRA
        and set(row["conditional"]) == set(sites),
        "P batch provenance",
    )
    for k, event in enumerate(row["records"]):
        verify(event["attempted"] == (k == 0 or row["records"][k - 1]["updated"]), "P carry after rejection")
    return ck.audit(row, sites, "P", i, count)


def cursor(base, cfg, index, lookup):
    rows, link, count = [], None, cfg["initial"]
    for i in range(1, len(cfg["order"]) + 1):
        path = d12.batch_path(base, i)
        if not path.exists():
            break
        raw = path.read_bytes()
        row = json.loads(raw)
        count = audit(row, cfg, i, count, link, index, lookup)
        d12.state_path(base, row)
        rows.append(row)
        link = sha(raw)
    verify(len(list(base.glob("batch-*.json"))) == len(rows), "checkpoint gap")
    return rows, link, count


def f3(arm):
    from . import forge_method, forge_steps
    from .joint_common import fingerprint

    base, row, pin = plan.parent_files(arm)
    original = forge_method.initialize(arm)
    verify(fingerprint(original) == fingerprint(plan.initialize(arm, pool.INIT)), "seed control")
    p, opt = d12.restore(base, row, (original, forge_steps.optimizer("F").init(original)))
    return p, opt, pin


def begin(a, info, key):
    import jax

    from . import forge_steps
    from .joint_common import fingerprint

    prev = plan.PARENT[key]
    if key == "P":
        p = plan.initialize(a.arm, a.init)
        pin = fingerprint({k: v for k, v in p.items() if k != "intraday"})
    elif key == "F4":
        p, opt, pin = f3(a.arm)
    else:
        p, opt, pin = terminal(a, info, prev)
    if key in ("P", "J", "F1"):
        opt = forge_steps.optimizer(key[0]).init(p)
        verify(all(not np.asarray(x).any() for x in jax.tree.leaves(opt)), "Adam must be empty")
    cfg = plan.signature(a, info, key, pin, ck.adam_count(opt))
    cfg.update(start_weights=fingerprint(p), start_adam=fingerprint(opt))
    return p, opt, cfg


def terminal(a, info, key):
    """Check only the required direct parent's full ledger. Each parent signed its own ancestry."""
    from . import forge_steps
    from .joint_common import fingerprint

    base = home(a, key)
    report, pin = store.sealed(base / "release")
    cfg = report["config"]
    expected = plan.signature(a, info, key, cfg["parent"], cfg["initial"])
    verify({k: v for k, v in cfg.items() if k not in ("start_weights", "start_adam")} == expected, "terminal identity")
    if key == "P":
        origin = plan.initialize(a.arm, a.init)
        verify(fingerprint({k: v for k, v in origin.items() if k != "intraday"}) == cfg["parent"], "shared trunk")
    elif key == "F4":
        verify(cfg["parent"] == plan.history()["packages"][a.arm + "-F3"]["fit"], "F3 link")
    else:
        parent, parent_pin = store.sealed(home(a, cfg["parent_stage"]) / "release")
        verify(parent_pin == cfg["parent"] and parent["weights"] == cfg["start_weights"], "parent weights")
        if key not in ("J", "F1"):
            verify(parent["moments"] == cfg["start_adam"] and parent["adam"] == cfg["initial"], "parent moments")
    rows, link, step = cursor(base, cfg, a.index, a.reader.lookup)
    verify(
        not report["pilot"]
        and len(rows) == len(cfg["order"])
        and link == report["last"]
        and fit.summarize(rows) == report["summary"]
        and step == report["adam"] == cfg["initial"] + report["summary"]["step"],
        "incomplete terminal",
    )
    template = plan.initialize(a.arm, a.init)
    p, opt = d12.restore(base, rows[-1], (template, forge_steps.optimizer(key[0]).init(template)))
    verify(report["weights"] == fingerprint(p) and report["moments"] == fingerprint(opt), "restored tensors")
    return p, opt, pin


def prescribed(a, proc, device, cfg, p, opt, i, link, *, short=False):
    """D10 forge_train.fit_batch with the shard reader and D12 receipt format."""
    from jax.experimental import checkify

    from . import forge_steps as steps
    from .joint_common import fingerprint

    start = perf_counter(), process_time()
    sites = cfg["order"][i - 1]
    years, length, count, _, _ = pool.STAGES["P"]
    verify(not short or (a.task == "check" and i in (2, 46)), "test only")
    initial = ck.adam_count(opt)
    rows, hashes = a.reader.prescribed(sites)
    r = dict(
        batch=i,
        sites=sites,
        initial=initial,
        previous=link,
        config=sha(data.encoded(cfg)),
        inputs=hashes,
        supplement=plan.EXTRA,
        conditional={s: fingerprint(row) for s, row in zip(sites, rows, strict=True)},
        controls={s: a.reader.validated[s] for s in sites if s in a.reader.validated},
        job=a.job,
        started=runtime.utc(),
        records=[],
        updates=0,
        read_s=perf_counter() - start[0],
    )
    print("loaded", a.init, a.arm, "P", i, sites, r["read_s"], "Adam", initial, flush=True)
    state, failed = None, False
    for k in range(1 if short else years):
        offset = k * length * count
        x = dict(begin=offset + 1, end=offset + length * count, segments=count, updated=False, attempted=not failed)
        if failed:
            x["failure"] = "missing valid entering state after rejection"
        else:
            try:
                new_p, new_opt, end, details = steps.accumulate(p, opt, a.norm, rows, "P", state, offset)
            except (checkify.JaxRuntimeError, FloatingPointError) as error:
                x["failure"] = str(error)
                failed = True
                print("rejected", i, offset, sites, str(error)[:250], flush=True)
            else:
                verify(details["end"] == x["end"] and np.isfinite(details["loss"]).all(), "P interval")
                p, opt, state = new_p, new_opt, end
                r["updates"] += 1
                x.update(**details, updated=True)
        r["records"].append(x)
        if k in (0, 9, 24, 49):
            print("P", i, k + 1961, r["updates"], perf_counter() - start[0], flush=True)
    r.update(step=ck.adam_count(opt), finished=runtime.utc(), peak=memory(proc, device), **store.elapsed(start))
    if not short:
        audit(r, cfg, i, initial, link, a.index, a.reader.lookup)
    return p, opt, r


def first(a, cfg, row, base):
    prior = a.check / base.parent.name / "fit"
    old = json.loads(d12.batch_path(prior, 1).read_bytes())
    verify(all(old[k] == row[k] for k in ("initial", "step", "updates", "sites", "inputs")), "first group")
    if cfg["stage"] == "P":
        verify(old["conditional"] == row["conditional"], "P inputs")
    errors = {}
    for x, y in zip(old["records"], row["records"], strict=True):
        verify(x["updated"] == y["updated"] and x.get("failure") == y.get("failure"), "failed control")
        if x["updated"]:
            for k in ("loss", "parts", "grad_norm", "step_norm", "diagnostics"):
                errors[k] = max(errors.get(k, 0), d11.compare(x[k], y[k]))
            if cfg["stage"] != "P":
                d11.compare(*(np.asarray(v["diagnostics"])[:, :, [4, 5, 6, 8]] for v in (x, y)), exact=True)
    with (
        np.load(d12.state_path(prior, old), allow_pickle=False) as a1,
        np.load(d12.state_path(base, row), allow_pickle=False) as a2,
    ):
        verify(a1.files == a2.files, "first state")
        for k in a1.files:
            x, y = a1[k], a2[k]
            verify(x.dtype == y.dtype and x.shape == y.shape, "first dtype")
            np.testing.assert_allclose(x, y, atol=1e-8, rtol=0)
            errors["state"] = max(errors.get("state", 0), float(np.max(abs(x - y))))
    return errors


def rehearse(a, proc, device, info, cfg, p, opt, rows, link, t):
    from .joint_common import fingerprint

    base = home(a, a.experiment)
    last, pin = store.sealed(base / "pause")
    proof = d11.proof(p, opt, cfg, rows)
    verify(len(rows) == 1 and cfg == last["config"] and link == last["last"] and proof == last["cursor"], "restore")
    trials = {}
    for i in (2, len(cfg["order"])):
        fun = prescribed if a.experiment == "P" else d12.attempt
        new, moments, r = fun(a, proc, device, cfg, p, opt, i, link, short=i == 2 or a.experiment == "P")
        ev = r["records"][0]
        if ev["updated"]:
            verify(ev["grad_norm"] > 0 and ev["step_norm"] > 0 and r["step"] == proof["adam"] + 1, "trial")
        else:
            verify(fingerprint((p, opt)) == fingerprint((new, moments)), "rejected state")
        path = base / f"trial-{i}"
        path.mkdir()
        token = d12.save(path, r, new, moments)
        verify(fingerprint(d12.restore(path, r, (p, opt))) == fingerprint((new, moments)), "readback")
        trials[str(i)] = dict(sites=r["sites"], event=ev, step=r["step"], token=token)
    verify(cursor(base, cfg, a.index, a.reader.lookup)[1] == link and trials["2"]["event"]["updated"], "trial leak")
    runtime.finish(info)
    result = dict(runtime=info, parent=pin, cursor=proof, trials=trials, **store.elapsed(t))
    print("recovered", base, d12.seal(base / "resumed", result), flush=True)


def train(a, proc, device, catalog, info):
    import jax

    from .joint_common import fingerprint

    t = perf_counter(), process_time()
    key = a.experiment
    base = home(a, key)
    base.mkdir(exist_ok=True, parents=True)
    if (base / "release").exists():
        verify(a.resume and a.task == "full", "unexpected endpoint")
        print("skip sealed", terminal(a, info, key)[2], flush=True)
        return
    p, opt, cfg = begin(a, info, key)
    a.norm = jax.device_put(pool.norm(catalog))
    rows, link, count = cursor(base, cfg, a.index, a.reader.lookup)
    if rows:
        p, opt = d12.restore(base, rows[-1], (p, opt))
    verify(ck.adam_count(opt) == count, "resume count")
    info.update(resumed_batches=len(rows), resumed_steps=count, nn=sum(x.size for x in jax.tree.leaves(p)))
    verify(info["nn"] == plan.PARAMS[a.arm], "architecture")
    print("start", base, len(rows), count, cfg["parent"], flush=True)
    write(base / f"start-{time_ns()}.json", dict(runtime=info, config=cfg))
    if a.mode == "restore":
        return rehearse(a, proc, device, info, cfg, p, opt, rows, link, t)
    pilot = a.task == "check"
    limit = 1 if pilot else len(cfg["order"])
    control = {}
    for i in range(1, limit + 1):
        if i > len(rows):
            fun = prescribed if key == "P" else d12.attempt
            p, opt, row = fun(a, proc, device, cfg, p, opt, i, link)
            link = d12.save(base, row, p, opt)
            rows.append(row)
            summary = fit.summarize(rows)
            write(base / "progress.json", dict(last=link, adam=row["step"], **summary))
            print(
                "committed",
                a.init,
                a.arm,
                key,
                i,
                summary["seen"],
                summary["full_update"],
                row["step"],
                round(row["wall_s"], 2),
                round(summary["peak_mib"]),
                runtime.utc(),
                flush=True,
            )
        if not pilot and i == 1 and key in ("P", "F4") and a.init in (17, pool.INIT):
            control = first(a, cfg, rows[0], base)
            print("first control", control, flush=True)
        if i == 3:
            verify(any(x["updates"] for x in rows[:3]), "three initial rejections")
    runtime.finish(info)
    recovered, last, step = cursor(base, cfg, a.index, a.reader.lookup)
    summary = fit.summarize(recovered)
    verify(
        len(recovered) == limit
        and last == link
        and summary == fit.summarize(rows)
        and step == cfg["initial"] + summary["step"] == ck.adam_count(opt)
        and pool.catalog(a.root, info["dataset"])[0]["norm"] == catalog["norm"],
        "terminal recovery",
    )
    result = dict(
        runtime=info,
        config=cfg,
        summary=summary,
        last=link,
        adam=step,
        weights=fingerprint(p),
        moments=fingerprint(opt),
        control=control,
        pilot=pilot,
        **store.elapsed(t),
    )
    if pilot:
        result["cursor"] = d11.proof(p, opt, cfg, rows)
        if key == "P":
            result["also_checked"] = {str(k): fingerprint(plan.initialize(a.arm, k)) for k in plan.SEEDS}
            result["trunks"] = {
                str(k): fingerprint({u: v for u, v in plan.initialize(a.arm, k).items() if u != "intraday"})
                for k in plan.SEEDS
            }
    else:
        verify(sorted(summary["coverage"]) == sorted(pool.pool()), "missing station")
        if key == "P":
            verify({s for r in rows for s in r["controls"]} == set(a.reader.extra["controls"]), "missing checks")
    print("sealed", base, d12.seal(base / ("pause" if pilot else "release"), result), step, flush=True)
