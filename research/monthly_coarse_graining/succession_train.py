"""D12. A batch signs its own arrays before the next batch is allowed to start."""

import json
from time import perf_counter, process_time, time_ns

import numpy as np

from . import canopy_data as data
from . import canopy_train as prior
from . import forge_checkpoint as ck
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import forge_train as fit
from . import shared_fit
from . import succession_plan as plan
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write
from .training_timing import memory


def home(a, key):
    return a.output / (a.arm + "-" + key) / "fit"


def seal(folder, report):
    """Publish the final marker and JSON as one directory, leaving interrupted attempts intact."""
    temp = folder.with_name("pending-" + folder.name + "-" + str(time_ns()))
    temp.mkdir(parents=True)
    token = store.seal(temp, report)
    verify(data.encoded(data.sealed(temp, token)) == data.encoded(report), "receipt readback")
    verify(not folder.exists() and not folder.is_symlink(), "existing release")
    temp.rename(folder)
    return token


def signature(a, info, key, parent, count):
    stage, seed, order = plan.schedule(key)
    return dict(
        arm=a.arm,
        experiment=key,
        stage=stage,
        epoch=plan.EPOCH[key],
        seed=seed,
        order=order,
        schedule=list(pool.STAGES[stage]),
        parent_stage=plan.PARENT[key],
        parent=parent,
        initial=count,
        init=pool.INIT,
        plan=plan.PLAN,
        previous=plan.PREVIOUS,
        dataset=info["dataset"],
        source=info["source"],
        shards=plan.d11.SHARDS,
        split=data.plan.SPLIT_SHA,
        git=info["git"],
        run=a.output.name,
        platform={k: info[k] for k in ("jax", "jaxlib", "optax", "numpy", "version", "backend", "x64", "device")},
    )


def batch_path(base, i):
    return base / f"batch-{i:03}.json"


def state_path(base, row):
    name = row["file"]
    path = base / name
    verify(
        path.parent == base
        and name.startswith("state-%03d-" % row["batch"])
        and name.endswith(".npz")
        and path.resolve() == path,
        "checkpoint path",
    )
    return data.checked(path, row["state"])


def save(base, row, p, opt):
    import jax

    i = row["batch"]
    path = batch_path(base, i)
    verify(
        not path.exists() and not path.is_symlink() and ck.adam_count(opt) == row["step"],
        "already signed or wrong Adam",
    )
    row["file"] = f"state-{i:03}-{time_ns()}.npz"
    target = base / row["file"]
    verify(not target.exists() and not target.is_symlink(), "unexpected state file")
    row["state"] = shared_fit.save_tree(target, (p, opt))
    restored = shared_fit.load_tree(state_path(base, row), row["state"], (p, opt))
    jax.tree.map(np.testing.assert_array_equal, restored, (p, opt))
    tmp = base / f"pending-{i:03}-{time_ns()}.json"
    raw = data.encoded(row)
    with tmp.open("xb") as stream:
        stream.write(raw)
    verify(tmp.read_bytes() == raw and not path.exists(), "batch receipt")
    tmp.rename(path)
    return sha(raw)


def audit(row, cfg, i, count, link, index, lookup):
    sites = cfg["order"][i - 1]
    expected = {s: index["shards"][lookup[s]]["sha256"] for s in sites}
    verify(
        row["config"] == sha(data.encoded(cfg)) and row["previous"] == link and row["inputs"] == expected,
        "batch generation or link",
    )
    count = ck.audit(row, sites, cfg["stage"], i, count)
    (event,) = row["records"]
    verify(
        event["attempted"] and (not event["updated"] or event["clock"] == cfg["schedule"][0] * 365 * 48),
        "station clock",
    )
    return count


def cursor(base, cfg, index, lookup):
    rows, link, count = [], None, cfg["initial"]
    for i in range(1, 92):
        path = batch_path(base, i)
        if not path.exists():
            break
        raw = path.read_bytes()
        row = json.loads(raw)
        count = audit(row, cfg, i, count, link, index, lookup)
        state_path(base, row)
        rows.append(row)
        link = sha(raw)
    verify(len(list(base.glob("batch-*.json"))) == len(rows), "gap in checkpoint chain")
    return rows, link, count


def restore(base, row, template):
    p, opt = shared_fit.load_tree(state_path(base, row), row["state"], template)
    verify(ck.adam_count(opt) == row["step"], "optimizer cursor")
    return p, opt


def from_parent(a, info, key):
    import jax

    from . import forge_steps as steps
    from .joint_common import fingerprint

    label = plan.PARENT[key]
    if label == "F2":
        p, opt, pin = terminal(a, info, "F2")
    else:
        base, row, pin = plan.parent_files(a.arm, label)
        p, opt = ck.restore(base, row)
        verify(ck.adam_count(opt) == row["step"], "parent optimizer")
        if label in ("J", "P"):
            opt = steps.optimizer(plan.schedule(key)[0]).init(p)
            verify(all(not np.asarray(x).any() for x in jax.tree.leaves(opt)), "Adam must start empty")
    cfg = signature(a, info, key, pin, ck.adam_count(opt))
    cfg.update(start_weights=fingerprint(p), start_adam=fingerprint(opt))
    return p, opt, cfg


def terminal(a, info, key):
    base = home(a, key)
    result, pin = store.sealed(base / "release")
    initial = from_parent(a, info, key)
    cfg = initial[2]
    verify(result["config"] == cfg and not result["pilot"], "different parent or execution")
    rows, link, count = cursor(base, cfg, a.index, a.reader.lookup)
    verify(
        len(rows) == 91
        and result["last"] == link
        and result["summary"] == fit.summarize(rows)
        and count == result["adam"] == cfg["initial"] + result["summary"]["step"],
        "incomplete epoch",
    )
    p, opt = restore(base, rows[-1], initial[:2])
    return p, opt, pin


def attempt(a, proc, device, cfg, p, opt, i, link, *, short=False):
    from jax.experimental import checkify

    from . import forge_steps as steps

    t = perf_counter(), process_time()
    sites = cfg["order"][i - 1]
    stage = cfg["stage"]
    verify(not short or (a.task == "check" and i == 2), "shortening protected")
    n = 2 if short else cfg["schedule"][2]
    initial = ck.adam_count(opt)
    rows, hashes = a.reader.read(sites)
    r = dict(
        batch=i,
        sites=sites,
        initial=initial,
        inputs=hashes,
        previous=link,
        config=sha(data.encoded(cfg)),
        read_s=perf_counter() - t[0],
        job=a.job,
        started=runtime.utc(),
    )
    event = dict(begin=1, end=n * 365, segments=n, attempted=True, updated=False)
    print("loaded", a.arm, cfg["experiment"], i, sites, round(r["read_s"], 2), "years", n, "Adam", initial, flush=True)
    try:
        new, moments, end, detail = steps.accumulate(p, opt, a.norm, rows, stage, None, 0, count=n)
    except (checkify.JaxRuntimeError, FloatingPointError) as error:
        event["failure"] = str(error)
        print("rejected", a.arm, cfg["experiment"], i, sites, str(error)[:300], flush=True)
    else:
        verify(detail["end"] == event["end"] and np.isfinite(detail["loss"]).all(), "window")
        np.testing.assert_array_equal(end.clock, n * 365 * 48)
        stats = np.asarray(detail["diagnostics"])
        verify(stats.shape == (n, len(sites), 9) and np.max(stats[:, :, 7]) < 1e-8, "live carbon closure")
        verify(ck.adam_count(moments) == initial + 1, "Adam counter")
        event.update(**detail, updated=True, clock=n * 365 * 48)
        p, opt = new, moments
    r.update(
        step=ck.adam_count(opt),
        records=[event],
        updates=int(event["updated"]),
        finished=runtime.utc(),
        peak=memory(proc, device),
        **store.elapsed(t),
    )
    if not short:
        audit(r, cfg, i, initial, link, a.index, a.reader.lookup)
    return p, opt, r


def first_control(a, key, row, current):
    """Compare formal step 1 with a disjoint rehearsal, without copying its parameters."""
    prev = a.check / (a.arm + "-" + key) / "fit"
    first = json.loads(batch_path(prev, 1).read_bytes())
    for k in ("initial", "step", "updates", "sites", "inputs"):
        verify(first[k] == row[k], "different first batch")
    x, y = first["records"][0], row["records"][0]
    if not x["updated"]:
        verify(x["failure"] == y["failure"], "first rejection")
        return {"rejected": True}
    diffs = {k: prior.compare(x[k], y[k]) for k in ("loss", "parts", "grad_norm", "step_norm", "diagnostics")}
    prior.compare(*(np.asarray(r["diagnostics"])[:, :, [4, 5, 6, 8]] for r in (x, y)), exact=True)
    with (
        np.load(state_path(prev, first), allow_pickle=False) as old,
        np.load(state_path(current, row), allow_pickle=False) as new,
    ):
        verify(old.files == new.files, "first tree")
        err = 0.0
        for name in old.files:
            u, v = old[name], new[name]
            verify(u.dtype == v.dtype and u.shape == v.shape, "first dtype")
            np.testing.assert_allclose(u, v, atol=1e-8, rtol=0)
            err = max(err, float(np.max(np.abs(u - v))))
    return dict(**diffs, state=err)


def train(a, proc, device, catalog, info):
    import jax

    t = perf_counter(), process_time()
    key = a.experiment
    base = home(a, key)
    base.mkdir(exist_ok=True, parents=True)
    p, opt, cfg = from_parent(a, info, key)
    a.norm = jax.device_put(pool.norm(catalog))
    if (base / "release").exists():
        verify(a.task == "full", "test collision")
        print("skip sealed", terminal(a, info, key)[2], flush=True)
        return
    rows, link, count = cursor(base, cfg, a.index, a.reader.lookup)
    if rows:
        p, opt = restore(base, rows[-1], (p, opt))
    verify(ck.adam_count(opt) == count, "resume count")
    info.update(resumed_batches=len(rows), resumed_steps=count, nn=sum(x.size for x in jax.tree.leaves(p)))
    print("start", a.arm, key, len(rows), "Adam", count, "parent", cfg["parent"], flush=True)
    write(base / f"start-{time_ns()}.json", dict(runtime=info, config=cfg))
    if a.mode == "resume-test":
        return rehearse_resume(a, proc, device, info, cfg, p, opt, rows, link, t)
    pilot = a.task == "check"
    limit = 1 if pilot else 91
    control = {}
    for i in range(1, limit + 1):
        if i > len(rows):
            p, opt, r = attempt(a, proc, device, cfg, p, opt, i, link)
            link = save(base, r, p, opt)
            rows.append(r)
            summary = fit.summarize(rows)
            write(base / "progress.json", dict(last=link, adam=r["step"], **summary))
            print(
                "committed",
                a.arm,
                key,
                i,
                summary["seen"],
                summary["full_update"],
                r["step"],
                round(r["wall_s"], 2),
                round(summary["peak_mib"]),
                runtime.utc(),
                flush=True,
            )
        if i == 1 and not pilot and key != "F3":
            control = first_control(a, key, rows[0], base)
            print("control", a.arm, key, control, flush=True)
        if i == 3:
            verify(any(x["updates"] for x in rows[:3]), "three initial rejections")
    runtime.finish(info)
    recovered, last, count = cursor(base, cfg, a.index, a.reader.lookup)
    summary = fit.summarize(recovered)
    verify(
        len(recovered) == limit
        and last == link
        and summary == fit.summarize(rows)
        and count == cfg["initial"] + summary["step"],
        "terminal chain",
    )
    verify(pool.catalog(a.root, info["dataset"])[0]["norm"] == catalog["norm"], "changed normalization")
    result = dict(
        runtime=info,
        config=cfg,
        summary=summary,
        last=link,
        adam=count,
        control=control,
        pilot=pilot,
        **store.elapsed(t),
    )
    if pilot:
        result["cursor"] = prior.proof(p, opt, cfg, rows)
    else:
        verify(summary["seen"] == 363 and sorted(summary["coverage"]) == sorted(pool.pool()), "epoch gap")
    print("sealed", a.arm, key, seal(base / ("pause" if pilot else "release"), result), count, flush=True)


def rehearse_resume(a, proc, device, info, cfg, p, opt, rows, link, start):
    from .joint_common import fingerprint

    base = home(a, "F2")
    last, parent = store.sealed(base / "pause")
    proof = prior.proof(p, opt, cfg, rows)
    verify(
        len(rows) == 1 and cfg == last["config"] and link == last["last"] and last["cursor"] == proof, "pause altered"
    )
    # Perform an actual two-year update at the next cursor and a separate, complete three-site tail.
    # Neither is used as a continuation of the registered epoch.
    trials = {}
    for i in (2, 91):
        new, moments, r = attempt(a, proc, device, cfg, p, opt, i, link, short=i == 2)
        event = r["records"][0]
        if r["updates"]:
            verify(event["step_norm"] > 0 and event["grad_norm"] > 0, "ineffective test")
        else:
            verify(fingerprint(p) == fingerprint(new) and fingerprint(opt) == fingerprint(moments), "rejected state")
        path = base / f"trial-{i}"
        path.mkdir()
        token = save(path, r, new, moments)
        recovered = restore(path, r, (p, opt))
        verify(fingerprint(recovered) == fingerprint((new, moments)), "readback")
        trials[str(i)] = dict(sites=r["sites"], event=event, step=r["step"], token=token)
    verify(cursor(base, cfg, a.index, a.reader.lookup)[1] == link and trials["2"]["event"]["updated"], "cursor drift")
    runtime.finish(info)
    result = dict(runtime=info, parent=parent, cursor=proof, trials=trials, **store.elapsed(start))
    print("resume.checked", a.arm, seal(base / "resumed", result), flush=True)
