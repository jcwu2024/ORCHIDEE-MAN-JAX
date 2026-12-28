"""A complete D11 F epoch, with a separate first-batch and recovery rehearsal."""

from time import perf_counter, process_time, time_ns

import numpy as np

from . import canopy_data as data
from . import canopy_inputs as inputs
from . import forge_checkpoint as ck
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import forge_train as fit
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write
from .training_timing import memory

PLAN = "85cb45dcab2624f2f93fa014c7306459d0c919c7d6016b59b7bc37c8581d9e2c"


def original(root, arm, stage):
    """Only read D10 end states under the frozen manifest, never a rolling local HEAD."""
    pilot = stage == "F"
    verify(arm in pool.ARMS and stage in ("J", "F"), "D10 control")
    d = ck.home(root, arm, stage)
    manifest = data.manifest()
    pin = manifest["fit"][arm + "-" + stage]
    release = data.sealed(d / "probe" if pilot else d, pin)
    c = release["config"]
    n = 1 if pilot else 91
    verify(
        c["arm"] == arm
        and c["stage"] == stage
        and c["init"] == pool.INIT
        and c["epoch"] == 0
        and (c["seed"], c["order"]) == pool.groups(stage)
        and c["schedule"] == list(pool.STAGES[stage])
        and c["protocol"] == pool.PROTOCOL
        and c["dataset"] == manifest["pins"]["data"]
        and c["source"] == pool.source(*c["source"])
        and c["x64"]
        and release["pilot"] == pilot
        and release["step"] == release["batches"] == n
        and release["full_update"] == (4 if pilot else 363),
        "frozen D10 epoch",
    )
    if pilot:
        verify(c["parent"] == manifest["fit"][arm + "-J"], "unmatched D10 probe")
    batch = ck.folder(d, n)
    r = data.sealed(batch, release["last"])
    verify(r["config"] == c and ck.audit(r, c["order"][n - 1], stage, n, n - 1) == n, "D10 final batch")
    data.checked(batch / "state.npz", r["state"])
    return d, r, pin


def start_weights(root, arm):
    import jax

    from . import forge_steps as steps

    d, row, pin = original(root, arm, "J")
    p, old = ck.restore(d, row)
    verify(ck.adam_count(old) == 91, "J step")
    opt = steps.optimizer("F").init(p)
    verify(ck.adam_count(opt) == 0 and all(not np.asarray(x).any() for x in jax.tree.leaves(opt)), "reset Adam")
    return p, opt, pin


def compare(actual, expected, *, exact=False):
    a, b = np.asarray(actual), np.asarray(expected)
    verify(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "non-finite control")
    if exact:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-8)
    return float(np.max(abs(a - b)))


def control(base, row, target, expected):
    """Read both saved states and compare the entire first trajectory, not just its average loss."""
    verify(row["batch"] == expected["batch"] == row["step"] == expected["step"] == 1, "first update")
    verify(row["sites"] == expected["sites"] and row["config"]["parent"] == expected["config"]["parent"], "parent")
    a, b = row["records"][0], expected["records"][0]
    verify(a["updated"] and a["grad_norm"] > 0 and a["step_norm"] > 0, "first step not effective")
    differences = {k: compare(a[k], b[k]) for k in ("loss", "parts", "grad_norm", "step_norm", "diagnostics")}
    compare(*(np.asarray(x["diagnostics"])[:, :, [4, 5, 6, 8]] for x in (a, b)), exact=True)
    previous = data.checked(ck.folder(target, 1) / "state.npz", expected["state"])
    now = data.checked(ck.folder(base, 1) / "state.npz", row["state"])
    with np.load(now, allow_pickle=False) as x, np.load(previous, allow_pickle=False) as y:
        verify(x.files == y.files, "state tree")
        n = (len(x.files) - 1) // 3
        last = []
        for k in x.files:
            left, right = x[k], y[k]
            verify(left.dtype == right.dtype, "control dtype")
            np.testing.assert_allclose(left, right, atol=1e-8, rtol=0)
            last.append(float(np.max(abs(left - right))))
        differences.update(parameters=max(last[:n]), adam=max(last[n:]), leaves=len(last))
    print("control.max_abs", differences, flush=True)
    return differences


def attempt(a, proc, device, catalog, cfg, p, opt, i, link, *, short=False):
    """One optimizer opportunity. Only the isolated tail check may use two instead of fifty segments."""
    from jax.experimental import checkify

    from . import forge_steps as steps

    start = perf_counter(), process_time()
    sites = cfg["order"][i - 1]
    initial = ck.adam_count(opt)
    verify(not short or (a.mode == "resume" and i == 91 and initial == 1), "shortened production update")
    n = 2 if short else 50
    r = dict(
        batch=i,
        sites=sites,
        previous=link,
        config=cfg,
        initial=initial,
        started=runtime.utc(),
        inputs=a.index["shards"][f"train-{i:03}"]["sha256"],
    )
    rows = inputs.training(a.home, a.index, catalog, i, sites)
    r.update(read_s=perf_counter() - start[0], loaded=memory(proc, device))
    x = dict(begin=1, end=n * 365, segments=n, attempted=True, updated=False)
    print("loaded", a.arm, i, sites, round(r["read_s"], 2), "s", "years", n, flush=True)
    try:
        new, moments, end, details = steps.accumulate(p, opt, a.norm, rows, "F", None, 0, count=n)
    except (checkify.JaxRuntimeError, FloatingPointError) as error:
        x.update(failure=str(error))
        print("rejected", a.arm, i, sites, str(error)[:320], flush=True)
    else:
        verify(details["end"] == x["end"] and np.isfinite(details["loss"]).all(), "window commit")
        np.testing.assert_array_equal(end.clock, x["end"] * 48)
        stats = np.asarray(details["diagnostics"])
        verify(stats.shape == (n, len(sites), 9) and np.max(stats[:, :, 7]) < 1e-8, "live carbon closure")
        verify(ck.adam_count(moments) == initial + 1, "Adam clock")
        x.update(**details, updated=True, clock=int(np.asarray(end.clock)[0]))
        p, opt = new, moments
    r.update(
        step=ck.adam_count(opt),
        records=[x],
        updates=int(x["updated"]),
        finished=runtime.utc(),
        peak=memory(proc, device),
        **store.elapsed(start),
    )
    if not short:
        ck.audit(r, sites, "F", i, initial)
    else:
        verify(x["updated"] and x["grad_norm"] > 0 and x["step_norm"] > 0, "tail update")
    return p, opt, r


def config(a, info, parent):
    data.checked(pool.HERE / "CANOPY_PROTOCOL.md", PLAN)
    cfg = ck.signature(info, a.arm, "F", parent)
    cfg.update(
        plan=PLAN,
        git=info["git"],
        shards=a.shards,
        run=a.output.name,
        python=info["version"],
        jaxlib=info["jaxlib"],
        numpy=info["numpy"],
    )
    verify(cfg["schedule"] == [50, 365, 50, 4, 1e-4] and cfg["seed"] == 20263228, "D10 F schedule")
    return cfg


def cursor(base, cfg):
    rows, last = ck.chain(base, cfg)
    for r in rows:
        verify(r["config"] == cfg and (not r["updates"] or r["records"][0]["clock"] == 876000), "incomplete year")
    seen = sum((r["sites"] for r in rows), [])
    remaining = sum(cfg["order"][len(rows) :], [])
    verify(sorted(seen + remaining) == sorted(pool.pool()), "gap or repeat")
    return rows, last


def proof(p, opt, cfg, rows):
    from .joint_common import fingerprint

    return dict(
        weights=fingerprint(p),
        optimizer=fingerprint(opt),
        adam=ck.adam_count(opt),
        next_batch=len(rows) + 1,
        next_sites=cfg["order"][len(rows)],
        seen=sum((r["sites"] for r in rows), []),
        seed=cfg["seed"],
        order_sha256=data.hashlib.sha256(data.encoded(cfg["order"])).hexdigest(),
    )


def read_endpoint(a, info):
    d = a.output / a.arm / "fit"
    r, pin = store.sealed(d)
    cfg = config(a, info, data.manifest()["fit"][a.arm + "-J"])
    rows, link = cursor(d, cfg)
    verify(
        len(rows) == 91
        and r["last"] == link
        and r["config"] == cfg
        and fit.summarize(rows) == r["summary"]
        and not r["pilot"],
        "only complete F is eligible",
    )
    return ck.restore(d, rows[-1])[0], pin


def train(a, proc, device, catalog, info):
    import jax

    start = perf_counter(), process_time()
    base = a.output / a.arm / "fit"
    base.mkdir(exist_ok=True, parents=True)
    p, opt, parent = start_weights(a.root, a.arm)
    cfg = config(a, info, parent)
    a.norm = jax.device_put(pool.norm(catalog))
    rows, link = cursor(base, cfg)
    if rows:
        p, opt = ck.restore(base, rows[-1])
    info.update(resumed_batches=len(rows), resumed_steps=ck.adam_count(opt), nn=sum(x.size for x in jax.tree.leaves(p)))
    write(base / f"start-{len(rows):03}-{time_ns()}.json", info)
    print("starting", a.mode, a.arm, "parent", parent, "batches", len(rows), "Adam", ck.adam_count(opt), flush=True)
    if a.mode == "resume":
        previous, prior = store.sealed(base / "pause")
        verify(
            len(rows) == 1
            and previous["last"] == link
            and previous["config"] == cfg
            and previous["cursor"] == proof(p, opt, cfg, rows),
            "optimizer or cursor mismatch",
        )
        # This branch checks the 3-row executable without pretending the epoch skipped ahead.
        t = base.parent / "tail-only"
        t.mkdir()
        p, opt, row = attempt(a, proc, device, catalog, cfg, p, opt, 91, link, short=True)
        token = ck.save(t, row, p, opt)
        back, _ = store.sealed(ck.folder(t, 91), token)
        restored = ck.restore(t, back)
        jax.tree.map(np.testing.assert_array_equal, (p, opt), restored)
        verify(cursor(base, cfg)[1] == link and row["step"] == 2, "tail touched main chain")
        runtime.finish(info)
        result = dict(
            pause=prior,
            cursor=previous["cursor"],
            first=previous["control"],
            batch=token,
            tail_sites=row["sites"],
            tail_clock=row["records"][0]["clock"],
            runtime=info,
            **store.elapsed(start),
        )
        print("resume.checked", store.seal(t, result), previous["cursor"], flush=True)
        return
    pilot = a.mode == "first"
    verify(pilot or a.mode == "fit", "unknown training mode")
    if (base / "complete.json").exists():
        verify(not pilot, "sealed rehearsal")
        print("already complete", read_endpoint(a, info)[1], flush=True)
        return
    total = 1 if pilot else 91
    verify(len(rows) <= total, "too many committed batches")
    controls = {}

    def verify_first():
        path, expected, pin = original(a.root, a.arm, "F")
        controls.update(D10=control(base, rows[0], path, expected), probe=pin)
        if not pilot:
            target = a.check / a.arm / "fit"
            marker, _ = store.sealed(target / "pause")
            remote = data.sealed(ck.folder(target, 1), marker["last"])
            controls.update(test=control(base, rows[0], target, remote))

    if rows:
        verify_first()
    for i in range(len(rows) + 1, total + 1):
        p, opt, r = attempt(a, proc, device, catalog, cfg, p, opt, i, link)
        link = ck.save(base, r, p, opt)
        rows.append(r)
        if i == 1:
            verify_first()
        summary = fit.summarize(rows)
        write(base / "progress.json", dict(last=link, **summary))
        print(
            "committed",
            a.arm,
            i,
            summary["seen"],
            summary["full_update"],
            summary["step"],
            round(r["wall_s"], 2),
            round(summary["peak_mib"]),
            runtime.utc(),
            flush=True,
        )
        verify(i < 3 or summary["step"] > 0, "systematic failed updates")
    runtime.finish(info)
    recovered, token = cursor(base, cfg)
    summary = fit.summarize(recovered)
    verify(link == token and summary == fit.summarize(rows) and summary["opportunities"] == total, "terminal chain")
    verify(pool.catalog(a.root, info["dataset"])[0]["norm"] == catalog["norm"], "changed normalization")
    result = dict(
        runtime=info, config=cfg, last=token, pilot=pilot, summary=summary, control=controls, **store.elapsed(start)
    )
    if pilot:
        result.update(cursor=proof(p, opt, cfg, rows))
        base = base / "pause"
        base.mkdir()
    else:
        verify(summary["seen"] == 363 and sorted(summary["coverage"]) == sorted(pool.pool()), "incomplete epoch")
    print("training.sealed", a.arm, store.seal(base, result), summary["full_update"], flush=True)
