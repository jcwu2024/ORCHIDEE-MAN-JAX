"""D18-E01. Only forward prediction and scoring. No optimizer or training trajectory reader."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from jax.experimental import checkify
from jax.flatten_util import ravel_pytree

from .. import forge_bench, forge_steps
from ..d17 import c_config, engine, model, network, readers, route, source, split
from ..d17.split import require, sha
from . import diagnostic, frozen, metrics, process
from . import eval_blocks as blocks
from . import eval_pins as pin


class Cohort(diagnostic.Validation):
    """Both roles use the same read-only process diagnostic and the same target checks."""

    def __init__(self, group):
        require(group in pin.GROUPS, "role")
        self.group = group
        items = route.read(route.OUT / "routes", group, source.RELEASE)
        if group == "train":
            c_config.verify_training(items, source.RELEASE)
        self.stations = {key: source._Station(key, row, "evaluate") for key, row in items.items()}

    def pair(self, site, first):
        example, meta, labels, digest = self.load(site, first)
        start = None
        if first == 1961:
            init = model.begin(example.initial)
            require(int(init.clock) == 0 and not np.any(init.plant.carbon), "pre-establishment")
            start = (example.site, init, example.params, example.seed)
        # Later teacher states are used only to audit labels. None leave this reader.
        return start, example.days, process.targets(example, labels), digest, meta["receipt"]


def prepare(db, sites, first, threads):
    t = perf_counter()
    ready = {}
    faults = {}
    for s, fn in readers.pending(sites, lambda key: db.pair(key, first), threads):
        try:
            ready[s] = fn()
        except Exception as exc:
            faults[s] = dict(first=first, stage="source", message=f"{type(exc).__name__}: {exc}")
    return ready, faults, perf_counter() - t


def padded(sites, width):
    require(1 <= len(set(sites)) == len(sites) <= width, "batch size")
    return list(sites) + [sites[-1]] * (width - len(sites))


class Forecast:
    def __init__(self, norm, width):
        self.norm = jax.device_put(norm)
        self.width = width
        self.exe = None
        self.build = None

    def __call__(self, w, site, state, params, seed, days):
        t = perf_counter()
        args = jax.block_until_ready((w, self.norm, site, state, params, seed, jax.device_put(days)))
        transfer = perf_counter() - t
        if self.exe is None:
            f = jax.jit(jax.vmap(checkify.checkify(process.prediction), in_axes=(None, None, 0, 0, 0, 0, 0)))
            self.exe, self.build = forge_bench.build(f, args)
            print("compiled fixed", self.width, self.build, flush=True)
        t = perf_counter()
        err, (state, summary) = jax.block_until_ready(self.exe(*args))
        compute = perf_counter() - t
        t = perf_counter()
        errors, values, clocks = jax.device_get((err, summary, state.clock))
        return state, errors, values, clocks, dict(transfer=transfer, compute=compute, readback=perf_counter() - t)


def follow(home, db, index, sites, epochs, weights, forecast, reference, binding, threads):
    # Keep at most one site's batch of verified weather and scores on the host (no half-hour labels).
    cache = {}
    results = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for epoch in epochs:
            started = perf_counter()
            out = blocks.allocate(len(sites))
            failed = {}
            origins = {}
            durations = []
            receipts = []
            pending = pool.submit(prepare, db, sites, 1961, threads) if not cache else None
            active = []
            state = None
            for j, first in enumerate(route.YEARS):
                t = perf_counter()
                if first not in cache:
                    cache[first] = pending.result()
                    if j < 9:
                        pending = pool.submit(prepare, db, sites, first + 5, threads)
                ready, issues, duration = cache[first]
                timing = dict(read=duration if epoch == epochs[0] else 0.0, wait=perf_counter() - t, first=first)
                durations.append(timing)
                for s, issue in issues.items():
                    failed.setdefault(s, issue)
                for s, (start, _, _, stamp, receipt) in ready.items():
                    require(
                        stamp == origins.setdefault(s, stamp) and (start is None) == (j > 0), "origin or clock drift"
                    )
                    receipts.append((s, first, receipt))
                if not j:
                    active = [s for s in sites if s in ready]
                    if active:
                        lanes = padded(active, forecast.width)
                        site, state, params, seed = jax.device_put(forge_steps.stack(*(ready[s][0] for s in lanes)))
                usable = [s for s in active if s not in failed]
                if not usable:
                    continue
                t = perf_counter()
                # One site owns its state for all ten calls. A failed lane can never re-enter.
                days = forge_steps.stack(*(ready[s if s in ready else usable[-1]][1] for s in lanes))
                timing["stack"] = perf_counter() - t
                state, errors, (matrix, closure, ok, initial), clocks, time_step = forecast(
                    weights[epoch], site, state, params, seed, days
                )
                timing.update(time_step)
                t = perf_counter()
                for i, s in enumerate(active):
                    if s in failed:
                        continue
                    reason = jax.tree.map(lambda a: a[i], errors).get()
                    if reason or not ok[i] or int(clocks[i]) != (j + 1) * 87600:
                        failed[s] = dict(first=first, stage="forecast", message=reason or "finite, clock or closure")
                        continue
                    k = sites.index(s)
                    require(out["length"][k] == j, "trajectory prefix")
                    out["daily"][k, j], out["years"][k, j] = blocks.measure(matrix[i], ready[s][2])
                    out["origin"][k, j] = initial[i]
                    out["clock"][k, j] = clocks[i]
                    out["closure"][k, j] = closure[i]
                    out["negative"][k, j] = int((matrix[i, :, 0] < 0).sum())
                    out["length"][k] += 1
                timing["score"] = perf_counter() - t
            gap, diff = blocks.compare(sites, out, reference[epoch]) if db.group == "validation" else (None, {})
            log = dict(
                failed=failed,
                gap=gap,
                different=diff,
                origin=origins,
                input_sha=sha(route.encode(receipts)),
                timings=durations,
                seconds=perf_counter() - started,
                width=forecast.width,
            )
            published = blocks.release(home, db.group, index, sites, epoch, binding, out, log)
            results.append(published)
            print(
                "published",
                published["name"],
                published["passed"],
                published["strict"],
                "of",
                len(sites),
                "max_gap",
                gap,
                "errors",
                failed,
                "seconds",
                round(published["seconds"], 2),
                flush=True,
            )
            if db.group == "validation" and index == 0:
                require(not diff and not failed, "first fixed-weight validation alignment")
    return results


def setup():
    groups = split.groups()
    order = pin.blocks(groups)
    db = {k: Cohort(k) for k in pin.GROUPS}
    require(set(db["train"].stations).isdisjoint(db["validation"].stations), "overlap")
    _, norm = frozen.settings()
    b = pin.signed(pin.FIT, "binding.json")
    require(
        b["code"] == pin.CODE
        and b["kind"] == "D18-01"
        and b["parent"] == frozen.REV
        and b["x64"]
        and b["teacher"] == route.BIND
        and b["stats"] == frozen.PIN["normalization.json"]
        and b["split"] == split.PIN
        and b["source"] == source.RELEASE
        and b["scale"] == c_config.binding()
        and b["evaluation_batch"] == pin.WIDTH
        and b["architecture"] == "D17",
        "wrong physical or network contract",
    )
    weights, history = {}, {}
    _, unpack = ravel_pytree(network.initialize(engine.SEED))
    for e in pin.EPOCHS:
        vector, history[e] = pin.weights(pin.FIT, e, groups["validation"])
        weights[e] = unpack(jax.device_put(vector))
    spec = dict(
        source=route.BIND,
        split=split.PIN,
        release=source.RELEASE,
        stats=b["stats"],
        pins=pin.PINS,
        order=sha(route.encode(order)),
        moments=list(blocks.ORDER),
        daily=list(metrics.COLUMNS),
        annual=list(metrics.SCALAR),
        updates=0,
        test_targets=0,
        scope="D18-E01",
        batch=pin.WIDTH,
        physical_init=1961,
        epochs=list(pin.EPOCHS),
    )
    print("assigned", len(order), "station batches", spec["order"], "signed E2/E3", flush=True)
    return db, order, weights, history, norm, spec


def smoke(dest, db, order, weights, history, norm, binding):
    tail = {}
    for group in pin.GROUPS:
        _, _, sites = [x for x in order if x[0] == group][-1]
        ready, errors, _ = prepare(db[group], sites, 1961, 1)
        require(list(ready) == sites and not errors, "actual tail")
        lanes = padded(sites, pin.WIDTH)
        clocks = np.stack([ready[s][1].end_clock for s in lanes])
        require(clocks.shape == (16, 1825) and np.all(clocks[:, -1] == 87600), "padded tail clock")
        tail[group] = sites
        del ready
    require([len(tail[k]) for k in pin.GROUPS] == [3, 7], "tail")
    print("read both tails", tail, flush=True)
    runner = Forecast(norm, 1)
    group, i, sites = order[0]
    test_sites = sites[:1]
    published = follow(dest, db[group], i, test_sites, pin.EPOCHS, weights, runner, history, binding, 1)
    for e, rec in zip(pin.EPOCHS, published, strict=True):
        actual, data = blocks.read(dest, group, i, test_sites, e, binding)
        require(actual == rec and rec["strict"] == 1 and data["clock"][0, -1] == 876000, "restart")
    # Exercise the train route once from the same real 1961 origin. Never use a fit journal.
    group, i, sites = next(x for x in order if x[0] == "train")
    part = follow(dest, db[group], i, sites[:1], (2,), weights, runner, history, binding, 1)[0]
    require(part["passed"] == 1, "train sample")
    proof = dict(
        binding=binding,
        tail=tail,
        epochs=list(pin.EPOCHS),
        alignment=[r["gap"] for r in published],
        reopened=2,
        forecast_sites=[test_sites[0], sites[0]],
        updates=0,
        build=runner.build,
    )
    blocks.seal(dest, "smoke.json", proof)
    print("smoke complete", proof, flush=True)


def main(mode, dest):
    db, order, weights, history, norm, spec = setup()
    binding = sha(route.encode(spec))
    if mode == "eval-check":
        print("preflight", binding)
        return
    blocks.seal(dest, "binding.json", spec)
    if mode == "eval-smoke":
        return smoke(dest, db, order, weights, history, norm, binding)
    require(mode == "eval-full" and os.environ["SLURM_JOB_ID"], "forward allocation required")
    previous = dest.parent / "r01-full" if dest.name == "r02-full" else None
    planned = {pin.label(g, i, e) for g, i, _ in order for e in pin.EPOCHS}
    if previous:
        plan = blocks.open_meta(Path.cwd() / "missing.json")
        require(set(plan["missing"]) <= planned and plan["missing"], "missing-only recovery")
        planned = set(plan["missing"])
    runner = Forecast(norm, pin.WIDTH)
    done = {}
    for group, i, sites in order:
        todo = tuple(e for e in pin.EPOCHS if pin.label(group, i, e) in planned)
        if not todo:
            continue
        for rec in follow(dest, db[group], i, sites, todo, weights, runner, history, binding, 2):
            done[rec["name"]] = dict(
                sha256=rec["sha256"],
                strict=rec["strict"],
                passed=rec["passed"],
                alignment=rec["gap"],
                failed=rec["failed"],
                different=rec["different"],
            )
    require(done.keys() == planned, "omitted work")
    for file in pin.PINS:
        pin.checked(pin.FIT, file)
    frozen.read("normalization.json")
    blocks.seal(dest, "complete.json", dict(binding=binding, done=done, build=runner.build, updates=0, test_targets=0))
    require(
        not any(x["different"] or any(f["stage"] == "source" for f in x["failed"].values()) for x in done.values()),
        "verification required",
    )
    print("finished fixed evaluation", len(done), "updates 0", flush=True)
