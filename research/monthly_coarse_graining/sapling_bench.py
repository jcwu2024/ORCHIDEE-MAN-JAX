"""Synchronized test-node measurements. A replay from the same endpoint is not another training step."""

import time
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import psutil

from . import forge_bench as bench
from . import forge_steps as old
from . import sapling_plan as plan
from . import sapling_step as step
from . import teacher50_store as store
from .delivery_capture import verify
from .joint_common import fingerprint
from .training_timing import memory


def bytes_of(xs):
    return sum(x.nbytes for x in jax.tree.leaves(xs))


def record_mem():
    return memory(psutil.Process(), jax.devices()[0])


class Timers:
    """Keep compiled executables scoped to this probe; timing never includes serializing vectors."""

    def __init__(self, r):
        self.r = r
        self.built = {}
        r.update(build={}, raw=[], memory={"loaded": record_mem()})

    def run(self, key, fn, args):
        if key not in self.built:
            exe, info = bench.build(fn, args)
            self.built[key] = exe
            self.r["build"][key] = info
            print("compiled", key, info, flush=True)
            m = record_mem()["device"]
            if m.get("bytes_limit"):
                verify(
                    m["bytes_in_use"] + info["temp"] + info["output"] < 0.94 * m["bytes_limit"],
                    "compiled estimate exceeds GPU pool margin",
                )
        start = perf_counter()
        out = jax.block_until_ready(self.built[key](*args))
        return out, perf_counter() - start


def capture(dest, r, tag, tree, parallel, n):
    from . import compact_package as pkg

    r.setdefault("vectors", {})[tag] = []
    for seed, lane in zip(r["config"]["seeds"], step.split(jax.device_get(tree), parallel, n), strict=True):
        values = bench.snapshot(lane)
        verify(all(np.isfinite(v).all() for v in values.values()), "nonfinite control")
        path = dest / f"{tag}-{seed}.npz"
        pin = store.saved(path, values)
        again = pkg.read_npz(path, pin)
        verify(max(bench.compare(again, values)["max_abs"].values()) == 0, "vector readback")
        r["vectors"][tag].append(dict(seed=seed, sha256=pin, file=path.name, bytes=path.stat().st_size))
    return tree


def system(weights, catalog, a, r):
    t = perf_counter()
    parallel = a.mapping == "vmap"
    tx = step.optimizer(plan.stage(a.phase if a.phase != "eval" else "F").rate)
    opts = [tx.init(w) for w in weights]
    norm = plan.pool.norm(catalog)
    r["initial"] = [
        dict(weights=fingerprint(w), moments=fingerprint(o), norm=fingerprint(norm))
        for w, o in zip(weights, opts, strict=True)
    ]
    p, opt, norm = jax.block_until_ready(
        (step.joined(weights, parallel), step.joined(opts, parallel), jax.device_put(norm))
    )
    r["prepare_s"] = perf_counter() - t
    return p, opt, norm


def gate_test(timers, weights, opt, grad, count, accepted, new, moments, rate):
    """Force an isolated rejection, then damage only one lane's gradient. No trajectory is reused."""
    verify(len(accepted) >= 2 and np.all(accepted), "requires independent successful updates")
    alive = np.ones(len(accepted), bool)
    alive[0] = False
    fn = timers.built["adam"]
    masked = jax.block_until_ready(fn(weights, opt, grad, count, jnp.asarray(alive)))
    corrupt = jax.tree.map(lambda v: v.at[0].set(jnp.full_like(v[0], jnp.nan)), grad)
    numerical = jax.block_until_ready(fn(weights, opt, corrupt, count, jnp.ones_like(jnp.asarray(alive))))
    for out in (masked, numerical):
        np.testing.assert_array_equal(out[0], alive)
        for x, y, z in zip(
            jax.tree.leaves((weights, opt)), jax.tree.leaves((new, moments)), jax.tree.leaves(out[1:3]), strict=True
        ):
            np.testing.assert_array_equal(z[0], x[0])
            np.testing.assert_array_equal(z[1:], y[1:])
    return dict(masked=True, nonfinite=True, rejected=0, others_unchanged=True, rate=rate)


def measure(a, dest, r, rows, weights, catalog):
    """First complete sub-interval of an F, J or A batch, with original carbon checks."""
    parallel = a.mapping == "vmap"
    legacy = a.mapping == "original"
    n = len(a.seeds)
    p, opt, norm = system(weights, catalog, a, r)
    t = Timers(r)
    verify(a.phase != "P", "conditional training uses its own 73-day path")
    start = perf_counter()
    if a.phase == "eval":
        cases = [c._replace(days=jax.tree.map(lambda x: x[: a.years * 365], c.days)) for c in rows]
        packed = [old.stack(*cases)]
    else:
        packed = []
    if a.phase != "eval":
        for j in range(a.years):
            packed.append(step.host_window(rows, a.phase, j * 365, plan.SIZES[a.arm][1]))
    r["pack_s"] = perf_counter() - start
    r["input_bytes"] = bytes_of(packed)
    r["batch_pin"] = fingerprint(packed)
    start = perf_counter()
    device = jax.block_until_ready(jax.device_put(packed))
    r["transfer_s"] = perf_counter() - start
    del packed
    r["memory"]["resident"] = record_mem()
    rate = plan.stage(a.phase if a.phase != "eval" else "F").rate
    r["rate"] = rate
    first = None
    r["repeats"] = []
    for rep in range(1 + a.repeat):
        durations = []
        event = dict(replay=rep, wall_start=time.time(), segments=durations)
        r["raw"].append(event)
        prev = None
        if a.phase == "eval":
            (err, (end, stock, gpp, balance)), dt = t.run(
                "fixed", step.evaluate(parallel, not a.strict), (device[0], p, norm)
            )
            durations.append(dt)
            err.throw()
            answer = dict(carry=end, stocks=stock, gpp=gpp, balance=balance)
            event.update(success=[True] * n, step_s=0.0)
        else:
            acc = jax.tree.map(jnp.zeros_like, p)
            anchor = jnp.zeros(((n,) if parallel else ()) + (a.sites, 2), dtype=jnp.float64)
            ref = jnp.zeros((a.sites, 2), dtype=jnp.float64)
            checks = []
            loss_parts = []
            for j, block in enumerate(device):
                inputs = step.opening(prev, block)
                coeff = plan.strength(a.phase, j + 1, a.growth)
                if legacy:
                    fn = old.segment(a.phase, j == 0)
                    args = (p, norm, inputs, acc)
                else:
                    fn = step.differentiate(False, j == 0, parallel)
                    args = (p, norm, inputs, anchor, ref, coeff, acc)
                (err, valid, loss, prev, parts, stats, acc), dt = t.run("cold" if not j else "warm", fn, args)
                durations.append(dt)
                tick = perf_counter()
                why = step.reasons(err, valid, parallel, n)
                checks.append(why)
                event["check_s"] = event.get("check_s", 0.0) + perf_counter() - tick
                loss_parts.append((loss, parts[..., :15], stats))
                if (j + 1) % 5 == 0:
                    anchor, ref = stats[..., 2:4], block[-1].obs[:, -1, 2:4]
            count = len(device)
            alive = np.asarray([not any(x) for x in zip(*checks, strict=True)], dtype=bool)
            args = (p, opt, acc, count)
            if legacy:
                fn = old.apply(a.phase)
            else:
                fn = step.update(rate, parallel)
                args += (jax.device_put(alive if parallel else alive[0]),)
            (ok, new, after, gn, dn), dt = t.run("adam", fn, args)
            accepted = np.asarray(ok).reshape(n) & alive
            event.update(
                success=accepted.tolist(),
                checks=checks,
                step_s=dt,
                grad_norm=np.asarray(gn).reshape(n).tolist(),
                step_norm=np.asarray(dn).reshape(n).tolist(),
            )
            verify(
                np.all(accepted) and np.all(np.asarray(gn) > 0) and np.all(np.asarray(dn) > 0), "unusable measurement"
            )
            verify(np.all(np.asarray(prev.clock) == a.years * 365 * 48), "wrong ending clock")
            answer = dict(carry=prev, grad=acc, weights=new, adam=after, norms=(gn, dn), report=loss_parts)
        event.update(kernel_s=sum(durations) + event["step_s"], wall_end=time.time())
        print("measured", event, flush=True)
        r["memory"][str(rep)] = record_mem()
        if rep == 0:
            first = capture(dest, r, "vectors", answer, parallel, n)
        else:
            r["repeats"].append(bench.compare(bench.snapshot(first), bench.snapshot(answer)))
    if parallel and n > 1 and a.phase != "eval":
        r["isolation"] = gate_test(t, p, opt, acc, count, accepted, new, after, rate)
    r["memory"]["final"] = record_mem()
    r["median_hot_s"] = float(np.median([e["kernel_s"] for e in r["raw"][1:]]))
    r["hot_station_years_s"] = n * a.years * a.sites / r["median_hot_s"]
    verify(all(d["pass_1e8"] for d in r["repeats"]), "repeatability")
