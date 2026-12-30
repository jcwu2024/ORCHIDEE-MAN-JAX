"""D16 one isolated two-window update and restart check, only on an authorized test node."""

import json
import os
import platform
import resource
import sys
import time
import zipfile
from functools import partial
from pathlib import Path

import jax
import numpy as np
import optax
from jax.experimental import checkify

from .. import compact_package, forge_bench, forge_pool, forge_steps
from ..delivery_capture import verify
from . import exchange, model, objective, restart, windows


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")
    print(path.name, forge_pool.digest(path), "peak MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def timed(executable, args):
    start = time.perf_counter()
    result = jax.block_until_ready(executable(*args))
    elapsed = time.perf_counter() - start
    return jax.device_get(result), elapsed


def compare(a, b):
    result = forge_bench.compare(forge_bench.snapshot(a), forge_bench.snapshot(b))
    verify(result["pass_1e8"], str(result))
    return result["max_abs"]


def time_slice(tree, cursor):
    return jax.tree.map(lambda a: a[:, cursor], tree)


def operators(examples):
    """Directly check prefix semantics, including both saturation and dry carry."""
    values = np.tile([0.2, 1.3, -0.1, -1.1, -2.4, 0.4], 8)
    expected, old = [], -0.02
    for change in values:
        trial = old + change
        old = np.clip(trial, -0.02, 0.5)
        expected.append((old, max(-0.02 - trial, 0), max(trial - 0.5, 0)))
    actual = jax.jit(exchange.reservoir)(-0.02, values, -0.02, 0.5)
    diff = compare(dict(bucket=np.asarray(expected).T), dict(bucket=np.asarray(actual)))
    # A positive entering store can end negative. Negative debt survives
    # the next dry interval, then dew, rainfall and overflow pay it back.
    sequence = np.arange(48)
    stores, wet, spill = jax.jit(exchange.intercept)(
        0.01,
        0.02,
        (sequence == 3) * 0.03,
        np.full(48, 1.2),
        sequence == 2,
        np.full(48, -0.003),
    )
    diff.update(
        compare(
            dict(canopy=stores[:4], wet=wet[:4], spill=spill[:4]),
            dict(
                canopy=np.array([-0.002, -0.002, 0.001, 0.02]),
                wet=np.array([0.012, 0.0, -0.003, 0.0012]),
                spill=np.array([0.0, 0.0, 0.0, 0.0098]),
            ),
        )
    )
    prior = jax.jit(exchange.surface_front)(np.array([0.8, -0.2]), np.array([0.1, 0.5]), np.array([0.4, 0.6]))
    diff.update(compare(dict(front=prior), dict(front=np.array([[0.4, 0.4], [-0.1, -0.1]]))))
    trans = jax.jit(exchange.partition)(
        0.3, 0.4, np.array([1.0, 0.0, 1.0]), np.array([False, False, True]), np.full(3, 4.0)
    )
    verify(trans[0] > 0.3 and trans[1] == trans[2] == 0, "partition must expose full range and close dry/dew")

    # No simulated teacher is needed. Wetness, US and h are checked against
    # the last half-hour of three days per window, using actual *end* root support.
    def diagnostics(dz, roots, mc, raw):
        return exchange.diagnose(dz, roots, mc, raw)

    inspect = jax.jit(diagnostics)
    for ex in examples:
        t = ex.target
        raw = exchange.multisoil_net._TABLE[ex.site.heat.njsc.item() - 1]
        for idx in (0, 364, 1824):
            stack = np.broadcast_to(t.moisture[idx], (48, 11))
            roots, us, h, growth, moisture = inspect(ex.site.water.dz, t.roots[idx], stack, raw)
            got = dict(roots=roots, us=us, h=h[-1], growth=growth[-1], moisture=moisture[-1])
            expected = dict(
                roots=t.roots[idx],
                us=t.us[idx],
                h=t.supply[idx, -1],
                growth=t.growth[idx, -1],
                moisture=t.wetness[idx, -1],
            )
            for k, v in compare(got, expected).items():
                diff[k] = max(v, diff.get(k, 0))
        dry = inspect(ex.site.water.dz, ex.site.initial_roots, np.full((48, 11), raw[3] - 0.001), raw)
        np.testing.assert_array_equal(dry[0], ex.site.initial_roots)
        np.testing.assert_array_equal(dry[1], 0)
        np.testing.assert_array_equal(dry[2], 0)
    return diff


def read(path):
    with zipfile.ZipFile(path) as z:
        loader = windows.Reader(z)
        seed, groups = windows.shuffle(windows.SAMPLE, 0, 2)
        verify(len(groups) == 1, "small probe only")
        examples, evidence = zip(*(loader.sample(*key) for key in groups[0]), strict=True)
        verify(set(z.namelist()) == loader.pins.keys() and len(z.namelist()) == len(loader.pins), "unrelated inputs")
        return (
            examples,
            forge_pool.norm(loader.catalog),
            dict(shuffle=seed, order=groups[0], evidence=evidence, pins=loader.pins),
        )


def replay(home, p, norm, batch, binding):
    """Continuous and resumed executions call the same forecast function. Labels are absent."""
    fn = jax.jit(
        jax.vmap(checkify.checkify(partial(model.integrate, states=True)), in_axes=(None, None, 0, 0, 0, 0, 0))
    )
    args = (p, norm, *batch[:-1])
    exe, build = forge_bench.build(fn, args)
    print("continuous build", build)
    (err, (end, (rec, states))), seconds = timed(exe, args)
    err.throw()
    np.testing.assert_array_equal(rec.clock, batch.days.end_clock)
    np.testing.assert_array_equal(rec.controls[:, 0, 1], batch.initial.boundary.humrel)
    np.testing.assert_array_equal(rec.controls[:, 0, 2], batch.initial.boundary.qsurf)
    np.testing.assert_array_equal(rec.controls[:, 1:, 1:3], rec.controls[:, :-1, 3:5])
    verify(np.isfinite(rec.obs).all() and rec.balance.max() < 1e-8, "continuous nonfinite or closure")
    cases = []
    continuation = None
    for cursor in (182, 365):
        previous = time_slice(states, cursor - 1)
        context = dict(**binding, clocks=previous.clock.tolist())
        path = home / f"state-{cursor}.npz"
        state_sha = restart.save(path, previous, context)
        restored = restart.restore(path, state_sha, context)
        for a, b in zip(jax.tree.leaves(previous), jax.tree.leaves(restored), strict=True):
            np.testing.assert_array_equal(a, b)
        section = slice(cursor, cursor + 365)
        inputs = (
            p,
            norm,
            batch.site,
            jax.device_put(restored),
            batch.params,
            batch.seed,
            time_slice(batch.days, section),
        )
        if continuation is None:
            continuation, restore_build = forge_bench.build(fn, inputs)
        (fault, (last, (rows, history))), elapsed = timed(continuation, inputs)
        fault.throw()
        errors = compare(
            dict(rows=rows, states=history, end=last),
            dict(
                rows=time_slice(rec, section),
                states=time_slice(states, section),
                end=time_slice(states, section.stop - 1),
            ),
        )
        cases.append(dict(cursor=cursor, pin=state_sha, clocks=context["clocks"], max_abs=errors, seconds=elapsed))
    report = dict(
        continuous_build=build,
        continuous_s=seconds,
        resume_build=restore_build,
        cases=cases,
        max_abs_canopy_soil_water_carbon=rec.balance.max(1).tolist(),
        signed_days=(rec.obs[:, :, 0] < 0).sum(1).tolist(),
        limited_intervals=rec.limited.sum(1).tolist(),
        signed_store_days=(states.boundary.store < -1e-8).sum(1).tolist(),
        last=end.clock.tolist(),
        stocks=rec.obs[:, 364::365, 2:4].tolist(),
    )
    write(home / "restart.json", report)
    return end, rec


def verify_update(path, p, new, state, gradient):
    before, after, grad = (forge_bench.snapshot(t) for t in (p, new, gradient))
    moments = forge_bench.snapshot(dict(adam=state))
    verify(before.keys() == after.keys() == grad.keys(), "optimizer tree")
    gnorm = float(np.sqrt(sum(np.vdot(g, g) for g in grad.values())))
    verify(np.isfinite(gnorm) and gnorm > 0 and all(np.isfinite(a).all() for a in moments.values()), "invalid gradient")
    # Fresh Adam, exact first-step reference independently formed from the returned gradients.
    changes, peaks = {}, {}
    for key, start in before.items():
        g = grad[key] / max(1.0, gnorm)
        expected = start - 1e-4 * g / (np.abs(g) + 1e-8)
        np.testing.assert_allclose(after[key], expected, atol=1e-12, rtol=0)
        changes[key] = float(np.max(np.abs(after[key] - start)))
        peaks[key] = float(np.max(np.abs(grad[key])))
    for component in p:
        verify(any(k.startswith(component + "_") and v > 0 for k, v in changes.items()), component + " not updated")
    verify(int(state[1][0].count) == 1, "Adam count")
    archive = {
        f"{kind}.{key}": value
        for kind, tree in (("initial", before), ("new", after), ("gradient", grad), ("state", moments))
        for key, value in tree.items()
    }
    pin = compact_package.save_npz(path, archive)
    check = compact_package.read_npz(path, pin)
    verify(restart.fingerprint(archive) == restart.fingerprint(check), "checkpoint roundtrip")
    return dict(
        pin=pin,
        gradient_norm=gnorm,
        max_change=changes,
        max_gradient=peaks,
        adam=1,
        initial=restart.fingerprint(before),
        updated=restart.fingerprint(after),
    )


def run(source, home):
    start = time.perf_counter()
    verify(
        platform.node().split(".")[0] in {f"ibtest0{i}" for i in range(1, 5)}
        and "SLURM_JOB_ID" not in os.environ
        and len(os.sched_getaffinity(0)) == 1,
        "free test CPU only",
    )
    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "binary64 test CPU")
    home.mkdir(exist_ok=False)
    print("loading", source)
    read_start = time.perf_counter()
    examples, norm, metadata = read(source)
    read_s = time.perf_counter() - read_start
    p = exchange.initialize()
    identity = dict(
        implementation=os.environ["ORCHIDEE_BENCH_GIT"],
        order=metadata["order"],
        weights=restart.fingerprint(forge_bench.snapshot(p)),
        source=forge_pool.digest(source),
    )
    write(
        home / "inputs.json",
        dict(
            **metadata,
            binding=identity,
            version=dict(
                python=sys.executable,
                jax=jax.__version__,
                numpy=np.__version__,
                optax=optax.__version__,
                node=platform.node(),
                cpu=sorted(os.sched_getaffinity(0)),
                interface=str(model.__file__),
            ),
            read_s=read_s,
            parameters=sum(a.size for a in jax.tree.leaves(p)),
            checks=operators(examples),
        ),
    )
    batch = forge_steps.stack(*(x._replace(initial=model.begin(x.initial)) for x in examples))
    upload = time.perf_counter()
    norm, batch = jax.block_until_ready(jax.device_put((norm, batch)))
    transfer_s = time.perf_counter() - upload
    end, records = replay(home, p, norm, batch, identity)
    print("joint differentiation, no teacher correction")
    args = (p, norm, batch, jax.device_put(np.asarray(objective.WEIGHT)))
    exe, build = forge_bench.build(jax.jit(objective.derivatives), args)
    print("joint build", build)
    tick = time.perf_counter()
    device = jax.block_until_ready(exe(*args))
    seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    loss, grad, initial, (err, terms, aux) = jax.device_get(device)
    err.throw()
    verify(
        np.isfinite(loss)
        and np.isfinite(terms).all()
        and np.isfinite(initial).all()
        and all(np.isfinite(g).all() for g in jax.tree.leaves(grad)),
        "rejected batch",
    )
    readback = time.perf_counter() - tick
    final, stocks, truth, budgets, counts = aux
    pair = compare(
        dict(final=final, stocks=stocks, budget=budgets),
        dict(final=end, stocks=records.obs[:, 364::365, 2:4], budget=records.balance.max(1)),
    )
    optimizer_args = (p, objective.OPTIMIZER.init(p), device[1])
    optimizer, adam_build = forge_bench.build(jax.jit(objective.propose), optimizer_args)
    (new, adam), adam_s = timed(optimizer, optimizer_args)
    proof = verify_update(home / "probe-only.npz", p, new, adam, grad)
    verify(proof["initial"] == identity["weights"], "initial weights")
    print("one accepted update", float(loss), proof["gradient_norm"], seconds, adam_s)
    # Reuse the identical differentiated executable and unchanged initial
    # weights. A terminal-only cotangent cannot reach day zero through the
    # teacher, the inventory baseline or an optimizer update. No second step.
    terminal = np.zeros(len(objective.WEIGHT))
    terminal[-1] = 1.0
    (value, gt, start_mc, (fault, tt, tail)), audit_s = timed(exe, (*args[:-1], jax.device_put(terminal)))
    fault.throw()
    compare(dict(terms=terms, stocks=stocks), dict(terms=tt, stocks=tail[1]))
    np.testing.assert_allclose(value, terms[:, -1].mean(), rtol=1e-12, atol=1e-15)
    magnitude = float(np.sqrt(sum(np.vdot(g, g) for g in jax.tree.leaves(gt))))
    cross = np.linalg.norm(start_mc, axis=1)
    verify(
        np.isfinite(magnitude) and magnitude > 0 and np.isfinite(cross).all() and (cross > 0).all(), "growth adjoint"
    )
    report = dict(
        binding=identity,
        build=build,
        execution_s=seconds + readback + adam_s,
        gradient_s=seconds,
        gradient_readback_s=readback,
        adam_build=adam_build,
        adam_s=adam_s,
        terminal_check=dict(
            loss=float(value),
            weight_gradient_norm=magnitude,
            day_zero_mc_norm=cross.tolist(),
            seconds=audit_s,
            updates=0,
        ),
        transfer_s=transfer_s,
        read_s=read_s,
        loss=float(loss),
        names=objective.NAMES,
        weights=objective.WEIGHT,
        terms=terms.tolist(),
        prediction=stocks.tolist(),
        target=truth.tolist(),
        events=counts.tolist(),
        max_abs=pair,
        update=proof,
        attempted=len(examples),
        accepted=len(examples),
        mean_batch_size=len(examples),
        updates=1,
        wall_s=time.perf_counter() - start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    write(home / "probe.json", report)
    write(home / "complete.json", {path.name: forge_pool.digest(path) for path in sorted(home.iterdir())})
    print("passed", report["loss"], proof["gradient_norm"], seconds, report["peak_mib"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
