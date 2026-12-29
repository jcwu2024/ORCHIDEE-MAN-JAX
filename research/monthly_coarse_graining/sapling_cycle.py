"""D14 continuous cohort updates, yearly AD boundaries, optionally prefetched one window ahead."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import sapling_bench as bench
from . import sapling_plan as plan
from . import sapling_step as step
from .delivery_capture import verify
from .joint_common import fingerprint


def fetch(rows, phase, day, memory):
    t = perf_counter()
    parts = step.host_window(rows, phase, day, memory)
    t1 = perf_counter()
    ready = jax.block_until_ready(jax.device_put(parts))
    return ready, dict(offset=day, bytes=bench.bytes_of(parts), pack_s=t1 - t, transfer_s=perf_counter() - t1)


def blocks(rows, spec, years, memory, ahead):
    """One extra input at most. No annual carry is passed through the prefetch worker."""
    offsets = range(0, 365 * years, spec.detach_days)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = None
        for i, k in enumerate(offsets):
            begin = perf_counter()
            if future is None:
                parts, meta = fetch(rows, spec.phase, k, memory)
            else:
                parts, meta = future.result()
            meta["waiting_s"] = perf_counter() - begin
            if ahead and i + 1 < len(offsets):
                future = pool.submit(fetch, rows, spec.phase, offsets[i + 1], memory)
            yield parts, meta


def advance(spec, years, rows, p, opt, norm, timer, *, parallel, n, hidden, growth, prefetch, proof=None):
    """A single ordered station batch. Keep the caller's Adam unless a stage boundary resets it."""
    conditional = spec.phase == "P"
    verify(0 < years <= spec.years and years % spec.step_years == 0, "unfinished optimizer interval")
    width = len(rows)
    shape = (n,) if parallel else ()
    alive = np.ones(n, bool)
    anchor = jnp.zeros(shape + (width, 2), dtype=jnp.float64)
    ref = jnp.zeros((width, 2), dtype=jnp.float64)
    count = spec.step_years * 365 // spec.detach_days
    previous = None
    initial_count = np.asarray(opt[1][0].count).reshape(n).copy()
    events = []
    anchors = []
    step_rows = []
    times = blocks(rows, spec, years, hidden, prefetch)
    start = perf_counter()
    update = step.update(spec.rate, parallel)
    gkey = f"adam-{spec.rate}-{width}"
    for i, (part, event) in enumerate(times, 1):
        if i % count == 1 or count == 1:
            acc = jax.tree.map(jnp.zeros_like, p)
        k = event["offset"]
        cold = k == 0
        year = (k + spec.detach_days + 364) // 365
        weight = 0.0 if conditional else plan.strength(spec.phase, year, growth)
        fn = step.differentiate(conditional, cold, parallel)
        key = ("P" if conditional else "autonomous") + ("-cold" if cold else "-warm") + f"-{width}"
        inp = step.opening(previous, part)
        args = (p, norm, inp, anchor, ref, weight, acc)
        result, elapsed = timer.run(key, fn, args)
        err, valid, loss, previous, terms, stats, acc = result
        issues = step.reasons(err, valid, parallel, n)
        alive &= np.array([why is None for why in issues])
        event.update(
            index=i,
            year=year,
            cold=cold,
            compute_s=elapsed,
            weight=weight,
            reasons=issues,
            alive=alive.tolist(),
            loss=finite_list(loss, alive, n),
        )
        if not conditional:
            clock = 48 * (k + spec.detach_days)
            actual = np.asarray(previous.clock).reshape(n, width)
            verify(np.all(actual[alive] == clock), "lost a day or year boundary")
            end = stats[..., 2:4]
            truth = part[-1].obs[:, -1, 2:4]
            event.update(
                clock=clock,
                stock=finite_list(end, alive, n),
                reference=np.asarray(truth).tolist(),
                balance=finite_list(stats[..., 7], alive, n),
            )
            if year % 5 == 0:
                anchors.append(
                    dict(
                        year=year,
                        predicted_change=finite_list(end - anchor, alive, n),
                        reference_change=np.asarray(truth - ref).tolist(),
                        loss=finite_list(terms[..., -2:], alive, n),
                    )
                )
                if proof is not None and weight and year in (5, years) and np.all(alive):
                    # Recompute exactly this final year with the SAME entering state and accumulated
                    # gradients. This discarded path never influences the next year or optimizer step.
                    counterfactual = intervention(timer, key, fn, args, result, year, parallel, n, truth)
                    if i % count:
                        # No optimizer event at year five in F. Do not keep the gradient tape.
                        counterfactual.pop("control")
                    proof.append(counterfactual)
                anchor, ref = end, truth
        events.append(event)
        if i % count == 0:
            mask = jax.device_put(alive if parallel else alive[0])
            (valid, new, mom, gn, dn), t = timer.run(gkey, update, (p, opt, acc, count, mask))
            accepted = np.asarray(valid).reshape(n)
            verify(np.all(~accepted | alive), "masked update leaked")
            lost = alive & ~accepted
            alive &= accepted
            step_rows.append(
                dict(
                    year=year,
                    segments=count,
                    updated=accepted.tolist(),
                    adam_s=t,
                    numerical_reject=lost.tolist(),
                    count=np.asarray(mom[1][0].count).reshape(n).tolist(),
                    grad_norm=finite_list(gn, alive, n),
                    step_norm=finite_list(dn, alive, n),
                )
            )
            if proof and proof[-1]["year"] == year and "control" in proof[-1]:
                control = proof[-1].pop("control")
                baseline, dt = timer.run(gkey, update, (p, opt, control, count, mask))
                if np.asarray(baseline[0]).all() and alive.all():
                    proof[-1].update(adam_control_s=dt, parameter_effect=difference(baseline[1], new))
                else:
                    proof[-1].update(adam_control_s=dt, unavailable="rejected step")
            p, opt = new, mom
            print(
                "progress",
                spec.phase,
                spec.epoch,
                year,
                "accepted",
                alive.tolist(),
                "Adam",
                step_rows[-1]["count"],
                flush=True,
            )
            if not alive.any():
                break
    attempts = years // spec.step_years
    for j in range(len(step_rows), attempts):
        step_rows.append(dict(year=(j + 1) * spec.step_years, updated=[False] * n, reason="no valid entering state"))
    actual = np.asarray(opt[1][0].count).reshape(n)
    success = np.sum([v["updated"] for v in step_rows], axis=0)
    np.testing.assert_array_equal(success, actual - initial_count)
    report = dict(
        wall_s=perf_counter() - start,
        segments=events,
        intervals=step_rows,
        anchors=anchors,
        step_count=success.tolist(),
        opportunities=attempts,
        stations=width,
        years=years,
        begin_count=initial_count.tolist(),
        end_count=actual.tolist(),
        phase=spec.phase,
        epoch=spec.epoch,
        rate=spec.rate,
        memory=bench.record_mem(),
        prefetch=prefetch,
    )
    return p, opt, previous, report


def finite_list(x, valid, n):
    """Keep diagnostics of failed lanes out of numeric summary, while preserving their reasons."""
    a = np.asarray(x).reshape(n, -1)
    return [v.tolist() if ok and np.isfinite(v).all() else None for v, ok in zip(a, valid, strict=True)]


def difference(before, after):
    lo = hi = 0.0
    peak = 0.0
    for left, right in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True):
        x = np.asarray(left)
        d = np.asarray(right) - x
        lo += float(np.sum(x * x))
        hi += float(np.sum(d * d))
        peak = max(peak, float(np.max(np.abs(d))))
    return dict(norm=float(np.sqrt(hi)), relative=float(np.sqrt(hi / lo)) if lo else None, maximum=peak)


def intervention(timer, key, fn, args, result, year, parallel, n, truth):
    other, t = timer.run(key, fn, (*args[:-2], 0.0, args[-1]))
    err, valid, loss, end, parts, stats, control = other
    verify(not any(step.reasons(err, valid, parallel, n)), "failed zero-change control")
    # The ecosystem state includes boolean masks. Test equality directly for all dtypes.
    jax.tree.map(np.testing.assert_array_equal, jax.device_get(end), jax.device_get(result[3]))
    np.testing.assert_array_equal(stats, result[5])
    anchor, reference = args[3:5]
    change = np.asarray(stats[..., 2:4] - anchor)
    target = np.asarray(truth - reference)
    scale = np.maximum(0.25, 0.1 * np.abs(target))
    value = (change - target) / scale
    expected = (np.where(np.abs(value) <= 1, 0.5 * value**2, np.abs(value) - 0.5)).mean(-1)
    np.testing.assert_allclose(np.asarray(result[2] - loss), expected, atol=1.0e-11, rtol=1.0e-11)

    # Independent analytic derivative of the averaged terminal Huber w.r.t. the two stocks.
    def endpoint(stock):
        return step.increment(stock, truth, anchor, reference).mean()

    d = jax.grad(endpoint)(stats[..., 2:4])
    exact = np.clip(value, -1, 1) / scale / value.size
    np.testing.assert_allclose(d, exact, atol=2.0e-13, rtol=2.0e-13)
    return dict(
        year=year,
        control_s=t,
        control=control,
        unchanged_state=True,
        endpoint_huber=expected.tolist(),
        stock_derivative_error=float(np.max(np.abs(np.asarray(d) - exact))),
        added_gradient=difference(control, result[-1]),
    )


def run(a, dest, r, rows, weights, catalog, index):
    """One real batch or a shortened P→J→A→F passage. All resulting states are disposable."""
    from . import sapling_io as io

    parallel = a.mapping == "vmap"
    n = len(a.seeds)
    p, opt, norm = bench.system(weights, catalog, a, r)
    timers = bench.Timers(r)
    r["cycles"] = []
    r["proof"] = []
    if a.passage:
        path = [
            (s, 1 if s.phase == "P" else (2 if s.phase == "J" else a.years))
            for s in plan.curriculum()
            if s.phase != "F" or s.epoch == 1
        ]
    else:
        path = [(plan.stage(a.phase), a.years)]
    last = None
    joint_rows = None
    for spec, years in path:
        if spec.phase != last:
            if last:
                opt = step.joined([step.optimizer(spec.rate).init(w) for w in step.split(p, parallel, n)], parallel)
            verify(not np.asarray(opt[1][0].count).any(), "phase boundary must reset Adam")
        if a.passage and spec.phase != "P":
            if joint_rows is None:
                names = r["batch"]["sites"]
                t = perf_counter()
                joint_rows, hashes = io.read(catalog, index, names, "J")
                verify(hashes == r["batch"]["shards"], "different station set")
                r["joint_read_s"] = perf_counter() - t
            inputs = joint_rows
        else:
            inputs = rows
        # Each phase and epoch gets its own true 1961 start. Only step boundaries
        # within an ordered batch retain the previous biological state.
        begin = fingerprint((p, opt))
        proof = []
        p, opt, final, report = advance(
            spec,
            years,
            inputs,
            p,
            opt,
            norm,
            timers,
            parallel=parallel,
            n=n,
            hidden=plan.SIZES[a.arm][1],
            growth=a.growth,
            prefetch=a.prefetch,
            proof=proof,
        )
        report.update(begin=begin, end=fingerprint((p, opt)))
        r["cycles"].append(report)
        r["proof"].append(proof)
        if not all(report["step_count"]):
            break
        last = spec.phase
    r["memory"]["final"] = bench.record_mem()
    if all(m == report["opportunities"] for m in report["step_count"]):
        bench.capture(dest, r, "final", dict(weights=p, adam=opt, carry=final), parallel, n)
    r["passed"] = len(path) == len(r["cycles"]) and all(
        all(c == v["opportunities"] for c in v["step_count"]) for v in r["cycles"]
    )
    if a.growth and r["passed"]:
        for row, evidence in zip(r["cycles"], r["proof"], strict=True):
            if row["phase"] in ("A", "F"):
                verify(
                    {x["year"] for x in evidence} == {5, row["years"]}
                    and all(x["added_gradient"]["norm"] > 0 for x in evidence)
                    and evidence[-1]["parameter_effect"]["norm"] > 0,
                    "no end gradient or update change",
                )
