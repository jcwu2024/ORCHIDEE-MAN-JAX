"""Isolated single-model D15 update. Compiled segments keep separate AD tapes."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import forge_bench
from research.monthly_coarse_graining import sapling_bench as bench
from research.monthly_coarse_graining import sapling_step as step
from research.monthly_coarse_graining.delivery_capture import verify


class Interval:
    """A prepared interval always has five segments. No gradient crosses an invocation."""

    def __init__(self, spec, rate):
        self.spec = spec
        self.rate = rate
        self.conditional = spec.phase == "P"
        self.built = {}
        self.build = {}
        self.hot_args = None
        verify(spec.step_years * 365 == 5 * spec.detach_days, "expected five segments")

    def prepare(self, examples, start):
        verify(start % (365 * self.spec.step_years) == 0, "partial interval")
        t = perf_counter()
        host = [step.host_window(examples, self.spec.phase, start + i * self.spec.detach_days, 96) for i in range(5)]
        meta = dict(offset=start, pack_s=perf_counter() - t, size=bench.bytes_of(host))
        t = perf_counter()
        blocks = jax.block_until_ready(jax.device_put(host))
        meta["transfer_s"] = perf_counter() - t
        return blocks, meta

    def compile(self, key, args):
        if key not in self.built:
            fn = (
                step.update(self.rate, False)
                if key == "adam"
                else step.differentiate(self.conditional, key == "cold", False)
            )
            self.built[key], item = forge_bench.build(fn, args)
            self.build[key] = item
            print("built", key, item, flush=True)
            m = bench.record_mem()["device"]
            if m.get("bytes_limit"):
                verify(m["bytes_in_use"] + item["temp"] + item["output"] < m["bytes_limit"] * 0.92, "GPU pool")
        return self.built[key]

    def run(self, blocks, p, moments, norm, *, width, start=0, previous=None, anchor=None, defer=True):
        """Caller checks accepted before using the resulting carry. Reject the whole interval on any error."""
        verify(len(blocks) == 5 and (previous is None) == (start == 0), "opening state")
        t = perf_counter()
        if anchor is None:
            verify(start == 0 or self.conditional, "missing previous stocks")
            anchor = (jnp.zeros((width, 2), dtype=jnp.float64),) * 2
        acc = jax.tree.map(jnp.zeros_like, p)
        records, durations = [], []
        wait = 0.0
        dispatch = 0.0
        clocks = []
        for i, part in enumerate(blocks):
            cold = previous is None
            inputs = step.opening(previous, part)
            args = (p, norm, inputs, *anchor, 0.0, acc)
            key = "cold" if cold else "warm"
            if key == "warm" and self.hot_args is None:
                self.hot_args = args
            exe = self.compile(key, args)
            tick = perf_counter()
            res = exe(*args)
            dispatch += perf_counter() - tick
            if not defer:
                jax.block_until_ready(res)
                durations.append(perf_counter() - tick)
            err, ok, loss, previous, terms, stats, acc = res
            clock = () if self.conditional else previous.clock
            records.append((err, ok, loss, clock, terms, stats))
            if not defer:
                read = perf_counter()
                records[-1] = jax.device_get(records[-1])
                wait += perf_counter() - read
        tick = perf_counter()
        # Only small observables and check flags cross this boundary. Adam, memory,
        # and gradients remain resident. Annual errors are never reduced to one flag.
        if defer:
            records = jax.device_get(records)
        issues = []
        for i, (err, ok, loss, clock, terms, stats) in enumerate(records):
            issue = err.get() or (None if ok else "nonfinite loss, terms or diagnostics")
            issues.append(issue)
            if not self.conditional and not any(issues):
                expected = 48 * (start + (i + 1) * 365)
                verify(np.all(clock == expected), "annual clock")
                verify(np.max(np.abs(stats[:, 7])) < 1e-8, "carbon")
                clocks.append(expected)
        wait += perf_counter() - tick
        alive = not any(issues)
        args = (p, moments, acc, 5, jax.device_put(np.bool_(alive)))
        adam = self.compile("adam", args)
        tick = perf_counter()
        accepted, q, m, gn, dn = jax.block_until_ready(adam(*args))
        dt = perf_counter() - tick
        passed, g, d, count, sched = jax.device_get(
            (accepted, gn, dn, m[1][0].count, () if self.conditional else m[1][1].count)
        )
        end = perf_counter() - t
        verify(not passed or alive, "accepted invalid segment")
        if not self.conditional:
            verify(int(count) == int(sched), "schedule cursor")
        event = dict(
            defer=defer,
            elapsed_s=end,
            dispatch_s=dispatch,
            wait_and_checks_s=wait,
            blocking_segments_s=durations,
            adam_s=dt,
            accepted=bool(passed),
            count=int(count),
            issues=issues,
            clocks=clocks,
            grad_norm=float(g) if np.isfinite(g) else None,
            update_norm=float(d) if np.isfinite(d) else None,
        )
        report = [(r[2], r[4], r[5]) for r in records]
        data = dict(weights=q, adam=m, carry=previous, grad=acc, loss=report)
        if self.conditional:
            data["discrete"] = [r[5].astype(np.int64) for r in records]
            data["support"] = previous[1] != 0
        else:
            data["discrete"] = [r[5][:, [4, 5, 6, 8]].astype(np.int64) for r in records]
            data["support"] = previous.roots != 0
        return event, data
