"""Reproduce the archived two-year graph exactly, saving daily signed responses."""

import jax
import numpy as np

from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_grad as grad
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import experiment, phase_grad


def diagnostic(base, jvp, minus, plus, h):
    left, right, fd = ec.differences(minus, base, plus, h)
    scaled = ec.gap(jvp, fd)
    misses = np.argwhere(scaled > 1)
    absolute = abs(jvp - fd)
    days = [np.flatnonzero(absolute.max(axis=1) > v) + 1 for v in (1e-4, 1e-3, 0.01, 0.1)]
    return dict(
        first_daily_miss=[int(misses[0, 0]) + 1, compact_run.OBS[misses[0, 1]]] if len(misses) else None,
        first_daily_over=[int(d[0]) if len(d) else None for d in days],
        max_abs=float(absolute.max()),
        max_lr=float(abs(left - right).max()),
        prefix=[grad.checkpoints(d, phase_grad.PREFIXES).tolist() for d in (left, right, fd)],
    )


def run(args, record):
    """Full-length original graph for selected directions only. No admission decision."""
    protocol, row, _, start, met = ec.prepare(args, record)
    old = ec.frozen(args.root, row)
    first = jax.tree.map(lambda a: a[0], met)
    inputs = ec.device(start, first, compact_run.interval(met, 48, 1, 729))
    invoke = ec.execute(record)
    record.update(
        through=1962,
        last_clock=35040,
        axes={},
        daily_thresholds=[1e-4, 1e-3, 0.01, 0.1],
        prefix_order=["left", "right", "central"],
    )

    def sim(q, label, *, tangent=False):
        name = "tangent" if tangent else "forward"
        out = invoke(name, getattr(phase_grad, name), label, jax.device_put(q), *inputs)
        flags, events, clock = out[-1]
        verify(int(clock) == 35040, label)
        return tuple(map(np.asarray, (out[0], flags, events, *out[1:-1])))

    base, flags, events = sim(np.ones(4), "base")

    def cp(a):
        return grad.checkpoints(a, phase_grad.PREFIXES)

    record["frozen_base"] = ec.zero(cp(base), old["base"])
    repeat = sim(np.ones(4), "zero")
    for a, b in zip((base, flags, events), repeat, strict=True):
        np.testing.assert_array_equal(a, b)
    verify(ec.zero(base, repeat[0])["bits_changed"] == 0, "repeat changed")
    record["base"] = store.saved(args.output / "base.npz", dict(obs=base, flags=flags, events=events))
    for name in row["focus"]:
        i = compact_run.PARAMS.index(name)
        v = np.eye(4)[i]
        primal, active, counts, jvp = sim(v, name, tangent=True)
        np.testing.assert_allclose(primal, base, atol=2e-9, rtol=1e-10)
        np.testing.assert_array_equal(active, flags)
        np.testing.assert_array_equal(counts, events)
        r = record["axes"][name] = dict(
            primal=ec.zero(primal, base),
            frozen_jvp=ec.zero(cp(jvp), old["jvp"][i]),
            tangent=store.saved(args.output / f"{name}.npz", dict(primal=primal, jvp=jvp)),
            probes=[],
        )
        for h in protocol["original_h"] + protocol["extra_h"]:
            pair = [sim(1 + s * h * v, f"{name} {s * h:g}") for s in (-1, 1)]
            data = {k: np.stack(a) for k, a in zip(("obs", "flags", "events"), zip(*pair, strict=True), strict=True)}
            probe = diagnostic(base, jvp, *data["obs"], h)
            probe.update(h=h, sha=store.saved(args.output / f"{name}-{h:g}.npz", data))
            if h in protocol["original_h"]:
                expected = next(o for o in old["probes"] if o["step"] == h)
                probe["frozen_fd"] = ec.zero(probe["prefix"][2], expected["difference"][i])
            r["probes"].append(probe)
            print(name, h, probe["first_daily_miss"], probe["first_daily_over"], probe.get("frozen_fd"), flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES)
