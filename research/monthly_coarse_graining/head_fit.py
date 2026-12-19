"""Isolate 11 allocation-moisture outputs while keeping all state derivatives.

Run this experiment on the three long training trajectories only. The
physical thresholds, network forward, and moisture objective stay fixed.
"""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import daily_fit, daily_joint, long_fit, long_labels, long_panel, resource_fit, shared_fit
from .compact_run import compile_checked, execute
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

SOURCES = resource_fit.SOURCES + ("head_fit",)
START = 15
WIDTH = 26
CONTROL_SITE = "189.0-093.0"


def projected(p):
    """Freeze parameters, including trunk, without detaching recurrent state."""
    import jax
    import jax.numpy as jnp

    w, b = p["out"]
    verify(w.ndim == 2 and w.shape[1] == WIDTH and b.shape == (WIDTH,), "daily decoder columns")
    frozen = jax.tree.map(jax.lax.stop_gradient, p)
    columns = jnp.arange(WIDTH) >= START
    frozen["out"] = tuple(jnp.where(columns, x, y) for x, y in zip(p["out"], frozen["out"], strict=True))
    return frozen


def objective(p, norm, *rest, emphasis):
    return resource_fit.objective(projected(p), norm, *rest, auxiliary="moisture", emphasis=emphasis)


def compare_trees(full, masked):
    """Prove both inactivity off target and retained gradients on target."""
    import jax

    active = 0
    maximum = 0.0
    for name, tree in full.items():
        for a, b in zip(jax.tree.leaves(tree), jax.tree.leaves(masked[name]), strict=True):
            a, b = np.asarray(a), np.asarray(b)
            verify(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "gradient arrays")
            if name == "out":
                np.testing.assert_array_equal(b[..., :START], 0.0)
                u, v = a[..., START:], b[..., START:]
                np.testing.assert_allclose(u, v, atol=1e-10, rtol=1e-10)
                maximum = max(maximum, float(abs(u - v).max()))
                active += int(np.count_nonzero(v))
            else:
                np.testing.assert_array_equal(b, 0.0)
    verify(active > 0, "no active moisture derivative")
    return dict(nonzero=active, max_abs=maximum)


def check(args, proc, r, ds, p, norm, fn, begin):
    import jax

    t, c = begin
    arguments = jax.device_put((p, norm, *ds.get(CONTROL_SITE, "base")))
    rows = []
    samples = {}
    for name, f in (
        ("original", partial(resource_fit.objective, auxiliary="moisture", emphasis=args.emphasis)),
        ("restricted", fn),
    ):
        exe, build = compile_checked(jax.value_and_grad(f, has_aux=True), *arguments)
        result, timing = execute(exe, *arguments)
        rows.append(jax.device_get(result))
        samples[name] = dict(build=build, sample=timing)
        del exe
    ((value, other), g), ((restricted, items), masked) = rows
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10), (value, other), (restricted, items)
    )
    results = compare_trees(g, masked)
    r.update(
        control_site=CONTROL_SITE,
        arm="base",
        loss=float(value),
        restricted_loss=float(restricted),
        parts=items[0].tolist(),
        stats=items[1].tolist(),
        gradients=results,
        samples=samples,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
    )
    verify(ds.recheck() == ds.roster and scripts(SOURCES) == r["source"], "control sources changed")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", r)
    print(r["loss"], r["restricted_loss"], results, r["cpu_s"], r["peak_mib"], flush=True)


def run(args):
    verify(
        args.fit is not None
        and args.step is None
        and args.prefix is None
        and args.years == 6
        and args.seed == 17
        and args.batch == 1
        and args.epochs == 8
        and args.rate in (0.0001, 0.001)
        and args.emphasis == 1.0,
        "head training plan",
    )
    proc, r, original, begin = shared_fit.setup(args)
    verify(r["physics"] == long_panel.PHYSICS, "physical tree")
    p, norm, receipt = long_fit.start(args.fit, original.roster, r["network"])
    ds = resource_fit.Dataset(args, r["runtime"], original.roster)
    r.update(
        kind="allocation_moisture_head",
        source=scripts(SOURCES),
        starting=receipt,
        days=long_labels.DAYS,
        arms=list(daily_fit.FIT_ARMS),
        components=daily_joint.TERMS + resource_fit.AUXILIARY,
        summary=daily_joint.SUMMARY + resource_fit.STATS,
        experiment=dict(
            auxiliary="moisture",
            columns=list(range(START, WIDTH)),
            editable=(p["out"][0].shape[0] + 1) * (WIDTH - START),
            block=long_fit.BLOCK,
            training=ds.admission,
        ),
    )
    fn = partial(objective, emphasis=args.emphasis)
    if args.control:
        return check(args, proc, r, ds, p, norm, fn, begin)
    tasks = list(shared_fit.steps(ds, args.epochs, args.seed, args.batch))
    shared_fit.train(args, proc, r, ds, (p, norm), ds.get, fn, tasks, begin, sources=SOURCES, recheck=ds.recheck)


if __name__ == "__main__":
    parser = shared_fit.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--control", action="store_true")
    for key in ("physical", "labels"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
