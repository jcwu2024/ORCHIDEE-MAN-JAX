"""Check the D3 weather-only cache against uninterrupted 50-year parameter calls."""

import numpy as np

from . import bridge_origin_data, compact_run, large_cost
from . import teacher_bulk as bulk
from . import teacher_bulk_inputs as source
from .delivery_capture import verify
from .fit_horizon import write

PROTOCOL = "fca2273fdf03c7d1a192cf0b470b0770b16df12198d6bd67f7185b0125686b43"
MODELS = ("m48", "lstm")
SOURCES = (*large_cost.SOURCES, "large_inference", "large_inference_check")
NOMINAL = (1.0, 1.0, 1.0, 1.0)
CHANGED = (1.1, 1.0, 1.0, 1.0)
TOL = 1.0e-8


def comparison(raw, cached):
    import jax

    verify(jax.tree.structure(raw) == jax.tree.structure(cached), "state or trajectory schema")
    worst = 0.0
    count = discrete = 0
    for a, b in zip(jax.tree.leaves(raw), jax.tree.leaves(cached), strict=True):
        a, b = np.asarray(a), np.asarray(b)
        verify(a.shape == b.shape and a.dtype == b.dtype, "shape or precision")
        if np.issubdtype(a.dtype, np.inexact):
            verify(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite state")
            worst = max(worst, float(np.max(abs(a - b), initial=0)))
            count += a.size
        else:
            np.testing.assert_array_equal(a, b)
            discrete += a.size
    np.testing.assert_array_equal(raw[1].obs[:, 0] == 0, cached[1].obs[:, 0] == 0)
    verify(worst <= TOL, f"daily or terminal difference {worst}")
    return dict(discrete=discrete, continuous=count, zero_mask_equal=True, max_absolute=worst)


def gradient(raw, cached):
    def vec(x):
        v, g = x
        verify(v.shape == () and g.shape == (4,), "projection or gradient shape")
        return np.r_[v, g]

    a, b = vec(raw), vec(cached)
    verify(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite scalar or multiplier gradient")
    np.testing.assert_allclose(b, a, atol=TOL, rtol=TOL)
    return dict(raw=a.tolist(), cached=b.tolist(), absolute=abs(b - a).tolist())


def measured(fn, args, *, change=False):
    """Use one executable for the two multiplier settings. Exclude validation and transfers."""
    import jax

    exe, build = compact_run.compile_checked(fn, *args)
    first, warm = compact_run.execute(exe, *args)
    calls = []
    for _ in range(3):
        out, elapsed = compact_run.execute(exe, *args)
        calls.append(elapsed)
        jax.tree.map(np.testing.assert_array_equal, first, out)
        del out
    result = dict(
        build=build,
        warmup=warm,
        calls=calls,
        **{"median_" + key: float(np.median([r[key] for r in calls])) for key in ("wall_s", "cpu_s")},
    )
    if not change:
        return result, first
    second, result["changed"] = compact_run.execute(exe, jax.device_put(np.array(CHANGED)), *args[1:])
    return result, jax.device_get((first, second))


def work(args, record):
    import jax

    from . import large_inference as fixed
    from . import large_speed as speed

    model = args.stage.split("-")[1]
    site, root = large_cost.SITE, args.root
    verify(args.site == site and args.cpu == 14 and model in MODELS, "one-core repeat pair")
    large_cost.check_run(root)
    bulk.store.origin.verified(bulk.HERE / "LARGE_INFERENCE_PROTOCOL.md", PROTOCOL)
    old = f"cost-{model}-speed"
    control, pin = bulk.receipt(source.successful(root, site, old), old, site, large_cost.SOURCES)
    record.update(protocol=PROTOCOL, architecture=model, control=pin, changes=[NOMINAL, CHANGED])
    sample, p, norm = large_cost.initialize(root, model, record)
    del sample
    verify(
        control["speed"]["status"] == "ok"
        and control["protocol"] == large_cost.PROTOCOL
        and all(
            record[k] == control[k]
            for k in ("runtime", "cpu", "architecture", "seed", "norm", "inputs", "index", "accept", "parameters")
        ),
        "unmatched speed control",
    )
    start, days, _, _ = source.load(source.inputs(root, site), site, digest=record["inputs"])
    case = bridge_origin_data.Case(**start, days=days)
    verify(len(days.end_clock) == 18250, "expected 50 years")
    (q, origin, p, norm, weights), record["put"] = compact_run.measured(
        lambda: jax.block_until_ready(jax.device_put((np.array(NOMINAL), case, p, norm, speed.projection(50))))
    )
    full = (origin, p, norm)
    record["prepare"], cache = measured(fixed.prepare, full)
    record["resident_bytes"] = sum(v.nbytes for v in jax.tree.leaves(cache))
    record["cache_bytes"] = sum(v.nbytes for v in jax.tree.leaves(cache.subsequent.code))
    record["timing"] = {}
    for phase, original, fast, suffix in (
        ("forward", speed.trajectory, fixed.trajectory, ()),
        ("reverse", speed._reverse, fixed.value_and_grad, (weights,)),
    ):
        part = record["timing"][phase] = {}
        part["raw"], a = measured(original, (q, *full, *suffix), change=True)
        part["cached"], b = measured(fast, (q, cache, *suffix), change=True)
        part["speedup"] = part["raw"]["median_wall_s"] / part["cached"]["median_wall_s"]
        check = comparison if phase == "forward" else gradient
        part["comparisons"] = [check(one, two) for one, two in zip(a, b, strict=True)]
        if phase == "forward":
            verify(not np.array_equal(a[0][1].obs, a[1][1].obs), "insensitive physical input")
            part["diagnostics"] = [speed.diagnostics(case, one, None) for one in a]
            verify(
                part["diagnostics"][0]["terminal"]
                == control["speed"]["signed"]["forward"]["warmup"]["diagnostics"]["terminal"],
                "baseline terminal",
            )
        else:
            prior = control["speed"]["signed"]["duality"]
            np.testing.assert_allclose(
                part["comparisons"][0]["raw"],
                [prior["reverse_value"], *prior["multiplier_gradient"]],
                atol=TOL,
                rtol=TOL,
            )
        part["memory"] = speed._memory()
        write(args.output / (phase + ".json"), part)
        print(
            model, phase, part["raw"]["median_wall_s"], part["cached"]["median_wall_s"], part["comparisons"], flush=True
        )
        del a, b
    bulk.store.origin.verified(bulk.HERE / "LARGE_INFERENCE_PROTOCOL.md", PROTOCOL)
    large_cost.check_run(root)


if __name__ == "__main__":
    args = bulk.arguments(__doc__, ["reuse-" + key for key in MODELS]).parse_args()
    verify(args.site == large_cost.SITE, "only 021")
    bulk.job(args, SOURCES, work)
