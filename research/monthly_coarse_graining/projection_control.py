"""Preflight test for the training-only observation projection experiment."""

from functools import partial
from time import perf_counter, process_time

import numpy as np

from . import compact_package, rooted_fit, rooted_span_check
from . import projection_fit as fit
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts


def oracle(obs, truth):
    """Independent least-squares projection, without using the training SVD basis."""
    z = {key: fit.segments(value) for key, value in truth.items()}
    y = fit.segments(obs)
    results = []
    for i in range(2):
        s = fit.inverse.normalize(z["base"][i])
        err = (y[i] - z["base"][i]) / s
        m = np.column_stack([(z[a][i] - z[b][i]) / s for a, b in fit.ARM_PAIRS])
        projected = m @ np.linalg.lstsq(m, err, rcond=None)[0]
        results.append([np.sqrt(1.0 + np.mean(v**2)) - 1.0 for v in (err, projected)])
    return np.mean(results, axis=0)


def run(args):
    proc, r, ds, begin, (p, norm) = fit.matched(args)
    import jax

    from . import rooted_model

    verify(args.resume is None, "preflight runs from the first release")
    site = "021.0-111.0"
    sources = fit.SOURCES + ("rooted_span_check", "projection_control")
    arms = {k: ds.read(site, k)[2] for k in fit.shared_fit.fit.FIT_ARMS}
    ref, axes = fit.reference(arms)
    r.update(site=site, arm="base", source=scripts(sources), axes=axes, plan=sha(fit.PLAN.read_bytes()), runs={})
    args.output.mkdir(parents=True, exist_ok=False)
    sample = ds.coupled(site, "base")
    arrays = {}

    def predict(a, b, static, state, params, days):
        return rooted_model.integrate(static, state, params, days, a, b)[1].obs

    x = jax.device_put((p, norm, *sample[:4]))
    exe, build = compile_checked(predict, *x)
    obs, time = execute(exe, *x)
    expected = oracle(obs, arms)
    r["forecast"] = dict(build=build, timing=time, oracle=expected.tolist())
    for mode in ("original", *fit.MODES):
        if mode == "original":
            fn = partial(rooted_fit.coupled, emphasis=1.0)
            inp = (p, norm, *sample)
        else:
            fn = partial(fit.objective, mode=mode)
            inp = (p, norm, *sample, ref)
        inp = jax.block_until_ready(jax.device_put(inp))
        exe, build = compile_checked(jax.value_and_grad(fn, has_aux=True), *inp)
        ((value, (parts, stats)), g), timing = execute(exe, *inp)
        raw = dict(
            loss=np.asarray(value),
            parts=np.asarray(parts),
            stats=np.asarray(stats),
            gradient=np.concatenate([np.asarray(t).ravel() for t in jax.tree.leaves(g)]),
        )
        verify(all(np.isfinite(v).all() for v in raw.values()), "finite controls")
        file = args.output / (mode + ".npz")
        digest = compact_package.save_npz(file, raw)
        saved = compact_package.read_npz(file, digest)
        arrays[mode] = dict(saved, parts=saved["parts"][:15])
        row = r["runs"][mode] = dict(
            loss=float(value),
            gradient_norm=float(np.linalg.norm(raw["gradient"])),
            build=build,
            timing=timing,
            sha=digest,
        )
        if mode != "original":
            np.testing.assert_allclose(raw["parts"][-2:], expected, rtol=0, atol=1e-8)
            penalty = fit.WEIGHT * expected[fit.EXTRA_INDEX[mode]] if mode != "control" else 0
            np.testing.assert_allclose(value, arrays["original"]["loss"] + penalty, atol=1e-8, rtol=0)
            for key in ("parts", "stats"):
                np.testing.assert_allclose(arrays[mode][key], arrays["original"][key], atol=1e-8, rtol=0)
            row["extra"] = raw["parts"][-2:].tolist()
        print(mode, row["loss"], row["gradient_norm"], timing, flush=True)
        del exe, inp, g
    base, current = arrays["original"], arrays["control"]
    r["control"] = rooted_span_check.compare(base, current, same=True)
    for key in base:
        np.testing.assert_allclose(base[key], current[key], atol=1e-8, rtol=0)
    for i, mode in enumerate(("all", "projected")):
        verify(
            np.linalg.norm(arrays[mode]["gradient"] - current["gradient"]) > 0 and expected[i] > 0,
            "no additional learning signal",
        )
    verify(scripts(sources) == r["source"] and r["plan"] == sha(fit.PLAN.read_bytes()), "changed code")
    r.update(
        cpu_s=process_time() - begin[1], wall_s=perf_counter() - begin[0], peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    print("passed", r["control"], r["cpu_s"], r["peak_mib"], flush=True)


if __name__ == "__main__":
    run(fit.parser().parse_args())
