"""Reproduce a lost inner-loop error and verify both rejection and valid reverse passes."""

import json
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import checked_fit as fit
from . import compact_package, rooted_span_check
from .compact_run import compile_checked, execute, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

CONTROL = "56b90e4e216027c44837095206dc52d86a68f1fcab0b84700233991012fc3283"


def toy(weight, series, *, remat):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    def step(total, increment):
        new = total + weight * increment
        checkify.check(new >= 0, "negative intermediate {y}", y=new)
        return new, new

    total, trace = jax.lax.scan(jax.checkpoint(step) if remat else step, jnp.zeros_like(weight), series)
    return total, trace.min()


def toy_results():
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    result = {}
    for remat in (False, True):
        fn = partial(toy, remat=remat)
        row = result[str(remat)] = {}
        for name, f in (
            ("forward", fn),
            ("old", jax.value_and_grad(fn, has_aux=True)),
            ("guarded", jax.value_and_grad(fit.preserve_checks(fn), has_aux=True)),
        ):
            err, _ = jax.jit(checkify.checkify(f))(jnp.array(1.0), jnp.array([1.0, -3.0, 6.0]))
            row[name] = err.get()
        verify(row["forward"] and row["guarded"], "lost inner check")
    return result


def failure(v, ds):
    import jax

    from . import projection_fit, rooted_boundary

    folder = v / "cohort" / "control"
    raw = (folder / "run.json").read_bytes()
    verify(sha(raw) == CONTROL == json.loads((folder / "complete.json").read_bytes())["run"], "original run")
    saved = json.loads(raw)["history"][5]["examples"][0]
    verify(saved["key"] == ["249.0-111.0", "base"] and saved["stats"][7] >= 1e-8, "original failed example")
    p, norm, ck = rooted_boundary.load_fit(folder, 5)
    ref, _ = projection_fit.axis_labels(ds, saved["key"][0])
    x = jax.device_put((p, norm, *ds.coupled(*saved["key"]), ref))
    fn = partial(projection_fit.objective, mode="control")
    report = dict(checkpoint=ck, step=6, key=saved["key"])
    for name, method in (("old", fn), ("guarded", fit.preserve_checks(fn))):
        exe, build = compile_checked(jax.value_and_grad(method, has_aux=True), *x)
        (err, ((value, (_, stats)), _)), timing = measured(lambda: jax.block_until_ready(exe(*x)))
        # Diagnostics only. A failed sample is never used for any update.
        np.testing.assert_allclose(stats[7], saved["stats"][7], rtol=0, atol=1e-11)
        report[name] = dict(error=err.get(), build=build, timing=timing, loss=float(value), max_balance=float(stats[7]))
    message = report["guarded"]["error"]
    report["rejected"] = bool(message and "unsupported plant transition at 104784" in message)
    verify(report["rejected"], "invalid reverse pass must be rejected before optimizer")
    print("249 original", report["old"]["error"], "guarded", message, flush=True)
    return report, (p, norm)


def run(args):
    proc, r, data, begin, initial = fit.signed.process.pilot.matched(args)
    import jax

    v = args.pilot
    r.update(
        source=scripts(fit.CHECKS),
        pretraining=fit.start(args.pretrained, data.roster, r["network"]),
        plan=sha(fit.PLAN.read_bytes()),
        toy=toy_results(),
        runs={},
        comparisons={},
    )
    r["labels"], draws = fit.labels(v, r)
    args.output.mkdir(parents=True, exist_ok=False)
    r["failure"], failing = failure(v, data)
    write(args.output / "run.json", r)
    expected = json.loads((v / "signed_check" / "run.json").read_bytes())["runs"]
    for mode, prior in zip(fit.MODES, fit.signed.MODES, strict=True):
        fn = fit.preserve_checks(partial(fit.objective, mode=mode))
        for site, weights in (("021.0-111.0", initial), ("249.0-111.0", failing)):
            item, _ = fit.signed.process.labels(data, site, "base")
            inp = jax.device_put((*weights, *item, draws[site + "/base"]))
            if weights is initial:
                exe, build = compile_checked(jax.value_and_grad(fn, has_aux=True), *inp)
            ((value, (parts, stats)), gradient), timing = execute(exe, *inp)
            raw = dict(
                loss=np.asarray(value),
                parts=np.asarray(parts),
                stats=np.asarray(stats[:8]),
                gradient=np.concatenate([np.asarray(t).ravel() for t in jax.tree.leaves(gradient)]),
            )
            verify(all(np.isfinite(z).all() for z in raw.values()) and stats[7] < 1e-8, "valid control")
            if weights is initial:
                name = prior + "_021"
                reference = compact_package.read_npz(v / "signed_check" / (name + ".npz"), expected[name]["digest"])
                for k, z in raw.items():
                    np.testing.assert_allclose(z, reference[k], rtol=0, atol=1e-8)
                r["comparisons"][mode] = rooted_span_check.compare(reference, raw, same=True)
            else:
                verify(stats[8] >= 1, "signed recovery missing")
            key = mode + "_" + site[:3]
            r["runs"][key] = dict(
                loss=float(value),
                stats=stats.tolist(),
                timing=timing,
                build=build,
                sha=compact_package.save_npz(args.output / (key + ".npz"), raw),
            )
            print(key, float(value), stats[7:], flush=True)
        del exe
    verify(r["source"] == scripts(fit.CHECKS) and r["plan"] == sha(fit.PLAN.read_bytes()), "source changed")
    r.update(
        cpu_s=process_time() - begin[1], wall_s=perf_counter() - begin[0], peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    print(r["comparisons"], r["cpu_s"], r["peak_mib"], flush=True)


if __name__ == "__main__":
    cli = fit.signed.process.pilot.parser()
    cli.add_argument("--pilot", type=Path, required=True)
    cli.add_argument("--pretrained", type=Path, required=True)
    run(cli.parse_args())
