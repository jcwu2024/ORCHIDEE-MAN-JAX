"""Verify physical replays and zero-change training derivatives before the process pilot."""

from functools import partial
from time import perf_counter, process_time

import numpy as np

from . import compact_package, long_transition, rooted_fit, rooted_span_check
from . import process_fit as fit
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

ATOL = 1e-8
REFERENCE = "021.0-111.0"


def reapply(site, params, days, dawn, fields, z):
    values, photo = fit.conditional(site, params, days.air, dawn, fields, trace=True)
    budget = long_transition.physical_budget(site, dawn.carbon, params, days, z)
    return values, photo, {k: budget[k] for k in ("carbon", "maintenance", "growth", "npp", "draw")}


def differences(values, photo, budget, z):
    def err(x, y):
        verify(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "finite paired daily arrays")
        return float(np.max(np.abs(x - y)))

    gaps = dict(
        gpp=err(photo.gpp, z["gpp"]),
        daily=err(values[:, 0], z["obs"][:, 0]),
        draw=err(values[:, 1], budget["draw"][:, 0]),
        carbon=err(budget["carbon"], z["carbon"]),
        maintenance=err(budget["maintenance"], z["obs"][:, 4]),
        growth=err(budget["growth"], z["obs"][:, 5]),
        npp=err(budget["npp"], z["obs"][:, 1]),
    )
    flags = dict(
        active=int(np.count_nonzero(photo.assimilate != z["active"])),
        zero=int(np.count_nonzero((photo.gpp == 0) != (z["gpp"] == 0))),
        daily_zero=int(np.count_nonzero((values[:, 0] == 0) != (z["obs"][:, 0] == 0))),
    )
    gs = err(photo.gsmean, z["gsmean"])
    return dict(
        errors=gaps,
        mismatches=flags,
        gs=gs,
        gs_passed=gs <= ATOL,
        passed=max(gaps.values()) <= ATOL and not any(flags.values()),
    )


def replay(ds, r, dest):
    import jax

    exe, draws = None, {}
    for i, site in enumerate(ds.rows):
        for arm in r["arms"]:
            (static, state, params, days, target, dawn), z = fit.labels(ds, site, arm)
            fields = fit.inlets(target.end, state.fast.humrel, state.fast.qsurf)
            for name in ("humrel", "qsurf", "growth", "shumdiag", "stempdiag"):
                np.testing.assert_array_equal(getattr(fields, name), z[name])
            names = ("gpp", "growth", "stempdiag", "shumdiag", "carbon.resource", "carbon.gpp")
            x = jax.device_put((static, params, days, dawn, fields, {k: z[k] for k in names}))
            if exe is None:
                exe, r["build"] = compile_checked(reapply, *x)
            output, timing = execute(exe, *x)
            values, photo, budget = jax.device_get(output)
            key = site + "/" + arm
            r["replay"][key] = dict(**differences(values, photo, budget, z), timing=timing)
            draws[key] = budget["draw"][:, 0].copy()
        if i % 5 == 0:
            print("physical", i + 1, site, r["replay"][site + "/base"]["errors"], flush=True)
    write(dest / "run.json", r)
    verify(len(draws) == 145 and all(row["passed"] for row in r["replay"].values()), "physical process controls")
    r["draw"] = compact_package.save_npz(dest / "draw.npz", draws)
    return compact_package.read_npz(dest / "draw.npz", r["draw"])


def oracle(values, gpp, draw):
    target = np.column_stack((gpp, draw))
    scale = np.maximum(np.sqrt(np.mean(target**2, axis=0)), [0.25, 0.05])
    dx = np.abs(values - target) / (0.15 * scale)
    return np.where(dx <= 1.0, 0.5 * dx**2, dx - 0.5).mean(axis=0)


def gradients(initial, ds, draw, r, dest):
    import jax

    sample, _ = fit.labels(ds, REFERENCE, "base")

    def predict(p, norm, site, state, params, days, dawn):
        return fit.forward(p, norm, site, state, params, days, dawn)[-1]

    inp = jax.device_put((*initial, *sample[:4], sample[-1]))
    exe, build = compile_checked(predict, *inp)
    values, time = execute(exe, *inp)
    expected = oracle(np.asarray(values), sample[4].obs[:, 0], draw)
    r["forecast"] = dict(site=REFERENCE, arm="base", build=build, timing=time, oracle=expected.tolist())
    runs = {}
    for mode in ("original", "disabled", "process"):
        if mode == "original":
            fn, x = partial(rooted_fit.coupled, emphasis=1.0), (*initial, *sample[:5])
        else:
            fn = partial(fit.objective, weight=0.0 if mode == "disabled" else fit.WEIGHT)
            x = (*initial, *sample, draw)
        inp = jax.block_until_ready(jax.device_put(x))
        exe, build = compile_checked(jax.value_and_grad(fn, has_aux=True), *inp)
        ((loss, (parts, stats)), g), timing = execute(exe, *inp)
        raw = dict(
            loss=np.asarray(loss),
            parts=np.asarray(parts),
            stats=np.asarray(stats),
            gradient=np.concatenate([np.asarray(t).ravel() for t in jax.tree.leaves(g)]),
        )
        verify(all(np.isfinite(v).all() for v in raw.values()), "finite process controls")
        file = dest / (mode + ".npz")
        digest = compact_package.save_npz(file, raw)
        saved = compact_package.read_npz(file, digest)
        runs[mode] = dict(saved, parts=saved["parts"][:15])
        r["runs"][mode] = dict(
            loss=float(loss),
            build=build,
            timing=timing,
            gradient_norm=float(np.linalg.norm(raw["gradient"])),
            sha=digest,
        )
        if mode != "original":
            np.testing.assert_allclose(raw["parts"][-2:], expected, rtol=0, atol=ATOL)
            extra = fit.WEIGHT * expected.mean() if mode == "process" else 0.0
            np.testing.assert_allclose(loss, runs["original"]["loss"] + extra, rtol=0, atol=ATOL)
            for key in ("parts", "stats"):
                np.testing.assert_allclose(runs[mode][key], runs["original"][key], rtol=0, atol=ATOL)
        print(mode, float(loss), timing, flush=True)
        del exe, inp, g
    orig = runs["original"]
    r["control"] = rooted_span_check.compare(orig, runs["disabled"], same=True)
    for key, value in orig.items():
        np.testing.assert_allclose(value, runs["disabled"][key], atol=ATOL, rtol=0)
    r["signal_norm"] = float(np.linalg.norm(orig["gradient"] - runs["process"]["gradient"]))
    verify(r["signal_norm"] > 0 and np.all(expected > 0), "no process signal")


def run(args):
    proc, r, ds, begin, initial = fit.pilot.matched(args)
    verify(args.resume is None, "preflight from frozen start")
    r.update(source=scripts(fit.CHECKS), plan=sha(fit.PLAN.read_bytes()), replay={}, runs={}, tolerance=ATOL)
    args.output.mkdir(parents=True, exist_ok=False)
    draws = replay(ds, r, args.output)
    gradients(initial, ds, draws[REFERENCE + "/base"], r, args.output)
    verify(r["source"] == scripts(fit.CHECKS) and r["plan"] == sha(fit.PLAN.read_bytes()), "changed process sources")
    verify(fit.shared_data.roster(args.panel, "train") == ds.roster, "training roster changed")
    r.update(
        cpu_s=process_time() - begin[1], wall_s=perf_counter() - begin[0], peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    print("passed", r["control"], r["cpu_s"], r["peak_mib"], flush=True)


if __name__ == "__main__":
    run(fit.pilot.parser().parse_args())
