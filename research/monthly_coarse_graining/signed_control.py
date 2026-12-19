"""Check source values and derivatives at the actual 249 failure before signed training."""

import json
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package, negative_gpp_check, rooted_span_check
from . import signed_fit as fit
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

PROBE = "1cc181913fe60b6245aef0de63fe4ce6e215ca269662ab3b9770949b11ec2f68"
INDEX = 1452


def prefix(p, norm, site, state, params, days, *, signed):
    import jax

    from . import rooted_model, signed_rooted

    encoded = rooted_model.encode(p, norm, days)
    fn = signed_rooted if signed else rooted_model
    end, d = fn.scan(site, rooted_model.begin(p, state), params, jax.tree.map(lambda a: a[:INDEX], encoded), p, norm)
    day = jax.tree.map(lambda a: a[INDEX], encoded)
    plant, _, _, _, _, f = signed_rooted.forcing_at_dawn(site, end, day, p, norm)
    return end, d, plant.plant, f


def event(args, sample, ck, observed):
    import jax

    from . import rooted_boundary

    p, norm, digest = rooted_boundary.load_fit(args.failed, 5)
    verify(digest == ck, "failed step provenance")
    runs = {}
    x = jax.device_put((p, norm, *sample[:4]))
    for mode in ("ordinary", "signed"):
        exe, build = compile_checked(partial(prefix, signed=mode == "signed"), *x)
        out, timing = execute(exe, *x)
        if mode == "ordinary":
            baseline = out
        else:
            a, b = jax.tree.leaves(baseline), jax.tree.leaves(out)
            gap = 0.0
            for u, v in zip(a, b, strict=True):
                if u.dtype.kind == "f":
                    np.testing.assert_allclose(u, v, atol=1e-8, rtol=0)
                    gap = max(gap, float(np.max(abs(np.asarray(u) - np.asarray(v)))))
                else:
                    np.testing.assert_array_equal(u, v)
        runs[mode] = dict(build=build, timing=timing)
    end, d, plant, f = out
    verify(int(end.clock) == 104736 and (d.obs[:, 0] >= 0).all(), "pre-event day")
    np.testing.assert_allclose(f.gpp, observed["half_hours"]["autonomous"], atol=1e-12, rtol=0)
    local, _ = negative_gpp_check.local(plant, f, sample[2], sample[0].geometry)
    verify(local["valid"] and not local["old_valid"] and local["gpp"] < 0, "signed event")
    np.testing.assert_allclose(local["gpp"], observed["gpp"]["autonomous"], atol=1e-12, rtol=0)
    print("249", local["gpp"], local["balance"], gap, local["jvp_gap"], local["vjp_gap"], flush=True)
    return (p, norm), dict(local=local, clock=104784, checkpoint=digest, prefix_max_abs=gap, prefix=runs)


def run(args):
    proc, r, data, begin, initial = fit.process.pilot.matched(args)
    import jax

    verify(args.resume is None, "signed preflight from origin")
    meta, draws = fit.process.receipt(args.preflight, r)
    parent = json.loads((args.preflight / "run.json").read_bytes())
    raw = (args.probe / "run.json").read_bytes()
    saved = json.loads(raw)
    verify(
        sha(raw) == PROBE == json.loads((args.probe / "complete.json").read_bytes())["run"]
        and saved["saved"] == sha((args.failed / "run.json").read_bytes())
        and saved["failed"] == sha((args.failed / "failure.json").read_bytes()),
        "original event changed",
    )
    r.update(
        source=scripts(fit.CHECKS),
        plan=sha(fit.PLAN.read_bytes()),
        experiment=meta,
        probe=PROBE,
        runs={},
        comparisons={},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    other = saved["key"]
    prev = saved["runs"]["5"]
    sample, _ = fit.process.labels(data, *other)
    failed, r["event"] = event(args, sample, prev["checkpoint"], prev["events"][0])
    write(args.output / "run.json", r)
    sample0, _ = fit.process.labels(data, "021.0-111.0", "base")
    exe = None
    for mode, which in zip(fit.MODES, ("disabled", "process"), strict=True):
        fn = partial(fit.objective, mode=mode)
        x = jax.device_put((*initial, *sample0, draws["021.0-111.0/base"]))
        exe, build = compile_checked(jax.value_and_grad(fn, has_aux=True), *x)
        for key, inp in (("021", x), ("249", jax.device_put((*failed, *sample, draws["/".join(other)])))):
            ((loss, (parts, stats)), grad), timing = execute(exe, *inp)
            raw = dict(
                loss=np.asarray(loss),
                parts=np.asarray(parts),
                stats=np.asarray(stats[:8]),
                gradient=np.concatenate([np.asarray(t).ravel() for t in jax.tree.leaves(grad)]),
            )
            verify(all(np.isfinite(x).all() for x in raw.values()), "nonfinite signed trajectory")
            row = r["runs"][mode + "_" + key] = dict(
                build=build,
                timing=timing,
                loss=float(loss),
                gradient_norm=float(np.linalg.norm(raw["gradient"])),
                stats=stats.tolist(),
                digest=compact_package.save_npz(args.output / (mode + "_" + key + ".npz"), raw),
            )
            if key == "021":
                verify(list(stats[-2:]) == [0, 0], "control has negative days")
                base = compact_package.read_npz(args.preflight / (which + ".npz"), parent["runs"][which]["sha"])
                for name, z in raw.items():
                    np.testing.assert_allclose(z, base[name], atol=1e-8, rtol=0)
                r["comparisons"][mode] = rooted_span_check.compare(base, raw, same=True)
            else:
                verify(stats[-2] >= 1 and stats[-1] >= 1, "negative branch not reproduced")
            print(mode, key, row["loss"], stats[-2:], row["gradient_norm"], flush=True)
        del exe
    verify(r["source"] == scripts(fit.CHECKS) and sha(fit.PLAN.read_bytes()) == r["plan"], "signed control sources")
    r.update(
        cpu_s=process_time() - begin[1], wall_s=perf_counter() - begin[0], peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    print("passed", r["comparisons"], r["cpu_s"], r["peak_mib"], flush=True)


if __name__ == "__main__":
    cli = fit.parser()
    for key in ("failed", "probe"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
