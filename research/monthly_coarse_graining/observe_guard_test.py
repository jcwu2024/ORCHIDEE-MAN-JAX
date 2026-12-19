"""Exercise monthly forward and reverse interfaces on the known training failure."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import check_order, checked_observe, hybrid_observe, inverse_backend, shared_data
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def try_invalid(fn):
    from jax.experimental.checkify import JaxRuntimeError

    try:
        fn()
    except JaxRuntimeError as exc:
        verify("unsupported plant transition at 104784" in str(exc), "unexpected domain failure")
        return dict(rejected=True, message=str(exc))
    return dict(rejected=False)


def max_gap(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-9)
    return float(np.max(np.abs(np.asarray(x) - np.asarray(y))))


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import rooted_boundary, rooted_model

    fit = args.pilot / "cohort" / "control"
    verify(sha((fit / "run.json").read_bytes()) == check_order.CONTROL, "historical training control changed")
    meta = json.loads((fit / "run.json").read_bytes())
    source = tuple(meta["source"]) + (
        "signed_rooted",
        "negative_gpp",
        "checked_fit",
        "hybrid_observe",
        "checked_observe",
        "observe_guard_test",
        "inverse_backend",
        "shared_inverse",
    )
    r = dict(**identity(args), source=scripts(source), site="249.0-111.0", arm="base", clock=104784, checks={})
    verify(meta["source"] == scripts(tuple(meta["source"])) and meta["physics"] == r["physics"], "physical identity")
    data = shared_data.Training(args.panel, ident, r["physics"], 6, None, case_cache=1)
    verify(data.roster == meta["roster"], "training cohort")
    case = data.case(r["site"])
    q = np.ones(4)
    sparse = hybrid_observe.Sparse(np.arange(497, 504, dtype=np.int32), np.zeros(7), np.ones(7))
    args.output.mkdir(exist_ok=False, parents=True)
    for step in (5, 0):
        p, norm, ck = rooted_boundary.load_fit(fit, step)
        ref, weather = hybrid_observe.prepare(
            rooted_model, case.site, case.state, case.params, case.days, p, norm, range(1963, 1969)
        )
        safe = checked_observe.from_rooted(ref)
        signed = checked_observe.from_rooted(ref, signed=True)
        inverse, _ = inverse_backend.Rooted(fit, ck).prepare(case, case.days)
        row = r["checks"][str(step)] = dict(fit=ck, weather=weather)
        if step == 5:
            calls = dict(
                inverse_matrix=lambda: inverse(q),
                monthly_matrix=lambda: ref.evaluate(q),
                public_loss=lambda: ref.loss_gradient(q, sparse),
                raw_reverse=lambda: ref._call("old_raw", ref._loss, q, *sparse),
                guarded_matrix=lambda: safe.evaluate(q),
                guarded_reverse=lambda: safe._call("new_raw", safe._loss, q, *sparse),
            )
            row["status"] = {k: try_invalid(f) for k, f in calls.items()}
            print(row["status"], flush=True)
            write(args.output / "run.json", r)
            verify(all(row["status"][k]["rejected"] for k in ("guarded_matrix", "guarded_reverse")), "unguarded API")
        else:
            base, t0 = ref.evaluate(q)
            old, g0 = ref.loss_gradient(q, sparse, base)
            (y, j), _ = inverse(q)
            row["adapter"] = dict(
                value=max_gap(y, hybrid_observe.legacy_projection(base.estimate)),
                jac=max_gap(j, hybrid_observe.legacy_projection(base.jacobian_multiplier)),
            )
            row["original"] = dict(matrix=t0, reverse=g0)
        for k, obs in (("signed", signed),) if step == 5 else (("strict", safe), ("signed", signed)):
            result, time = obs.evaluate(q)
            grad, cost = obs.loss_gradient(q, sparse, result)
            detail = row[k] = dict(
                matrix=time,
                reverse=cost,
                contraction=max_gap(grad.gradient_multiplier, grad.contraction),
                months=int(np.prod(result.estimate.shape[:2])),
                gradient=grad.gradient_multiplier.tolist(),
            )
            if step == 0:
                detail["gaps"] = dict(
                    estimate=max_gap(result.estimate, base.estimate),
                    jac=max_gap(result.jacobian_multiplier, base.jacobian_multiplier),
                    reverse=max_gap(grad.gradient_multiplier, old.gradient_multiplier),
                )
            print(step, k, detail.get("gaps"), detail["contraction"], flush=True)
        jax.clear_caches()
    verify(r["source"] == scripts(source), "observer sources changed")
    r.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "panel", "pilot", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())
