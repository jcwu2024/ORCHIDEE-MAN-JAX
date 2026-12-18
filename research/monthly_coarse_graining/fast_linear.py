"""One bounded Gauss-Newton step and nonlinear validation on the paper panel."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .fast_assim import PARAMS, check, kernels, load, observations, solve
from .paired_cost import pin


def step(base, jac, y, obs, active, radius=0.1, prior=0.1):
    """Fit only the selected relative parameters. Input sensitivities can be reused."""
    import numpy as np
    from scipy.optimize import lsq_linear

    select, target, sigma = obs
    idx = [PARAMS.index(p) for p in active]
    n = len(idx)
    verify(n > 0 and n == len(set(idx)) and 0 < radius < 1, "bounds or parameters")
    verify(np.isfinite(prior) and prior > 0, "prior width")
    j = select(jac)[:, idx] / sigma[:, None]
    z = (target - select(y)) / sigma
    verify(np.isfinite(j).all() and np.isfinite(z).all(), "invalid residual or derivative")
    high = np.full(n, radius)
    if 0 in idx:
        high[idx.index(0)] = min(radius, 1 / base[0] - 1)
    fit = lsq_linear(np.vstack((j, np.eye(n) / prior)), np.r_[z, np.zeros(n)], bounds=(-radius, high), tol=1e-12)
    verify(fit.success, "linear fit failed")
    theta = np.ones(4)
    theta[idx] += fit.x
    return theta


def cost(y, obs, scale, prior=0.1):
    import numpy as np

    select, target, sigma = obs
    return float(np.sum(((target - select(y)) / sigma) ** 2) + np.sum(((scale - 1) / prior) ** 2))


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np
    import scipy

    from .audit_v6 import write_csv

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    verify(args.repeats > 0, "positive repeats")
    manifest = (args.panel / "run.json").read_bytes()
    specs = json.loads(manifest)["sites"]
    args.output.mkdir(parents=True, exist_ok=False)
    fn, diff = kernels()
    rows, errors, receipts = [], [], {}
    for key, spec in specs.items():
        meta, initial, base, x = load(args.packs / key)
        verify(meta["inputs"] == spec["inputs"] and meta["site"] == spec["site"], "pack identity")
        train = (initial, base, x[: 365 * spec["fit_years"]])
        paths = [args.panel / key / (split + ".csv") for split in ("fit", "older")]
        fit, older = [observations(path, meta) for path in paths]
        active = spec["active"]
        receipts[key] = dict(inputs=meta["inputs"], fit=sha(paths[0].read_bytes()), older=sha(paths[1].read_bytes()))
        zero = np.ones(4)

        def forward(q):
            return check(tuple(map(np.asarray, fn(initial, base, x, q))))

        # Same year window and same warm-up for both algorithms.
        baseline = forward(zero)
        j, aux = diff(*train, zero)
        warm = step(base, j, check(aux), fit, active)
        np.testing.assert_allclose(fit[0](baseline), fit[0](check(aux)), atol=1e-8, rtol=0)
        by_method = {"iterate": [], "one": []}
        results = {}
        for r in range(args.repeats):
            for method in ("one", "iterate") if r % 2 else ("iterate", "one"):
                start = time.perf_counter()
                if method == "iterate":
                    theta, info = solve(diff, train, fit, active, prior=0.1)
                    verify(info["success"], "iterative fit")
                    calls = info["fit_calls"]
                else:
                    jac, values = diff(*train, zero)
                    theta = step(base, jac, check(values), fit, active)
                    calls = 1
                y = forward(theta)
                loss = cost(y, fit, theta)
                if method == "one" and loss > cost(baseline, fit, zero):
                    theta, y = zero, baseline
                by_method[method].append(time.perf_counter() - start)
                results[method] = (theta, y, calls)
        np.testing.assert_allclose(results["iterate"][0], spec["theta"], atol=1e-9, rtol=0)
        proposed = results["one"][0]
        ref = results["iterate"][0]
        for method, (theta, y, calls) in results.items():
            rows.append(
                dict(
                    site=meta["site"],
                    method=method,
                    years=spec["years"],
                    calls=calls,
                    median_s=float(np.median(by_method[method])),
                    times_s=json.dumps(by_method[method]),
                    baseline_cost=cost(baseline, fit, zero),
                    actual_cost=cost(y, fit, theta),
                    max_scale_delta=float(np.max(abs(theta - ref))),
                    scale=json.dumps(theta.tolist()),
                    rejected=method == "one" and not np.array_equal(proposed, warm),
                )
            )
        for split, obs in (("fit", fit), ("older", older)):
            select, target, sigma = obs
            for i, (b, it, once) in enumerate(
                zip(select(baseline), select(results["iterate"][1]), select(results["one"][1]), strict=True)
            ):
                errors.append(
                    dict(
                        site=meta["site"],
                        split=split,
                        index=i + 1,
                        target=target[i],
                        sigma=sigma[i],
                        baseline=b,
                        iterate=it,
                        one=once,
                    )
                )
        print(key, np.max(abs(proposed - ref)), flush=True)
    write_csv(args.output / "sites.csv", rows)
    write_csv(args.output / "predictions.csv", errors)
    report = dict(
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        scipy=scipy.__version__,
        source=sha(Path(__file__).read_bytes()),
        solver=sha(Path(__file__).with_name("fast_assim.py").read_bytes()),
        panel=sha(manifest),
        receipts=receipts,
        wall_s=time.perf_counter() - tic,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("packs", "panel", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    cli.add_argument("--repeats", type=int, default=4)
    run(cli.parse_args())
