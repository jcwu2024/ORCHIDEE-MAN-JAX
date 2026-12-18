"""CPU-local PFT14 inversion. Supply a baseline pack and a long-format observation CSV."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .paired_cost import pin

PARAMS = ("ALLOC_MIN", "RESIDENCE_TIME", "MAINT_RESP_SLOPE_C", "VCMAX25")
FIELDS = (
    "AGB",
    "BGB",
    "GPP",
    "NPP",
    "MAINT_RESP",
    "GROWTH_RESP",
    "AGB_END",
    "BGB_END",
    "MORTALITY",
    "TURNOVER",
    "CREDIT",
)
DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def load(path):
    import numpy as np

    meta = json.loads((path / "run.json").read_bytes())
    raw = path / "inputs.npz"
    verify(sha(raw.read_bytes()) == meta["inputs"], "baseline hash")
    with np.load(raw, allow_pickle=False) as f:
        initial, p, x = (f[k] for k in ("initial", "params", "drivers"))
    n = meta["end"] - meta["start"] + 1
    verify(n > 0 and initial.shape == (21,) and p.shape == (4,) and x.shape == (365 * n, 6), "baseline dimensions")
    verify(all(np.isfinite(v).all() for v in (x, p, initial)) and np.all(p > 0) and p[0] < 1, "baseline values")
    verify((x[:, 0] >= 0).all() and (x[:, 4:] > 0).all() and ((x[:, 3] >= 0.1) & (x[:, 3] <= 1)).all(), "day inputs")
    return meta, initial, p, x


def model(initial, base, drivers, scale):
    """Anchored canopy response. Daily carbon is never reset at a month or year boundary."""
    import jax.numpy as jnp

    def flux(lai, vc, x):
        g0, air, root, resource, lai0, eff0 = x
        area = jnp.expm1(-0.5 * lai) / jnp.expm1(-0.5 * lai0)
        return g0 * area * (vc / (eff0 * base[3])) ** 0.649, air, root, resource

    return carbon_scan(initial, base * scale, drivers, flux)


def carbon_scan(initial, p, drivers, flux):
    """Share the original stock, ageing, respiration and aggregation path across GPP models."""
    import jax
    import jax.numpy as jnp

    from .carbon_pilot import biomass
    from .feedback import canopy, feedback_day

    def step(s, x):
        lai, vc = canopy(s, p[3])
        gpp, air, root, resource = flux(lai, vc, x)
        nxt, b = feedback_day(s, jnp.array([gpp, air, root, resource]), p[:3])
        dead, turn = b.dead.sum(), b.turnover.sum()
        err = nxt[:12].sum() - s[:12].sum() - b.npp + dead + turn
        mass = biomass(nxt)
        row = jnp.array([mass[0], mass[1], gpp, b.npp, b.maintenance, b.growth, dead, turn, b.credit.sum(), err])
        return nxt, row

    def year(state, rows):
        end, v = jax.lax.scan(step, state, rows)
        edges = jnp.cumsum(jnp.array(DAYS)) - 1
        totals = jnp.cumsum(v[:, :9], axis=0)[edges]
        sums = totals - jnp.vstack((jnp.zeros((1, 9)), totals[:-1]))
        values = jnp.column_stack((sums[:, :2] / jnp.array(DAYS)[:, None], sums[:, 2:6], v[edges, :2], sums[:, 6:]))
        return end, (values, jnp.max(jnp.abs(v[:, 9])), end)

    _, (monthly, err, ends) = jax.lax.scan(year, initial, drivers.reshape(-1, 365, drivers.shape[-1]))
    return monthly.reshape(-1, len(FIELDS)), err, ends


def kernels(simulator=model):
    import jax
    import jax.numpy as jnp
    import numpy as np

    # Carry the initial-state sensitivity across years, without tracing a giant batched scan.
    @jax.jit
    def one(initial, base, rows, scale, tan):
        def f(q):
            y, e, end = simulator(initial + q @ tan, base, rows, scale + q)
            return (y, end[0]), (y, e[0], end[0])

        return jax.jacfwd(f, has_aux=True)(jnp.zeros(4))

    def diff(initial, base, drivers, scale):
        tan = np.zeros((4, 21))
        out = []
        for rows in drivers.reshape(-1, 365, drivers.shape[-1]):
            (jac, dend), (y, e, initial) = one(initial, base, rows, scale, tan)
            tan = np.asarray(dend).T
            out.append((np.asarray(jac), np.asarray(y), float(e), np.asarray(initial)))
        j, y, e, a = zip(*out, strict=True)
        return np.concatenate(j), (np.concatenate(y), np.array(e), np.stack(a))

    return jax.jit(simulator), diff


def observations(path, meta):
    """Rows with month 0 are annual. Stocks are time means or period-end, fluxes are totals."""
    import numpy as np

    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    verify(bool(rows), "empty observations")
    indices = []
    coeff = []
    for row in rows:
        y, m = int(row["year"]), int(row["month"])
        key = row["variable"].upper().strip()
        verify(
            row.get("site", meta["site"]) == meta["site"] and meta["start"] <= y <= meta["end"] and 0 <= m <= 12,
            "observation site or date",
        )
        verify(key in FIELDS, "unknown variable " + key)
        idx = (y - meta["start"]) * 12
        weights = np.ones(12)
        if m or key.endswith("_END"):
            weights[:] = 0
            weights[(m or 12) - 1] = 1
        elif key in ("AGB", "BGB"):
            weights = np.asarray(DAYS) / 365
        indices.append((idx + np.arange(12)) * len(FIELDS) + FIELDS.index(key))
        coeff.append(weights)
    data = np.array([[float(r["value"]), float(r["sigma"])] for r in rows])
    verify(np.isfinite(data).all() and (data[:, 1] > 0).all(), "finite observations and positive sigma required")
    ix, w = np.asarray(indices), np.asarray(coeff)

    def select(a):
        return np.einsum("ij,ij...->i...", w, a.reshape((-1,) + a.shape[2:])[ix])

    return select, data[:, 0], data[:, 1]


def check(result):
    import numpy as np

    y, err, ends = result
    verify(
        all(np.isfinite(a).all() for a in result) and np.max(err) < 1e-8 and np.min(ends[:, :12]) >= 0,
        "carbon balance or state",
    )
    return y


def solve(fn, inputs, obs, active, trust=0.1, prior=None, max_steps=25, loss="linear"):
    """Bounded least squares in relative parameter space. No contacts with future physical runs."""
    import numpy as np
    from scipy.optimize import least_squares

    select, target, sigma = obs
    idx = [PARAMS.index(k) for k in active]
    verify(len(idx) > 0 and len(set(idx)) == len(idx) and 0 < trust < 1 and max_steps > 0, "fit configuration")
    verify(prior is None or (np.isfinite(prior) and prior > 0), "relative prior width")
    verify(prior is not None or len(target) >= len(idx), "underdetermined fit needs --prior or fewer free parameters")
    lower = np.full(len(idx), -trust, dtype=float)
    upper = -lower
    if 0 in idx:
        upper[idx.index(0)] = min(trust, 1 / inputs[1][0] - 1)
    history = []
    cache = {}

    def evaluate(x):
        if "x" in cache and np.array_equal(cache["x"], x):
            return cache["r"], cache["j"]
        scale = np.ones(4)
        scale[idx] += x
        jac, values = fn(*inputs, scale)
        y = check(tuple(map(np.asarray, values)))
        residual = (select(y) - target) / sigma
        j = select(np.asarray(jac))[:, idx] / sigma[:, None]
        verify(np.isfinite(j).all(), "nonfinite tangent")
        history.append(dict(data_chi2=float(residual @ residual), scale=scale.tolist()))
        if prior is not None:
            residual = np.r_[residual, x / prior]
            j = np.vstack((j, np.eye(len(idx)) / prior))
        cache.update(x=x.copy(), r=residual, j=j, scale=scale)
        return residual, j

    def cauchy(z):
        # Robust data terms and a Gaussian prior. SciPy passes squared residuals.
        v = z[: len(target)]
        rho = np.vstack((z.copy(), np.ones_like(z), np.zeros_like(z)))
        rho[:, : len(v)] = np.vstack((np.log1p(v), 1 / (1 + v), -1 / (1 + v) ** 2))
        return rho

    verify(loss in ("linear", "cauchy"), "loss")
    fit = least_squares(
        lambda x: evaluate(x)[0].copy(),
        np.zeros(len(idx)),
        jac=lambda x: evaluate(x)[1].copy(),
        loss=cauchy if loss == "cauchy" else "linear",
        bounds=(lower, upper),
        max_nfev=max_steps,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
    )
    residual, j = evaluate(fit.x)
    data_j = j[: len(target)]
    sv = np.linalg.svd(data_j, compute_uv=False)
    return cache["scale"], dict(
        loss=loss,
        objective=float(fit.cost),
        success=bool(fit.success),
        message=fit.message,
        active=active,
        history=history,
        start_chi2=history[0]["data_chi2"],
        final_chi2=float(residual[: len(target)] @ residual[: len(target)]),
        fit_calls=len(history),
        boundary=fit.active_mask.tolist(),
        rank=int(np.linalg.matrix_rank(data_j)),
        singular_values=sv.tolist(),
    )


def export(directory, start, y):
    with (directory / "monthly.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("year", "month", *FIELDS))
        for i, row in enumerate(y):
            writer.writerow((start + i // 12, 1 + i % 12, *row))


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np
    import scipy

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    meta, *inputs = load(args.baseline)
    forward, diff = kernels()
    if args.one_step:
        from .fast_linear import cost, step

        verify(
            args.observations and args.prior is not None and args.loss == "linear",
            "one step needs data, a prior and linear loss",
        )
        obs = observations(args.observations, meta)
        select, target, sigma = obs
        zero = np.ones(4)
        jac, unperturbed = diff(*inputs, zero)
        baseline = check(unperturbed)
        scale = step(inputs[1], jac, baseline, obs, args.fit, args.radius, args.prior)
        values = tuple(map(np.asarray, forward(*inputs, scale)))
        initial_cost = cost(baseline, obs, zero, args.prior)
        proposed_cost = cost(check(values), obs, scale, args.prior)
        accepted = proposed_cost <= initial_cost
        if not accepted:
            values, scale = unperturbed, zero
        idx = [PARAMS.index(k) for k in args.fit]
        data_j = select(jac)[:, idx] / sigma[:, None]
        high = np.full(4, 1.0 + args.radius)
        high[0] = min(high[0], 1.0 / inputs[1][0])
        limits = np.where(np.isclose(scale, high), 1, np.where(np.isclose(scale, 1.0 - args.radius), -1, 0))
        report = dict(
            method="one_step",
            success=True,
            active=args.fit,
            accepted=accepted,
            fit_calls=1,
            loss=args.loss,
            start_chi2=initial_cost,
            proposed_cost=proposed_cost,
            final_chi2=float(np.sum(((select(values[0]) - target) / sigma) ** 2)),
            objective=min(proposed_cost, initial_cost) / 2,
            rank=int(np.linalg.matrix_rank(data_j)),
            singular_values=np.linalg.svd(data_j, compute_uv=False).tolist(),
            boundary=limits[idx].tolist(),
            obs_sha256=sha(args.observations.read_bytes()),
            step_source=sha(Path(__file__).with_name("fast_linear.py").read_bytes()),
        )
    elif args.observations:
        obs = observations(args.observations, meta)
        scale, report = solve(diff, inputs, obs, args.fit, args.radius, args.prior, args.max_steps, args.loss)
        report["obs_sha256"] = sha(args.observations.read_bytes())
    else:
        scale = np.ones(4)
        report = {}
    if not args.one_step:
        values = tuple(map(np.asarray, forward(*inputs, scale)))
    y = check(values)
    args.output.mkdir(parents=True, exist_ok=False)
    export(args.output, meta["start"], y)
    if args.observations:
        select, target, sigma = obs
        before = select(baseline if args.one_step else check(tuple(map(np.asarray, forward(*inputs, np.ones(4))))))
        after = select(y)
        with (args.output / "residuals.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("row", "target", "sigma", "baseline", "fitted", "standardized_residual", "weight"))
            for i, (v, s, b, a) in enumerate(zip(target, sigma, before, after, strict=True), 1):
                z = (a - v) / s
                writer.writerow((i, v, s, b, a, z, 1 / (1 + z * z) if args.loss == "cauchy" else 1.0))
    params = dict(zip(PARAMS, (scale * inputs[1]).tolist(), strict=True))
    deck = "".join(f"{k}__00014 = {v:.17g}\n" for k, v in params.items())
    (args.output / "parameters.def").write_text(deck, encoding="utf8")
    report.update(
        command=sys.argv,
        site=meta["site"],
        inputs=meta["inputs"],
        source=sha(Path(__file__).read_bytes()),
        python=sys.executable,
        jax=jax.__version__,
        scipy=scipy.__version__,
        params=params,
        scale=scale.tolist(),
        max_balance=float(np.max(values[1])),
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - tic,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    print(params, report.get("final_chi2"), report["cpu_s"], flush=True)
    if not report.get("success", True):
        raise SystemExit("fit did not converge; inspect run.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--observations", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    cli.add_argument("--fit", nargs="+", choices=PARAMS, default=list(PARAMS))
    cli.add_argument("--radius", type=float, default=0.1)
    cli.add_argument("--prior", type=float)
    cli.add_argument(
        "--one-step", action="store_true", help="one bounded linear update with a nonlinear acceptance check"
    )
    cli.add_argument("--max-steps", type=int, default=25)
    cli.add_argument("--loss", choices=["linear", "cauchy"], default="linear")
    run(cli.parse_args())
