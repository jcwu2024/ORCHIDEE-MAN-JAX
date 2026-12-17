"""Validate the gated carbon pilot against the archived daily trajectories."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .audit_v6 import CPU, SITES, maxabs, require, write_csv
from .carbon_pilot import biomass, day, simulate
from .pilot_data import WINDOWS, load_window


def errors(start, states, budget, w, ref):
    r = w.reference
    e = {key: maxabs(np.asarray(value) - r[key]) for key, value in budget._asdict().items()}
    change = (states[:, :12] - start[:, :12]).sum(1)
    residual = change - budget.npp + budget.dead.sum(1) + budget.turnover.sum(1)
    np.testing.assert_array_equal(budget.credit > 1e-10, r["credit"] > 1e-10)
    np.testing.assert_array_equal(budget.allocation[:, 5] < -1e-10, r["allocation"][:, 5] < -1e-10)
    e.update(
        stock=maxabs(states[:, :12] - ref[:, :12]),
        tree_age=maxabs(states[:, 12] - ref[:, 12]),
        leaf_ages=maxabs(states[:, 13:17] - ref[:, 13:17]),
        leaf_fractions=maxabs(states[:, 17:] - ref[:, 17:]),
        fraction_sum=maxabs(states[:, 17:].sum(1) - 1),
        balance=maxabs(residual),
        balance_sum=abs(residual.sum()),
    )
    require(np.isfinite(states).all() and (states[:, :12] >= 0).all() and (states[:, 17:] >= 0).all(), "state domain")
    require(all(v < 1e-9 for v in e.values()), e)
    return {
        **e,
        "root_credit_days": int((budget.credit[:, 5] > 1e-10).sum()),
        "root_credit": budget.credit[:, 5].sum(),
        "root_negative_days": int((budget.allocation[:, 5] < -1e-10).sum()),
    }


def trace(initial, params, x):
    def step(s, forcing):
        end, b = day(s, forcing, params)
        return end, (end, b)

    return jax.lax.scan(step, initial, x)[1]


def checks(name, w):
    site, y0, _, m0 = WINDOWS[name]
    ref = w.states[1:]
    results = []
    for mode in ("reset_daily", "continuous"):
        if mode == "reset_daily":
            start = w.states[:-1]
            run = jax.jit(jax.vmap(day, (0, 0, None)))(start, w.forcing, w.params)
        else:
            run = jax.jit(trace)(w.states[0], w.params, w.forcing)
            start = np.vstack([w.states[0], np.asarray(run[0][:-1])])
        states, budget = jax.device_get(run)
        results.append(dict(window=name, mode=mode, days=len(ref), **errors(start, states, budget, w, ref)))
    ends, metrics = jax.device_get(jax.jit(simulate)(*w.inputs(len(w.lengths))))
    boundaries = np.r_[0, w.lengths.cumsum()]
    monthly = []
    for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        r = w.reference
        target = np.array(
            [r["agb"][a:b].mean(), r["bgb"][a:b].mean()]
            + [r[k][a:b].sum() for k in ("npp", "maintenance", "growth", "dead", "turnover", "credit")]
        )
        np.testing.assert_allclose(metrics[i], target, rtol=0, atol=1e-9)
        np.testing.assert_allclose(ends[i], w.states[b], rtol=0, atol=1e-9)
        diff = metrics[i] - target
        monthly.append(
            dict(
                window=name,
                site=site,
                year=y0 + (m0 - 1 + i) // 12,
                month=1 + (m0 - 1 + i) % 12,
                end_stock=maxabs(ends[i, :12] - w.states[b, :12]),
                agb_error=diff[0],
                bgb_error=diff[1],
                npp_error=diff[2],
                max_metric_error=maxabs(diff),
                balance=(ends[i, :12] - (ends[i - 1, :12] if i else w.states[0, :12])).sum()
                - metrics[i, 2]
                + metrics[i, 5:7].sum(),
            )
        )
    return results, monthly


def terminal(s, p, x, remat=False):
    return biomass(simulate(s, p, x, remat=remat)[0][-1])


def gradient_checks(w, count):
    s, p, x = w.inputs(count)
    reverse = jax.jit(jax.jacrev(terminal, argnums=(0, 1, 2)), static_argnums=3)
    plain = jax.device_get(reverse(s, p, x, False))
    remat = jax.device_get(reverse(s, p, x, True))
    for a, b in zip(plain, remat):
        require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite adjoint")
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    gs, gp, gx = plain
    f = jax.jit(terminal)
    base = np.asarray(f(s, p, x))
    np.testing.assert_allclose(
        base, np.asarray(jax.jit(lambda a, b, c: terminal(a, b, c, True))(s, p, x)), rtol=0, atol=1e-11
    )
    # Perturb only the first day, without updating the archived forcing on later days.
    days = np.zeros_like(x)
    days[0, 0, 0] = 1
    ds, dp = np.eye(len(s)), np.eye(2)
    zero = (np.zeros_like(s), np.zeros_like(p), np.zeros_like(x))
    directions = [
        ("leaf_to_reserve", (ds[7] - ds[0], zero[1], zero[2]), s[0], True),
        ("leaf_to_sap", (ds[1] - ds[0], zero[1], zero[2]), s[0], False),
        ("initial_root", (ds[5], zero[1], zero[2]), s[5], False),
        ("first_day_gpp", (zero[0], zero[1], days), x[0, 0, 0], False),
        ("alloc_min", (zero[0], dp[0], zero[2]), p[0], False),
        ("residence_time", (zero[0], dp[1], zero[2]), p[1], False),
    ]
    rows = []

    def project(jac, d):
        return sum(a.reshape(2, -1) @ b.ravel() for a, b in zip(jac, d))

    for name, vec, scale, one_sided in directions:
        ad = project(plain, vec)
        other = project(remat, vec)

        def at(h):
            return np.asarray(f(*(a + h * b for a, b in zip((s, p, x), vec))))

        for rel in (1e-3, 1e-4, 1e-5, 1e-6):
            h = scale * rel
            plus = at(h)
            forward = (plus - base) / h
            if one_sided:
                estimate = (4 * (plus - base) - (at(2 * h) - base)) / (2 * h)
                left = [None, None]
            else:
                minus = at(-h)
                estimate = (plus - minus) / (2 * h)
                left = (base - minus) / h
            for j, var in enumerate(("AGB", "BGB")):
                rows.append(
                    dict(
                        months=count,
                        direction=name,
                        variable=var,
                        relative_step=rel,
                        h=h,
                        base=base[j],
                        reverse=ad[j],
                        remat=other[j],
                        forward=forward[j],
                        backward=left[j],
                        estimate=estimate[j],
                        abs_error=abs(estimate[j] - ad[j]),
                        remat_abs_error=abs(other[j] - ad[j]),
                    )
                )
    return rows, dict(
        months=count,
        initial=maxabs(gs - remat[0]),
        params=maxabs(gp - remat[1]),
        inputs=maxabs(gx - remat[2]),
        first_gpp=maxabs(gx[:, 0, 0, 0]),
        root=maxabs(gs[:, 5]),
    )


def root_event(w):
    """Locate the first erased initial-root direction and independently perturb the input."""
    initial, params = w.states[0], w.params

    def root_series(s):
        return trace(s, params, w.forcing)[0][:, 5]

    unit = np.eye(len(initial))[5]

    @jax.jit
    def response(s):
        base, tangent = jax.jvp(root_series, (s,), (jnp.asarray(unit),))
        h = 1e-4
        fd = (root_series(s + h * unit) - root_series(s - h * unit)) / (2 * h)
        return base, tangent, fd

    value, tangent, fd = jax.device_get(response(initial))
    i = np.flatnonzero(w.reference["credit"][:, 5] > 1e-10)[0]
    require(np.all(tangent[:i] > 0) and np.all(tangent[i:] == 0), "root reset")
    np.testing.assert_allclose(fd, tangent, rtol=0, atol=1e-8)
    return [
        dict(day=int(j + 1), root=value[j], credit=w.reference["credit"][j, 5], tangent=tangent[j], central=fd[j])
        for j in range(i - 2, i + 3)
    ]


def compare_annual(w, root):
    """Compare constrained annual response with the existing full-physics 359 CPU experiment."""
    s, p, x = w.states[0], w.params, w.forcing
    require(x.shape == (365, 14), "annual daily input")

    def means(params):
        states, budget = trace(s, params, x)
        return jnp.concatenate((jax.vmap(biomass)(states).mean(0), budget.npp.mean()[None]))

    base = means(p)
    path = root / "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual"
    ad = json.loads((path / "ad/run/annual-jvp.json").read_bytes())["directions"]
    log = json.loads((path / "ordinary/runs/base/annual.json").read_bytes())
    require(log["production_source_commit"] == CPU and log["site"] == SITES[2] and log["year"] == 1963, "CPU")
    rows = []
    for i, name in enumerate(("alloc_min", "residence_time")):
        require(p[i] == log["effective_driver_operands"][name.upper() + "__00014"], name)
        _, response = jax.jvp(means, (jnp.asarray(p),), (jnp.eye(2)[i],))
        for j, field in enumerate(("AGB", "BGB", "NPP")):
            target = log["run"]["annual_history_modelout"][field + "_model"]
            require(abs(float(base[j]) - target) < 1e-9, "base annual")
            full = ad[name]["annual_mean_direction"][field]
            rows.append(
                dict(
                    parameter=name,
                    variable=field,
                    conditional=float(response[j]),
                    cpu=full,
                    difference=float(response[j]) - full,
                )
            )
    return rows


def main(root, archive, output):
    jax.config.update("jax_enable_x64", True)
    require(jax.default_backend() == "cpu", "CPU only")
    output.mkdir(parents=True, exist_ok=False)
    sources, results, monthly, gradients, checkpoint = [], [], [], [], []
    for name in WINDOWS:
        w = load_window(root, archive, name)
        if name == "ordinary":
            write_csv(output / "annual_directions.csv", compare_annual(w, root))
        if name == "transition":
            transition = w
            write_csv(output / "root_event.csv", root_event(w))
        daily, months = checks(name, w)
        sources.extend(w.sources)
        results.extend(daily)
        monthly.extend(months)
        print(name, daily[-1], flush=True)
    for k, v in (("inputs", sources), ("daily", results), ("months", monthly)):
        write_csv(output / (k + ".csv"), v)
    for n in (1, 12, 60):
        rows, check = gradient_checks(transition, n)
        gradients.extend(rows)
        checkpoint.append(check)
        print(check, flush=True)
    write_csv(output / "gradients.csv", gradients)
    write_csv(output / "checkpoint.csv", checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "archive", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.archive, args.output)
