"""Audit the normal mineral CWRR equation and correction at a failed step. No change to the solve."""

import math
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_scan, transition
from ..atlas import native
from . import panel, registry, residual


def observe(site, state, air):
    """Observe the real normal-water solve once. Never replace the state or replay its output as an input."""
    col = state.column
    solve = hy.hydrol_soil_tile_explicit_step

    def one(c, row):
        point = {}

        def watch(**kw):
            tile = solve(**kw)
            x, coef = tile.solve, tile.coef_after_infilt
            point.update(
                initial=kw["mc"][0],
                ground=kw["precisol_ns_tile"][0],
                sink=kw["rootsink"][0],
                ice=kw["profil_froz"][0],
                free=kw["free_drain_coef"][0],
                mask=kw["mask_soiltile"][0],
                dt=kw["dt_days"],
                mcr=kw["mcr"][0],
                top=tile.surface.flux_top[0],
                mc=tile.infilt.mc[0],
                liquid=tile.mclint_for_flux[0],
                runoff0=tile.ru_ns_after_reinf[0],
                used=coef.mc_used[0, -1],
                bin=coef.bin_i[0, -1],
                k=coef.k[0, -1],
                k_floor=coef.k_floor_raw[0, -1],
                k_eval=coef.k_eval[0, -1],
                a=coef.a[0, -1],
                b=coef.b[0, -1],
                rhs=x.rhs[0],
                tri=x.mcl_after_tridiag[0],
                e=tile.setup.e[0],
                f=tile.setup.f[0],
                g=tile.setup.g1[0],
                tmci=x.tmci[0],
                tmcf=x.tmcf[0],
                initial_drain=x.dr_before_corr[0],
                check=x.check_tr_ns[0],
                correction=x.dr_corrnum[0],
                corrected=x.dr_after_corr[0],
                after_liquid=x.mc_after_mcl_update[0],
                after_routing=x.over_mcs_routing.mc[0],
                final=x.mc_final[0],
                drain=x.dr_ns_final[0],
                runoff=x.ru_ns_final[0],
            )
            return tile

        with patch.object(hy, "hydrol_soil_tile_explicit_step", watch):
            new, (_, ledger, frozen, _, _) = phase_scan.interval(site, col.plant, col.inundation, c, row, observe=False)
        return new, (ledger, frozen, point)

    return jax.lax.scan(one, (col.fast, state.liquid), air)


def equation(e, f, g, rhs, x):
    """Row residuals in mm, respecting the two one-sided boundaries."""
    verify(e[0] == 0 and g[-1] == 0 and e.shape == f.shape == g.shape == rhs.shape == x.shape, "tridiagonal schema")
    return [
        math.fsum((left * t, d * c, u * z, -r))
        for left, d, u, r, t, c, z in zip(e, f, g, rhs, np.r_[0, x[:-1]], x, np.r_[x[1:], 0], strict=True)
    ]


def audit(point, weights, res):
    p = point
    verify(
        p["free"] == 1
        and p["mask"] == 1
        and p["dt"] == 1 / 48
        and not np.any(p["ice"])
        and np.array_equal(p["liquid"], p["mc"]),
        "warm mineral unit tile required",
    )

    def delta(after, before):
        return math.fsum(weights * (p[after] - p[before]))

    # For w_time=1, free drainage=1, summing the normal equations cancels internal fluxes.
    q = (p["a"] * p["tri"][-1] + p["b"]) * p["dt"]
    roots = math.fsum(p["sink"])
    rows = equation(p["e"], p["f"], p["g"], p["rhs"], p["tri"])
    balance = math.fsum((delta("tri", "liquid"), p["top"], roots))
    change = delta("final", "tri")
    rem = p["check"] + p["correction"]
    return dict(
        layer_bin=int(p["bin"]),
        mcr=float(p["mcr"]),
        used=float(p["used"]),
        bottom_after=float(p["tri"][-1]),
        bottom_zero=float(-p["b"] / p["a"]) if p["a"] else None,
        a=float(p["a"]),
        b=float(p["b"]),
        k=float(p["k"]),
        k_eval=float(p["k_eval"]),
        floor=float(p["k_floor"]),
        top=float(p["top"]),
        roots=roots,
        deepest_root=float(p["sink"][-1]),
        peak_row_error=max(map(abs, rows)),
        bottom_row_error=rows[-1],
        row_sum=math.fsum(rows),
        implicit_drain=float(q),
        equation_error=float(balance + q),
        liquid_delta=delta("tri", "liquid"),
        liquid_change_check=float(p["tmcf"] - p["tmci"]),
        initial_drain=float(p["initial_drain"]),
        drain_error=float(p["initial_drain"] - p["k"] * p["dt"]),
        check=float(p["check"]),
        check_error=float(p["check"] - p["initial_drain"] + q),
        correction=float(p["correction"]),
        corrected=float(p["corrected"]),
        exhausted=bool(p["check"] > p["initial_drain"] and p["corrected"] == 0),
        remaining=float(rem),
        after_solve=change,
        after_liquid=delta("after_liquid", "tri"),
        after_routing=delta("after_routing", "after_liquid"),
        smoothing=delta("final", "after_routing"),
        runoff_initial=float(p["runoff0"]),
        runoff=float(p["runoff"]),
        drain=float(p["drain"]),
        ledger=float(res),
        ledger_minus_remaining=float(res - rem),
        ledger_minus_implicit=float(res - (p["corrected"] - q)),
        rejected=bool(abs(res) >= residual.LIMITS["soil"]),
    )


def inspect(case, info, old, apply):
    prior, days, key, pin = case.failed_year()
    verify(
        key == old["previous"]
        and pin == old["prior_pin"]
        and case.pins["input"] == old["inputs"]
        and info["failure"] == old["failure"]
        and info["year"] == old["year"],
        "wrong inlet",
    )
    args = case.start["site"], transition.warm_origin(prior), case.start["params"], days
    n = info["doy"]
    err, (_, (base, _, _, _, _)) = apply(phase_scan.integrate, *args)
    verify(err == residual.ERROR and residual.first(base, err) == old["candidate"] == old["old"], "annual reproduction")
    err, (daily, starts, ends) = apply(residual.candidate_entries, *args)

    def prefix(x):
        return {k: v[:n] for k, v in pkg.flatten(x).items()}

    ctrl = dict(annual=control.delta(prefix(base), prefix(daily)))
    verify(err == residual.ERROR and not ctrl["annual"]["bits_different"], "annual control")
    start, end, air = jax.tree.map(lambda a: a[n - 1], (starts, ends, days.air))
    prior = old["annual_trace"]
    verify(
        int(start.clock) == info["clock"] - 48 and not days.new_year[n - 1] and int(end.clock) == info["clock"],
        "morning",
    )
    err, plain = apply(residual.inside, args[0], start, air)
    verify(err is None, "half-hour replay")
    err, ((last, liquid), (balances, ice, points)) = apply(observe, args[0], start, air)
    verify(err is None, "half-hour observation")
    vals = np.column_stack(plain)
    ctrl["flux"] = control.delta(
        dict(terms=vals), dict(terms=np.column_stack([getattr(balances, k) for k in residual.LIMITS]))
    )
    ctrl["exit"] = control.delta(
        pkg.flatten(dict(fast=end.column.fast, liquid=end.liquid, ice=end.frozen)),
        pkg.flatten(dict(fast=last, liquid=liquid, ice=ice[-1])),
    )
    verify(
        not ctrl["flux"]["bits_different"]
        and not ctrl["exit"]["bits_different"]
        and np.array_equal(abs(vals).max(axis=0), [info["residual"][k] for k in residual.LIMITS]),
        "disturbed budget or state",
    )
    k = prior["first_step"] - 1
    verify(
        0 < k < 48
        and int(start.clock) + k + 1 == prior["first_clock"]
        and vals[k, 0] == prior["residual"]
        and (np.flatnonzero(abs(vals[:, 0]) >= residual.LIMITS["soil"]) + 1).tolist() == prior["above_limit_steps"],
        "wrong step",
    )
    prev = prior["first_terms"]
    weights = np.asarray(transition.water.weights(args[0].water.dz))
    np.testing.assert_array_equal(weights, prev["storage_weights"])
    for a, b in (("initial", "entering"), ("final", "exit"), ("sink", "layer_sink")):
        np.testing.assert_array_equal(points[a][k], prev[b])

    def row(i):
        return {name: v[i] for name, v in points.items()}

    # No diagnosis based on a time after the first failed step. The full day is used only for the controls.
    records = {str(i + 1): audit(row(i), weights, vals[i, 0]) for i in range(k + 1)}
    return dict(
        year=info["year"],
        day=n,
        step=k + 1,
        clock=prior["first_clock"],
        previous=key,
        prior_pin=pin,
        inputs=case.pins["input"],
        control=ctrl,
        through_failure=records,
        event={name: v.tolist() for name, v in row(k).items()},
    )


def run(args, r):
    db, ledger = registry.check_source(args, r)
    prior = panel.link(args.output.parent, args.candidate, "residual-")
    verify(
        set(prior["sites"]) == set(residual.BALANCES) and prior["coverage"] == "old_warm_entry_only", "balance cohort"
    )
    r.update(
        room=native.budget(), diagnostic=True, base=args.candidate, coverage=prior["coverage"], sites={}, builds={}
    )
    cache = {}

    def apply(f, *a):
        x = jax.device_put(a)
        if f not in cache:
            cache[f], r["builds"][f.__name__] = compact_run.compile_checked(f, *x)
        error, data = jax.block_until_ready(cache[f](*x))
        return error.get(), jax.device_get(data)

    for s, old in prior["sites"].items():
        case, info = residual.original(db, s, ledger)
        result = inspect(case, info, old, apply)
        r["sites"][s] = result
        print(s, result["clock"], result["through_failure"][str(result["step"])], flush=True)
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
