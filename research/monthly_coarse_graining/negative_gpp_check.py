"""Reproduce the frozen training diagnostic and compare a signed day locally."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .compact_sites import free_virtual_kib
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITE = "109.0-107.0"
FAIL_CLOCK = 39360
ARMS = ("base", "vc110", "slow_minus", "slow_plus", "vc90")


def isolated(site, old, params, day, p, norm):
    """Read the original checked transition, its entry and actual C3 inlet."""
    import jax

    from . import compact_carbon as c
    from . import daily_boundary as net
    from . import daily_reduced as model
    from .panel_domain import validity

    state = jax.lax.cond(day.new_year, lambda s: model.annual(site, s), lambda s: s, old)
    end, (rec, prediction, x) = model.advance(site, old, params, day, p, norm, trace=True)
    fields = net.inlet(prediction.end, state.humrel, state.qsurf)
    forcing = c.CompactCarbonForcing(x.gpp, day.air.temp_air, fields.growth, fields.stempdiag, fields.shumdiag)
    predicates = validity(state.plant, forcing, params, site.geometry, end.plant, rec.carbon)
    return end, dict(
        rec=rec, entry=state, fields=fields, x=x, forcing=forcing, prediction=prediction, predicates=predicates
    )


def source_fold(gpp):
    """Full JAX STOMATE accumulation with one occupied PFT and inert bare slot."""
    import jax
    import jax.numpy as jnp

    from jax_orchidee.stomate.daily import stomate_accumulate_daily
    from jax_orchidee.stomate.daily_inputs import stomate_gpp_daily_increment_from_veget_cov_max

    cover = jnp.asarray([[0.0, 1.0]], dtype=gpp.dtype)

    def step(i, accum):
        value = jnp.stack((jnp.zeros_like(gpp[i]), gpp[i]))[None, :]
        rate = stomate_gpp_daily_increment_from_veget_cov_max(value, cover, dt_sechiba=1800.0)
        return stomate_accumulate_daily(accum, rate, i == 47, dt_sechiba=1800.0, dt_stomate=86400.0)

    return jax.lax.fori_loop(0, 48, step, jnp.zeros_like(cover))[0, 1]


@lru_cache(maxsize=3)
def derivative_functions(mode):
    import jax

    from . import compact_carbon as c
    from . import negative_gpp as n
    from .leaf_tail_check import native_day, values, vector

    def fun(q, state, forcing, params, geometry, resource):
        p = q[:4] * params
        f = forcing._replace(gpp=q[4] * forcing.gpp)
        if mode == "native":
            return vector(native_day(state, f, p, geometry, resource)[0])
        kernel = n.carbon_step if mode == "candidate" else c.carbon_step
        return vector(values(*kernel(state, f, p, geometry)))

    return jax.jit(jax.jacfwd(fun, argnums=0)), jax.jit(jax.grad(lambda q, *xs: fun(q, *xs).sum()))


def local(state, forcing, params, geometry):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import compact_carbon as c
    from . import negative_gpp as n
    from .leaf_tail_check import native_day, numeric_report, values

    state, forcing, params, geometry = jax.device_put((state, forcing, params, geometry))
    old = jax.jit(c.carbon_step)(state, forcing, params, geometry)

    def checked(s, f, p, g):
        new, diag = n.carbon_step(s, f, p, g)
        checkify.check(diag.valid, "unsupported daily plant transition")
        checkify.check(jnp.abs(diag.balance) < 1e-8, "live carbon balance")
        return new, diag

    e, got = jax.jit(checkify.checkify(checked))(state, forcing, params, geometry)
    e.throw()
    new, diag = got
    ref, detail = native_day(state, forcing, params, geometry, diag.resource)
    report = numeric_report(values(new, diag), ref)
    verify(report["passed"], "signed source-kernel value gate")
    # The source schedule and compact fold are independently compiled
    # reductions. Record bit equality and allow only their floating-point
    # roundoff (a zero source remains exactly zero).
    compact_fold = float(diag.gpp)
    native_fold = float(source_fold(forcing.gpp))
    fold_gap = abs(compact_fold - native_fold)
    verify(np.sign(compact_fold) == np.sign(native_fold), "source signed fold sign")
    verify(fold_gap <= 4 * np.spacing(abs(native_fold)), "source signed fold rounding")
    negative = float(diag.gpp) < 0.0
    if negative:
        verify(
            not bool(old[1].valid) and float(diag.available_carbon) == float(diag.resp_growth) == 0.0,
            "source signed branch",
        )
    else:
        ordinary_candidate = jax.jit(n.carbon_step)(state, forcing, params, geometry)
        control = numeric_report(
            dict(state=old[0], diagnostics=old[1]),
            dict(state=ordinary_candidate[0], diagnostics=ordinary_candidate[1]),
        )
        verify(control["passed"], "ordinary local candidate and original fixed gate")

    # Four relative physical directions plus the complete signed half-hour
    # forcing direction; compare state/flux sensitivities at fixed inlet.
    q = jnp.ones(5, dtype=state.carbon.dtype)

    def gradients(mode):
        jvp, vjp = derivative_functions(mode)
        args = (q, state, forcing, params, geometry, diag.resource)
        rows, reverse = jvp(*args), vjp(*args)
        verify(np.isfinite(rows).all() and np.isfinite(reverse).all(), "finite derivatives")
        np.testing.assert_allclose(rows.sum(0), reverse, atol=1e-9, rtol=1e-9)
        return np.asarray(rows), np.asarray(reverse)

    cj, cv = gradients("candidate")
    sj, sv = gradients("native")
    np.testing.assert_allclose(cj, sj, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(cv, sv, atol=1e-9, rtol=1e-9)
    out = dict(
        source=report,
        old_valid=bool(old[1].valid),
        valid=bool(diag.valid),
        old_balance=float(old[1].balance),
        balance=float(diag.balance),
        gpp=float(diag.gpp),
        npp=float(diag.npp),
        maintenance=float(diag.resp_maint),
        growth=float(diag.resp_growth),
        available=float(diag.available_carbon),
        reserve_entry=float(state.carbon[7]),
        reserve_after_npp=float(detail["npp_stock"][7]),
        reserve_exit=float(new.carbon[7]),
        native_fold=native_fold,
        fold_gap=fold_gap,
        fold_exact=compact_fold == native_fold,
        jvp_gap=float(abs(cj - sj).max()),
        vjp_gap=float(abs(cv - sv).max()),
        candidate_jvp=cj.tolist(),
        source_jvp=sj.tolist(),
        candidate_vjp=cv.tolist(),
        source_vjp=sv.tolist(),
    )
    if not negative:
        oj, ov = gradients("original")
        np.testing.assert_allclose(cj, oj, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(cv, ov, atol=1e-9, rtol=1e-9)
        out.update(
            original_control=control,
            original_jvp_gap=float(abs(cj - oj).max()),
            original_vjp_gap=float(abs(cv - ov).max()),
        )
    return out, dict(candidate=dict(state=new, diagnostics=diag), reference=ref, reference_stages=detail)


def supply_summary(sw, humrel, gpp, active):
    lit = np.asarray(sw) > 1e-8
    wet = np.asarray(humrel) > 1e-8
    gpp = np.asarray(gpp)
    return dict(
        lit=int(lit.sum()),
        supplied_lit=int((lit & wet).sum()),
        active=int(np.sum(active)),
        negative=int((gpp < 0.0).sum()),
        positive=int((gpp > 0.0).sum()),
        gpp_sum=float(gpp.sum()),
        active_indices=np.flatnonzero(active).tolist(),
        active_sw=np.asarray(sw)[active].tolist(),
        active_humrel=np.asarray(humrel)[active].tolist(),
        active_gpp=gpp[active].tolist(),
    )


def run(args):
    verify(free_virtual_kib() > 8 * 1024**2, "free virtual memory >8 GiB")
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import compact_package as package
    from . import daily_fit
    from . import daily_reduced as model
    from . import daily_run as forward
    from . import shared_assess as assess
    from . import shared_data as data
    from .compact_run import compile_checked, execute, interval
    from .daily_labels import ARMS as multipliers
    from .leaf_tail_check import checked_call, numeric_report
    from .panel_domain import tree_fields

    raw = (args.evaluation / "run.json").read_bytes()
    old = json.loads(raw)
    verify(old["candidate"]["source"] == scripts(tuple(old["candidate"]["source"])), "frozen evaluator source")
    roster = data.roster(args.panel, "train", 8)
    verify(roster == old["roster"], "evaluation training roster")
    ck = assess.provenance(args.fit, None, roster)
    verify(ck == old["candidate"]["fit"], "frozen supply weights")
    weights, norm, receipt = daily_fit.load_fit(args.fit, ck["step"])
    verify(ck == receipt, "weights")
    row = next(r for r in roster["rows"] if r["site"] == SITE)
    verify(row["status"] == "admitted", "admitted training site only")
    result = dict(
        **identity(args),
        runtime=ident,
        site=SITE,
        evaluation=sha(raw),
        fit=ck,
        diagnostic_only=True,
        training_usable=False,
        arms={},
        source=scripts(("negative_gpp", "negative_gpp_check", "leaf_tail_check")),
    )
    verify(result["physics"] == old["physics"], "physical tree")
    case = data.load_case(args.panel, ident, old["physics"], row, 1095)
    result["origin"] = case.origin
    verify(float(case.site.heat.veget_max[0, 1]) == 1.0, "occupied PFT cover")
    initial = model.begin(weights, case.state)
    index = int((FAIL_CLOCK - int(initial.clock)) // 48 - 1)
    verify(index > 0 and int(case.days.end_clock[index]) == FAIL_CLOCK, "failure day")
    result["first_day"] = index + 1
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        result.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t
        )
        verify(result["peak_mib"] < 2048, "memory gate")
        write(args.output / "run.json", result)

    def device(*xs):
        return jax.device_put(xs)

    block = device(case.site, initial, case.params, case.days, weights, norm)
    whole, result["original_build"] = compile_checked(forward.block, *block)
    preceding = interval(case.days, int(initial.clock), 0, index)
    prefix, result["prefix_build"] = compile_checked(
        forward.block, *device(case.site, initial, case.params, preceding, weights, norm)
    )
    encoded = model.encode(weights, norm, case.days)
    day = jax.tree.map(lambda x: x[index], encoded)
    single, result["isolated_build"] = compile_checked(
        isolated, *device(case.site, initial, case.params, day, weights, norm)
    )

    for arm in args.arms:
        params = case.params * np.asarray(multipliers[arm])
        expected = old["sites"][SITE]["arms"][arm]
        (_, full), err, thrown, timing = checked_call(
            whole, *device(case.site, initial, params, case.days, weights, norm)
        )
        report = dict(original_error=err, original_exception=thrown, original_timing=timing, prior=expected["status"])
        result["arms"][arm] = report
        if expected["status"] == "failed":
            verify(thrown == expected["reason"], "frozen error changed")
            first = int(np.flatnonzero(~np.asarray(full.carbon.valid))[0])
            verify(first == index, "first invalid day changed")
        else:
            verify(not err and np.all(full.carbon.valid), "ordinary control failed")
        (end, before), pt = execute(prefix, *device(case.site, initial, params, preceding, weights, norm))
        end, before = jax.device_get((end, before))
        report["prefix_timing"] = pt
        report["prefix_control"] = numeric_report(jax.tree.map(lambda x: x[:index], full), before)
        verify(report["prefix_control"]["passed"], "original prefix fixed gate")
        report["prefix_closure"] = forward.audit(package.flatten(before), initial, end)["closure"]
        (after, info), one_err, one_throw, one_time = checked_call(
            single, *device(case.site, end, params, day, weights, norm)
        )
        report.update(isolated_error=one_err, isolated_exception=one_throw, isolated_timing=one_time)
        report["isolated_control"] = numeric_report(jax.tree.map(lambda x: x[index], full), info["rec"])
        verify(report["isolated_control"]["passed"], "original isolated day fixed gate")
        failures = [key for key, value in tree_fields(info["predicates"]).items() if not bool(value)]
        report["original_failed_predicates"] = failures
        if expected["status"] == "failed":
            verify(one_err and failures == ["nonnegative_daily_gpp"], "unexpected original stock or forcing failure")
        else:
            verify(not one_err and not failures, "ordinary control unsupported")
        forcing = info["forcing"]
        sw = day.air.swdown
        report["hybrid"] = supply_summary(sw, info["fields"].humrel, forcing.gpp, info["x"].assimilate)
        _, label = data.reference(args.panel, row, case, arm)
        phys = {k: label[k][index] for k in ("humrel", "qsurf", "gpp", "active", "obs", "growth", "lai", "vcmax")}
        del label
        report["physical"] = supply_summary(sw, phys["humrel"], phys["gpp"], phys["active"])
        report["physical"]["gpp_daily"] = float(phys["obs"][0])
        report["gpp_from_full"] = float(full.carbon.gpp[index])
        report["gpp_from_isolated"] = float(info["rec"].carbon.gpp)
        persist()
        report["candidate"], detail = local(info["entry"].plant, forcing, params, case.site.geometry)
        persist()
        fields = tree_fields(
            dict(
                entry=end,
                original_after=after,
                original=info,
                air=day.air,
                params=params,
                geometry=case.site.geometry,
                physical=phys,
                **detail,
            )
        )
        report["diagnostic_sha256"] = package.save_npz(args.output / f"{arm}.npz", fields)
        persist()
        print(
            arm,
            report["gpp_from_full"],
            report["hybrid"],
            report["physical"],
            report["candidate"]["source"]["max_abs"],
            flush=True,
        )
    result["complete"] = True
    persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "fit", "evaluation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=18)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    run(parser.parse_args())
